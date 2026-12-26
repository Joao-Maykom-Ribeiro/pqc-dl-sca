import ast
import json
from pathlib import Path

OUT_DIR = Path(r"C:\Users\ribei\.gemini\antigravity\scratch\pqc-dl-sca")
OUT_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = OUT_DIR / "mlkem_dl_sca_v4_multiseed_crossdevice.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip("\n").splitlines(keepends=True),
    }


def code_cell(code: str) -> dict:
    src = code.strip("\n") + "\n"
    ast.parse(src)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


cells = []

cells.append(md_cell(r"""
# ML-KEM (FIPS 203) — DL-SCA v4: Estabilidade Multi-Semente e Ablação *Cross-Device*

Fecha as duas principais limitações metodológicas da fase sintética (v1–v3) antes de avançarmos para **traços reais de hardware (v5 — Zenodo / SOLO-Dataset)**:

### Experimento A — Estabilidade Multi-Semente (`SEEDS = [42, 123, 2026]`)
- Cenário: **`masked_plus_jitter`** (mascaramento booleano 1ª ordem + *jitter* $\pm 6$, 12 classes exatas `HW = 0..11`).
- Executa **3 sementes × 3 arquiteturas** (`MLP_SCA`, `CNN1D_SCA`, `DilatedAttnSCA`) com **`AMP` (fp16 na T4)** para rodar rápido no Colab gratuito.
- Calcula **média ± desvio-padrão** de `PI`, `ECE_glob`, `Tail_NLL`, **`hw0_bias_ratio`**, `GE`, `SR` e `NTGE`.
- Gera o gráfico **`hw0_bias_ratio` (escala log) vs. `Success Rate (%)`** comprovando estatisticamente o limiar de colapso em `HW = 0`.

### Experimento B — Ablação *Cross-Device* (Domain Shift: Dispositivo A → Dispositivo B)
- Treina no **Dispositivo A** (`gain = 1.0`, `offset = 0.0`, `noise_mult = 1.0`).
- Ataca o **Dispositivo B** (`gain = 1.35`, `offset = +1.2`, `noise_mult = 1.4`, `max_jitter = 4`).
- Compara de forma justa:
  - **`global_prof_norm`**: padronização fixa medida no Dispositivo A (exposta ao *domain shift*).
  - **`per_trace_norm`**: padronização z-score por traço (cancela ganho e offset automaticamente).

> **Dica Colab gratuito:** ative **GPU T4**. Tempo estimado total: **~6–8 minutos**.
"""))

cells.append(code_cell(r"""
import json
import math
import time
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
print(f"PyTorch: {torch.__version__} | Device: {DEVICE} | AMP(fp16): {USE_AMP}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

SAVE_TO_DRIVE = False
OUTPUT_DIR = Path("./results_mlkem_dlsca_v4")
if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUTPUT_DIR = Path("/content/drive/MyDrive/mlkem_dlsca_v4_results")
    except Exception as e:
        print(f"Drive não montado ({e}). Salvando localmente em {OUTPUT_DIR}.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Pasta de saída: {OUTPUT_DIR.resolve()}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
"""))

cells.append(code_cell(r"""
# Parâmetros exatos do ML-KEM-768/1024 (FIPS 203)
Q = 3329
KEY_HYPOTHESES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
HW_LUT = np.array([bin(i).count("1") for i in range(4096)], dtype=np.int64)
MAX_HW_MOD_Q = int(HW_LUT[:Q].max())  # 11 (HW=12 é impossível em [0, 3328])
NUM_CLASSES = MAX_HW_MOD_Q + 1        # 12 classes: 0..11
TAIL_CLASSES = [0, 1, 10, 11]

ALL_Y = np.arange(Q, dtype=np.int64)
DATA_PRIOR = np.bincount(HW_LUT[ALL_Y], minlength=NUM_CLASSES).astype(np.float64) / Q
assert np.all(DATA_PRIOR > 0)
LOG_DATA_PRIOR = np.log(DATA_PRIOR)
H_C_BITS = float(-np.sum(DATA_PRIOR * np.log2(DATA_PRIOR)))

# Configuração do Experimento A (Multi-Semente em masked_plus_jitter)
SEEDS = [42, 123, 2026]
CFG_EXP_A = dict(
    name="masked_plus_jitter",
    trace_len=200, poi_0=55, poi_1=145, pulse_width=3.0, pulse_amp=1.0,
    noise_std=0.45, masked=True, max_jitter=6,
    attack_gain=1.0, attack_offset=0.0, attack_noise_mult=1.0,
    n_prof=45_000, n_val=8_000,
    n_attack_trials=50, n_attack_traces=700,
    epochs=32, batch_size=512, lr=1.5e-3, aug_shift=4,
)

# Configuração do Experimento B (Cross-Device: Dispositivo A -> Dispositivo B)
CFG_EXP_B = dict(
    name="cross_device",
    trace_len=200, poi_0=100, poi_1=100, pulse_width=3.0, pulse_amp=1.0,
    noise_std=1.3, masked=False, max_jitter=4,
    attack_gain=1.35, attack_offset=1.2, attack_noise_mult=1.4,
    n_prof=18_000, n_val=4_000,
    n_attack_trials=60, n_attack_traces=80,
    epochs=25, batch_size=256, lr=1e-3, aug_shift=3,
)

# Flags para rodar só um dos experimentos caso queira economizar cota
RUN_EXP_A = True
RUN_EXP_B = True

print(f"NUM_CLASSES={NUM_CLASSES} | H(C)={H_C_BITS:.4f} bits | P(HW=0)={DATA_PRIOR[0]:.6f}")
"""))

cells.append(code_cell(r"""
def _gaussian_kernel(trace_len: int, center: int, width: float) -> np.ndarray:
    t = np.arange(trace_len, dtype=np.float32)
    return np.exp(-0.5 * ((t - center) / width) ** 2).astype(np.float32)


def _apply_jitter(traces: np.ndarray, max_jitter: int, rng: np.random.Generator) -> np.ndarray:
    if max_jitter <= 0:
        return traces
    n, _ = traces.shape
    shifts = rng.integers(-max_jitter, max_jitter + 1, size=n)
    out = np.empty_like(traces)
    for sh in np.unique(shifts):
        idx = shifts == sh
        if sh == 0:
            out[idx] = traces[idx]
        elif sh > 0:
            out[idx, :sh] = 0.0
            out[idx, sh:] = traces[idx, :-sh]
        else:
            out[idx, sh:] = 0.0
            out[idx, :sh] = traces[idx, -sh:]
    return out


def synthesize_traces(
    y: np.ndarray, cfg: dict, rng: np.random.Generator,
    gain: float = 1.0, offset: float = 0.0, noise_mult: float = 1.0,
) -> np.ndarray:
    n = len(y)
    L = cfg["trace_len"]
    amp = cfg["pulse_amp"]
    sigma = cfg["noise_std"] * noise_mult

    bg = (
        0.35 * _gaussian_kernel(L, 20, 4.0)
        + 0.45 * _gaussian_kernel(L, 100, 3.5) * (1.0 if cfg["masked"] else 0.0)
        + 0.30 * _gaussian_kernel(L, 178, 3.5)
    ).astype(np.float32)

    traces = np.broadcast_to(bg, (n, L)).copy()

    if cfg["masked"]:
        m = rng.integers(0, 4096, size=n, dtype=np.int64)
        hw0 = HW_LUT[np.bitwise_xor(y, m)].astype(np.float32) - 6.0
        hw1 = HW_LUT[m].astype(np.float32) - 6.0
        k0 = _gaussian_kernel(L, cfg["poi_0"], cfg["pulse_width"])
        k1 = _gaussian_kernel(L, cfg["poi_1"], cfg["pulse_width"])
        traces += amp * (hw0[:, None] * k0[None, :] + hw1[:, None] * k1[None, :])
    else:
        hw = HW_LUT[y].astype(np.float32) - 6.0
        k0 = _gaussian_kernel(L, cfg["poi_0"], cfg["pulse_width"])
        traces += amp * (hw[:, None] * k0[None, :])

    traces = _apply_jitter(traces, cfg["max_jitter"], rng)
    traces += rng.normal(0.0, sigma, size=(n, L)).astype(np.float32)
    traces = gain * traces + offset
    return traces.astype(np.float32)


def generate_profiling_data(n: int, cfg: dict, rng: np.random.Generator):
    y = rng.integers(0, Q, size=n, dtype=np.int64)
    return synthesize_traces(y, cfg, rng), HW_LUT[y], y


def generate_attack_trial(true_s: int, n_traces: int, cfg: dict, rng: np.random.Generator):
    a = rng.integers(0, Q, size=n_traces, dtype=np.int64)
    y = (a * true_s) % Q
    traces = synthesize_traces(
        y, cfg, rng,
        gain=cfg["attack_gain"],
        offset=cfg["attack_offset"],
        noise_mult=cfg["attack_noise_mult"],
    )
    return traces, a


def make_normalizer(X_prof_raw: np.ndarray, per_trace: bool):
    prof_mean = X_prof_raw.mean(axis=0, keepdims=True)
    prof_std = X_prof_raw.std(axis=0, keepdims=True) + 1e-6

    def _norm(X: np.ndarray) -> np.ndarray:
        if per_trace:
            m = X.mean(axis=1, keepdims=True)
            s = X.std(axis=1, keepdims=True) + 1e-6
            return ((X - m) / s).astype(np.float32)
        return ((X - prof_mean) / prof_std).astype(np.float32)

    return _norm
"""))

cells.append(code_cell(r"""
def random_shift_batch(xb: torch.Tensor, max_shift: int) -> torch.Tensor:
    if max_shift <= 0:
        return xb
    b, L = xb.shape
    shifts = torch.randint(-max_shift, max_shift + 1, (b,), device=xb.device)
    base_idx = torch.arange(L, device=xb.device).unsqueeze(0)
    idx = (base_idx - shifts.unsqueeze(1)).clamp(0, L - 1)
    return torch.gather(xb, 1, idx)


class MLP_SCA(nn.Module):
    def __init__(self, trace_len: int, num_classes: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trace_len, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class CNN1D_SCA(nn.Module):
    def __init__(self, trace_len: int, num_classes: int = 12):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=11, padding=5), nn.BatchNorm1d(32), nn.SiLU(), nn.AvgPool1d(2),
            nn.Conv1d(32, 64, kernel_size=11, padding=5), nn.BatchNorm1d(64), nn.SiLU(), nn.AvgPool1d(2),
            nn.Conv1d(64, 64, kernel_size=7, padding=3), nn.BatchNorm1d(64), nn.SiLU(), nn.AvgPool1d(4),
        )
        with torch.no_grad():
            feat_dim = self.features(torch.zeros(1, 1, trace_len)).numel()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


class DilatedAttnSCA(nn.Module):
    def __init__(self, trace_len: int, num_classes: int = 12, d_model: int = 32, nhead: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=9, padding=4), nn.BatchNorm1d(d_model), nn.SiLU(), nn.AvgPool1d(2),
        )
        self.d1 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=4, dilation=2), nn.BatchNorm1d(d_model), nn.SiLU(),
        )
        self.d2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=16, dilation=8), nn.BatchNorm1d(d_model), nn.SiLU(),
        )
        self.pool = nn.AvgPool1d(2)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Linear(d_model * 2, d_model))
        self.proj = nn.Conv1d(d_model, 16, kernel_size=1)
        with torch.no_grad():
            seq_len = self.pool(self.stem(torch.zeros(1, 1, trace_len))).shape[-1]
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * seq_len, 192), nn.BatchNorm1d(192), nn.SiLU(), nn.Dropout(0.2),
            nn.Linear(192, num_classes),
        )

    def forward(self, x):
        h = self.stem(x.unsqueeze(1))
        h = h + self.d1(h)
        h = h + self.d2(h)
        h = self.pool(h).transpose(1, 2) + self.pos_emb
        hn = self.norm1(h)
        attn_out, _ = self.attn(hn, hn, hn, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return self.head(self.proj(h.transpose(1, 2)))


MODEL_SPECS = [
    ("MLP_SCA", MLP_SCA),
    ("CNN1D_SCA", CNN1D_SCA),
    ("DilatedAttnSCA", DilatedAttnSCA),
]
METHODS = ["data_prior", "model_marginal_prior", "temp_scaled_marginal", "exclude_hw0"]
"""))

cells.append(code_cell(r"""
def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    logits_t = torch.from_numpy(val_logits).float()
    labels_t = torch.from_numpy(val_labels).long()
    temps = np.logspace(-0.5, 0.7, 61)
    best_t, best_nll = 1.0, float("inf")
    with torch.no_grad():
        for t in temps:
            nll = F.cross_entropy(logits_t / float(t), labels_t).item()
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
    return best_t


@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(DEVICE)
        with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
            outs.append(model(xb).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def evaluate_val(model: nn.Module, X_val: np.ndarray, y_val: np.ndarray):
    vl = predict_logits(model, X_val)
    lp = log_softmax_np(vl)
    val_loss = float(-lp[np.arange(len(y_val)), y_val].mean())
    pi_bits = float(H_C_BITS + lp[np.arange(len(y_val)), y_val].mean() / math.log(2.0))
    return val_loss, pi_bits, vl, lp


def train_model_amp(model_cls, cfg: dict, train_loader: DataLoader, X_val: np.ndarray, y_val: np.ndarray, seed: int):
    set_seed(seed)
    model = model_cls(cfg["trace_len"], NUM_CLASSES).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    best_loss, best_state = float("inf"), None
    t0 = time.time()
    for _ in range(1, cfg["epochs"] + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            if cfg["aug_shift"] > 0:
                xb = random_shift_batch(xb, cfg["aug_shift"])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=USE_AMP):
                loss = F.cross_entropy(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        vl, _, _, _ = evaluate_val(model, X_val, y_val)
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    return model, elapsed


def eval_attack_method(logits_list: list, trials_meta: list, method: str, cinfo: dict):
    n_trials = len(trials_meta)
    n_traces = len(trials_meta[0][0])
    ranks_all = np.zeros((n_trials, n_traces), dtype=np.float64)
    per_key = {int(h): [] for h in KEY_HYPOTHESES}

    for i, (logits, (a_att, true_s)) in enumerate(zip(logits_list, trials_meta)):
        if method == "data_prior":
            ll = log_softmax_np(logits) - LOG_DATA_PRIOR[None, :]
        elif method == "model_marginal_prior":
            ll = log_softmax_np(logits) - cinfo["log_p_marg"][None, :]
        elif method == "temp_scaled_marginal":
            ll = log_softmax_np(logits / cinfo["temp"]) - cinfo["log_p_marg_t"][None, :]
        elif method == "exclude_hw0":
            ll = log_softmax_np(logits) - cinfo["log_p_marg"][None, :]
            ll[:, 0] = 0.0
        else:
            raise ValueError(method)

        y_hyp = (a_att[:, None] * KEY_HYPOTHESES[None, :]) % Q
        c_hyp = HW_LUT[y_hyp]
        cum_scores = np.cumsum(ll[np.arange(n_traces)[:, None], c_hyp], axis=0)
        true_idx = int(np.where(KEY_HYPOTHESES == true_s)[0][0])
        true_scores = cum_scores[:, [true_idx]]
        greater = np.sum(cum_scores > true_scores, axis=1)
        equal = np.sum(cum_scores == true_scores, axis=1) - 1
        rank = 1.0 + greater + 0.5 * equal
        ranks_all[i] = rank
        per_key[int(true_s)].append(int(rank[-1] == 1.0))

    ge = ranks_all.mean(axis=0)
    sr = (ranks_all == 1.0).mean(axis=0)
    ntge = None
    below = ge <= 1.05
    if below[-1]:
        k = len(below) - 1
        while k > 0 and below[k - 1]:
            k -= 1
        ntge = k + 1
    return {
        "ge_final": float(ge[-1]),
        "sr_final": float(sr[-1]),
        "ntge": ntge,
        "per_key_sr": {k: float(np.mean(v)) for k, v in per_key.items()},
    }


def evaluate_suite(cfg: dict, seed: int, per_trace_norm: bool, label: str):
    rng_data = np.random.default_rng(seed + 100)
    X_prof_raw, y_prof, _ = generate_profiling_data(cfg["n_prof"], cfg, rng_data)
    X_val_raw, y_val, _ = generate_profiling_data(cfg["n_val"], cfg, rng_data)
    norm_fn = make_normalizer(X_prof_raw, per_trace=per_trace_norm)
    X_prof = norm_fn(X_prof_raw)
    X_val = norm_fn(X_val_raw)

    rng_att = np.random.default_rng(seed + 999)
    X_att_list, trials_meta = [], []
    for i in range(cfg["n_attack_trials"]):
        true_s = int(KEY_HYPOTHESES[i % len(KEY_HYPOTHESES)])
        X_att_raw, a_att = generate_attack_trial(true_s, cfg["n_attack_traces"], cfg, rng_att)
        X_att_list.append(norm_fn(X_att_raw))
        trials_meta.append((a_att, true_s))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_prof), torch.from_numpy(y_prof)),
        batch_size=cfg["batch_size"], shuffle=True, drop_last=True,
    )
    tail_mask = np.isin(y_val, TAIL_CLASSES)

    out = {}
    print(f"\n==================== {label} (seed={seed}, per_trace={per_trace_norm}) ====================")
    for name, cls in MODEL_SPECS:
        model, elapsed = train_model_amp(cls, cfg, train_loader, X_val, y_val, seed)
        val_loss, pi_bits, val_logits, val_lp = evaluate_val(model, X_val, y_val)
        probs = np.exp(val_lp)
        p_marg = np.clip(probs.mean(axis=0), 1e-12, 1.0)
        ece = compute_ece(probs, y_val)
        tail_nll = float(-val_lp[tail_mask, y_val[tail_mask]].mean()) if tail_mask.any() else float("nan")
        temp = fit_temperature(val_logits, y_val)
        probs_t = np.exp(log_softmax_np(val_logits / temp))
        p_marg_t = np.clip(probs_t.mean(axis=0), 1e-12, 1.0)

        cinfo = {
            "ece": ece, "tail_nll": tail_nll, "temp": temp,
            "log_p_marg": np.log(p_marg), "log_p_marg_t": np.log(p_marg_t),
            "hw0_bias_ratio": float(p_marg[0] / DATA_PRIOR[0]),
        }
        logits_list = [predict_logits(model, X_a) for X_a in X_att_list]
        methods_res = {m: eval_attack_method(logits_list, trials_meta, m, cinfo) for m in METHODS}

        out[name] = {
            "seed": seed,
            "time_s": float(elapsed),
            "val_loss": val_loss,
            "pi_bits": pi_bits,
            "ece": ece,
            "tail_nll": tail_nll,
            "temp": temp,
            "hw0_bias_ratio": cinfo["hw0_bias_ratio"],
            "methods": methods_res,
        }
        dp = methods_res["data_prior"]
        tm = methods_res["temp_scaled_marginal"]
        ex = methods_res["exclude_hw0"]
        print(
            f"{name:15s} | {elapsed:5.1f}s | PI={pi_bits:+.4f} | bias0={cinfo['hw0_bias_ratio']:5.2f}x | "
            f"DP={dp['sr_final']*100:5.1f}%({dp['ntge']}) | "
            f"TSM={tm['sr_final']*100:5.1f}%({tm['ntge']}) | "
            f"NoHW0={ex['sr_final']*100:5.1f}%({ex['ntge']})"
        )
    return out
"""))

cells.append(md_cell(r"""
## Experimento A — Estabilidade Multi-Semente (`masked_plus_jitter`, 3 sementes)
"""))

cells.append(code_cell(r"""
exp_a_runs = {}
if RUN_EXP_A:
    for s in SEEDS:
        exp_a_runs[str(s)] = evaluate_suite(CFG_EXP_A, s, per_trace_norm=False, label="EXP A: masked_plus_jitter")

    print("\n--- RESUMO EXP A (média ± desvio-padrão em 3 sementes) ---")
    print(f"{'Modelo':15s} | {'PI (bits)':>17s} | {'hw0_bias_ratio':>16s} | {'DP SR%':>14s} | {'TSM SR%':>14s} | {'NoHW0 SR%':>14s}")
    print("-" * 102)
    for name, _ in MODEL_SPECS:
        pis = [exp_a_runs[str(s)][name]["pi_bits"] for s in SEEDS]
        biases = [exp_a_runs[str(s)][name]["hw0_bias_ratio"] for s in SEEDS]
        dp_sr = [exp_a_runs[str(s)][name]["methods"]["data_prior"]["sr_final"] * 100 for s in SEEDS]
        tm_sr = [exp_a_runs[str(s)][name]["methods"]["temp_scaled_marginal"]["sr_final"] * 100 for s in SEEDS]
        ex_sr = [exp_a_runs[str(s)][name]["methods"]["exclude_hw0"]["sr_final"] * 100 for s in SEEDS]
        print(
            f"{name:15s} | {np.mean(pis):+.4f} ± {np.std(pis):.4f} | "
            f"{np.mean(biases):6.2f} ± {np.std(biases):4.2f}x | "
            f"{np.mean(dp_sr):5.1f} ± {np.std(dp_sr):4.1f}% | "
            f"{np.mean(tm_sr):5.1f} ± {np.std(tm_sr):4.1f}% | "
            f"{np.mean(ex_sr):5.1f} ± {np.std(ex_sr):4.1f}%"
        )
"""))

cells.append(md_cell(r"""
## Experimento B — Ablação *Cross-Device* (`global_prof_norm` vs. `per_trace_norm`)
"""))

cells.append(code_cell(r"""
exp_b_res = {}
if RUN_EXP_B:
    exp_b_res["global_prof_norm"] = evaluate_suite(
        CFG_EXP_B, seed=42, per_trace_norm=False, label="EXP B: cross_device (global_prof_norm)"
    )
    exp_b_res["per_trace_norm"] = evaluate_suite(
        CFG_EXP_B, seed=42, per_trace_norm=True, label="EXP B: cross_device (per_trace_norm)"
    )
"""))

cells.append(md_cell(r"""
## Gráficos Finais e Salvamento (`summary_v4.json`)

Inclui os pontos históricos de **v2 + v3 (6 execuções)** combinados com as **9 novas execuções do Exp A** (**15 pontos no total**) no gráfico **`hw0_bias_ratio` vs. `Success Rate (%)`**.
"""))

cells.append(code_cell(r"""
# Pontos verificados da v2 e v3 (já registrados no repositório)
historical_points = [
    ("v2", "MLP_SCA", 8.1722, 20.0),
    ("v2", "CNN1D_SCA", 1.1899, 100.0),
    ("v2", "DilatedGatedSCA", 5.1427, 20.0),
    ("v3", "MLP_SCA", 1.2544, 100.0),
    ("v3", "CNN1D_SCA", 2.2571, 20.0),
    ("v3", "DilatedAttnSCA", 1.1156, 100.0),
]

all_pts = list(historical_points)
if RUN_EXP_A:
    for s in SEEDS:
        for name, _ in MODEL_SPECS:
            r = exp_a_runs[str(s)][name]
            all_pts.append((f"v4-s{s}", name, r["hw0_bias_ratio"], r["methods"]["data_prior"]["sr_final"] * 100.0))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

# Painel 1: Scatter log(hw0_bias_ratio) vs SR% (data_prior)
color_map = {"MLP_SCA": "#1f77b4", "CNN1D_SCA": "#d62728", "DilatedGatedSCA": "#ff7f0e", "DilatedAttnSCA": "#2ca02c"}
seen_labels = set()
for tag, name, bias, sr in all_pts:
    lbl = name if name not in seen_labels else None
    seen_labels.add(name)
    marker = "s" if tag.startswith("v4") else "o"
    axes[0].scatter(bias, sr, color=color_map.get(name, "black"), marker=marker, s=90, alpha=0.88, label=lbl, edgecolors="white")
axes[0].axvline(1.75, color="gray", linestyle="--", linewidth=1.1, label="Zona crítica (~1.5x–2.0x)")
axes[0].set_xscale("log")
axes[0].set_xlabel("hw0_bias_ratio = P_model(HW=0) / P_data(HW=0) [escala log]")
axes[0].set_ylabel("Success Rate (%) no data_prior")
axes[0].set_title(f"Colapso por classe rara ({len(all_pts)} execuções: v2 + v3 + v4)")
axes[0].set_ylim(-5, 110)
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.25, which="both")

# Painel 2: Cross-Device Before vs After (per_trace_norm)
if RUN_EXP_B:
    names = [n for n, _ in MODEL_SPECS]
    x = np.arange(len(names))
    w = 0.34
    glob_sr = [exp_b_res["global_prof_norm"][n]["methods"]["data_prior"]["sr_final"] * 100 for n in names]
    pt_sr = [exp_b_res["per_trace_norm"][n]["methods"]["data_prior"]["sr_final"] * 100 for n in names]
    axes[1].bar(x - w / 2, glob_sr, width=w, color="#d62728", label="global_prof_norm (shift)")
    axes[1].bar(x + w / 2, pt_sr, width=w, color="#2ca02c", label="per_trace_norm (normalizado)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Success Rate (%) no data_prior")
    axes[1].set_title("Cross-Device (Dispositivo A → B)")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)
else:
    axes[1].axis("off")

plt.tight_layout()
fig_path = OUTPUT_DIR / "results_v4_overview.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()

summary = {
    "version": "v4",
    "num_classes": NUM_CLASSES,
    "seeds": SEEDS,
    "cfg_exp_a": CFG_EXP_A,
    "cfg_exp_b": CFG_EXP_B,
    "exp_a_runs": exp_a_runs,
    "exp_b_cross_device": exp_b_res,
    "all_hw0_points_count": len(all_pts),
}
json_path = OUTPUT_DIR / "summary_v4.json"
json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Salvo: {fig_path} e {json_path}")
"""))

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
    },
    "cells": cells,
}

NB_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")

parsed = json.loads(NB_PATH.read_text(encoding="utf-8"))
code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
for c in code_cells:
    ast.parse("".join(c["source"]))
print(f"Notebook v4 criado e verificado: {NB_PATH} ({len(parsed['cells'])} células, {len(code_cells)} código, {NB_PATH.stat().st_size/1024:.1f} KB)")
