import ast
import json
from pathlib import Path

OUT_DIR = Path(r"C:\Users\ribei\.gemini\antigravity\scratch\pqc-dl-sca")
OUT_DIR.mkdir(parents=True, exist_ok=True)
NB_PATH = OUT_DIR / "mlkem_dl_sca_v3.ipynb"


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
# ML-KEM (FIPS 203) — DL-SCA v3: Atenção, *Data Augmentation* e Calibração de Cauda

Evolução direta dos achados da v1 e v2:

### Correções e novidades científicas da v3
1. **Espaço de classes exato (`HW ∈ {0..11}`, 12 classes):** remove a classe impossível `HW = 12` ($4095 > 3328$, máximo real é `HW = 11` em `3071`) e corrige `pi_bits` para nunca gerar `NaN`.
2. **Novo cenário padrão: `masked_plus_jitter`** (mascaramento booleano de 1ª ordem **+** desalinhamento temporal $\pm 6$ amostras — o cenário clássico que derruba MLPs e ataques clássicos de template!).
3. **Arquitetura nova: `DilatedAttnSCA`** — convoluções dilatadas + *Multi-Head Self-Attention* leve (sequência de comprimento 50, muito rápida na T4!) para alinhar e combinar os dois *shares* distantes mesmo com *jitter*.
4. ***Data Augmentation* por *random shift*:** opcional (`USE_SHIFT_AUG = True`) durante o treino para ganhar invariância temporal sem precisar de milhões de traços.
5. **Métricas de calibração na cauda rara:** além de `PI` e `ECE_global`, mede **`Tail NLL`** (`HW ∈ {0, 1, 10, 11}`) e **`hw0_bias_ratio`**, comparando os 4 métodos de ataque (`data_prior`, `model_marginal_prior`, `temp_scaled_marginal`, `exclude_hw0`).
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

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch: {torch.__version__} | Device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

SAVE_TO_DRIVE = False
SAVE_CHECKPOINTS = True
OUTPUT_DIR = Path("./results_mlkem_dlsca_v3")

if SAVE_TO_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        OUTPUT_DIR = Path("/content/drive/MyDrive/mlkem_dlsca_v3_results")
    except Exception as e:
        print(f"Drive não montado ({e}). Salvando localmente em {OUTPUT_DIR}.")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Pasta de saída: {OUTPUT_DIR.resolve()}")
"""))

cells.append(code_cell(r"""
# >>> ALTERE AQUI PARA TESTAR OUTROS CENÁRIOS <<<
PRESET = "masked_plus_jitter"  # "unmasked" | "jitter" | "masked_1st_order" | "masked_plus_jitter" | "cross_device"
PER_TRACE_NORM = False         # Teste True em "cross_device"
USE_SHIFT_AUG = True           # Random shift durante o treino (ativa quando max_jitter > 0)

# Parâmetros exatos do ML-KEM-768/1024 (FIPS 203)
Q = 3329
KEY_HYPOTHESES = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
HW_LUT = np.array([bin(i).count("1") for i in range(4096)], dtype=np.int64)
MAX_HW_MOD_Q = int(HW_LUT[:Q].max())  # 11 (HW=12 é impossível em [0, 3328]!)
NUM_CLASSES = MAX_HW_MOD_Q + 1        # 12 classes: 0..11
TAIL_CLASSES = [0, 1, 10, 11]

PRESETS = {
    "unmasked": dict(
        trace_len=200, poi_0=100, poi_1=100, pulse_width=3.0, pulse_amp=1.0,
        noise_std=1.5, masked=False, max_jitter=0,
        attack_gain=1.0, attack_offset=0.0, attack_noise_mult=1.0,
        n_prof=12_000, n_val=3_000, n_tvla=10_000,
        n_attack_trials=60, n_attack_traces=30,
        epochs=25, batch_size=256, lr=1e-3, aug_shift=0,
    ),
    "jitter": dict(
        trace_len=200, poi_0=100, poi_1=100, pulse_width=3.0, pulse_amp=1.0,
        noise_std=1.3, masked=False, max_jitter=12,
        attack_gain=1.0, attack_offset=0.0, attack_noise_mult=1.0,
        n_prof=20_000, n_val=4_000, n_tvla=10_000,
        n_attack_trials=60, n_attack_traces=60,
        epochs=30, batch_size=256, lr=1e-3, aug_shift=6,
    ),
    "masked_1st_order": dict(
        trace_len=200, poi_0=55, poi_1=145, pulse_width=3.0, pulse_amp=1.0,
        noise_std=0.55, masked=True, max_jitter=0,
        attack_gain=1.0, attack_offset=0.0, attack_noise_mult=1.0,
        n_prof=45_000, n_val=8_000, n_tvla=20_000,
        n_attack_trials=50, n_attack_traces=600,
        epochs=40, batch_size=512, lr=1.5e-3, aug_shift=0,
    ),
    "masked_plus_jitter": dict(
        trace_len=200, poi_0=55, poi_1=145, pulse_width=3.0, pulse_amp=1.0,
        noise_std=0.45, masked=True, max_jitter=6,
        attack_gain=1.0, attack_offset=0.0, attack_noise_mult=1.0,
        n_prof=55_000, n_val=8_000, n_tvla=20_000,
        n_attack_trials=50, n_attack_traces=700,
        epochs=40, batch_size=512, lr=1.5e-3, aug_shift=4,
    ),
    "cross_device": dict(
        trace_len=200, poi_0=100, poi_1=100, pulse_width=3.0, pulse_amp=1.0,
        noise_std=1.3, masked=False, max_jitter=4,
        attack_gain=1.35, attack_offset=1.2, attack_noise_mult=1.4,
        n_prof=15_000, n_val=3_000, n_tvla=10_000,
        n_attack_trials=60, n_attack_traces=60,
        epochs=25, batch_size=256, lr=1e-3, aug_shift=3,
    ),
}

CFG = dict(PRESETS[PRESET])
CFG["preset"] = PRESET
CFG["per_trace_norm"] = PER_TRACE_NORM
CFG["use_shift_aug"] = USE_SHIFT_AUG and (CFG["aug_shift"] > 0)
print(f"MAX_HW em [0, {Q-1}] = {MAX_HW_MOD_Q} -> NUM_CLASSES = {NUM_CLASSES} (HW=12 removido)")
print(json.dumps(CFG, indent=2))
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
    y: np.ndarray,
    cfg: dict,
    rng: np.random.Generator,
    gain: float = 1.0,
    offset: float = 0.0,
    noise_mult: float = 1.0,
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
        y0 = np.bitwise_xor(y, m)
        y1 = m
        hw0 = HW_LUT[y0].astype(np.float32) - 6.0
        hw1 = HW_LUT[y1].astype(np.float32) - 6.0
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


def welch_t_test(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na, nb = a.shape[0], b.shape[0]
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    va, vb = a.var(axis=0, ddof=1), b.var(axis=0, ddof=1)
    return (ma - mb) / np.sqrt(va / na + vb / nb + 1e-12)


# TVLA 1ª e 2ª ordem (com checagem de deslocamento para mostrar o efeito do jitter)
rng_tvla = np.random.default_rng(SEED + 1)
n_half = CFG["n_tvla"] // 2
T_fix = synthesize_traces(np.full(n_half, 1234, dtype=np.int64), CFG, rng_tvla)
T_rnd = synthesize_traces(rng_tvla.integers(0, Q, size=n_half, dtype=np.int64), CFG, rng_tvla)
t_1st = welch_t_test(T_fix, T_rnd)
mu_all = np.concatenate([T_fix, T_rnd], axis=0).mean(axis=0, keepdims=True)
anchor = CFG["poi_0"]
t_2nd = welch_t_test(
    (T_fix - mu_all) * (T_fix[:, [anchor]] - mu_all[:, [anchor]]),
    (T_rnd - mu_all) * (T_rnd[:, [anchor]] - mu_all[:, [anchor]]),
)

fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True)
axes[0].plot(t_1st, linewidth=1.2)
axes[0].axhline(4.5, color="crimson", linestyle="--", linewidth=1.0)
axes[0].axhline(-4.5, color="crimson", linestyle="--", linewidth=1.0)
axes[0].set_title(f"TVLA 1ª ordem ({PRESET}) — máx |t| = {np.max(np.abs(t_1st)):.2f}")
axes[0].set_ylabel("t-stat")
axes[0].grid(alpha=0.25)

axes[1].plot(t_2nd, color="#ff7f0e", linewidth=1.2)
axes[1].axhline(4.5, color="crimson", linestyle="--", linewidth=1.0)
axes[1].axhline(-4.5, color="crimson", linestyle="--", linewidth=1.0)
axes[1].set_title(f"TVLA 2ª ordem bivariado (âncora t₀={anchor}) — máx |t| = {np.max(np.abs(t_2nd)):.2f}")
axes[1].set_xlabel("Amostra temporal")
axes[1].set_ylabel("t-stat")
axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / f"tvla_{PRESET}.png", dpi=140)
plt.show()
"""))

cells.append(code_cell(r"""
# Datasets + prior exato seguro (sem zeros / sem NaN!)
rng_data = np.random.default_rng(SEED + 2)
X_prof_raw, y_prof, _ = generate_profiling_data(CFG["n_prof"], CFG, rng_data)
X_val_raw, y_val, _ = generate_profiling_data(CFG["n_val"], CFG, rng_data)

prof_mean = X_prof_raw.mean(axis=0, keepdims=True)
prof_std = X_prof_raw.std(axis=0, keepdims=True) + 1e-6


def normalize_traces(X: np.ndarray) -> np.ndarray:
    if PER_TRACE_NORM:
        m = X.mean(axis=1, keepdims=True)
        s = X.std(axis=1, keepdims=True) + 1e-6
        return ((X - m) / s).astype(np.float32)
    return ((X - prof_mean) / prof_std).astype(np.float32)


X_prof = normalize_traces(X_prof_raw)
X_val = normalize_traces(X_val_raw)

ALL_Y = np.arange(Q, dtype=np.int64)
DATA_PRIOR = np.bincount(HW_LUT[ALL_Y], minlength=NUM_CLASSES).astype(np.float64) / Q
assert np.all(DATA_PRIOR > 0), f"Prior contém zero: {DATA_PRIOR}"
LOG_DATA_PRIOR = np.log(DATA_PRIOR)
H_C_BITS = float(-np.sum(DATA_PRIOR * np.log2(DATA_PRIOR)))

print(f"Profiling: {X_prof.shape} | Val: {X_val.shape} | HW=0 no profiling: {(y_prof == 0).sum()}")
print(f"Prior HW=0: {DATA_PRIOR[0]:.6f} | Prior HW=11: {DATA_PRIOR[11]:.6f} | H(C) = {H_C_BITS:.4f} bits")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_prof), torch.from_numpy(y_prof)),
    batch_size=CFG["batch_size"], shuffle=True, drop_last=True,
)
val_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
    batch_size=1024, shuffle=False,
)
"""))

cells.append(code_cell(r"""
def random_shift_batch(xb: torch.Tensor, max_shift: int) -> torch.Tensor:
    '''Aplica deslocamento temporal aleatório por amostra (em GPU/CPU, vetorizado).'''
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
    '''CNN dilatada + Multi-Head Self-Attention leve para combinar shares sob jitter.'''
    def __init__(self, trace_len: int, num_classes: int = 12, d_model: int = 32, nhead: int = 4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=9, padding=4),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.AvgPool1d(2),
        )
        self.d1 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        self.d2 = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=16, dilation=8),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
        )
        self.pool = nn.AvgPool1d(2)  # comprimento 50
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.proj = nn.Conv1d(d_model, 16, kernel_size=1)
        with torch.no_grad():
            seq_len = self.pool(self.stem(torch.zeros(1, 1, trace_len))).shape[-1]
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)
        feat_dim = 16 * seq_len
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(192, num_classes),
        )

    def forward(self, x):
        h = self.stem(x.unsqueeze(1))
        h = h + self.d1(h)
        h = h + self.d2(h)
        h = self.pool(h).transpose(1, 2) + self.pos_emb  # (B, seq_len, d_model)
        hn = self.norm1(h)
        attn_out, _ = self.attn(hn, hn, hn, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        h = self.proj(h.transpose(1, 2))
        return self.head(h)


for name, cls in [("MLP_SCA", MLP_SCA), ("CNN1D_SCA", CNN1D_SCA), ("DilatedAttnSCA", DilatedAttnSCA)]:
    m = cls(CFG["trace_len"], NUM_CLASSES)
    n_p = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"{name:18s}: {n_p:>9,} parâmetros")
"""))

cells.append(code_cell(r"""
@torch.no_grad()
def predict_logits(model: nn.Module, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size]).to(DEVICE)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader):
    model.eval()
    total_loss, total_n, log2_sum = 0.0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb)
        total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
        lp = F.log_softmax(logits, dim=-1).gather(1, yb.unsqueeze(1)).squeeze(1)
        log2_sum += (lp / math.log(2.0)).sum().item()
        total_n += yb.size(0)
    return float(total_loss / total_n), float(H_C_BITS + (log2_sum / total_n))


def train_or_load(name: str, model_cls, cfg: dict):
    aug_tag = f"aug{cfg['aug_shift']}" if cfg["use_shift_aug"] else "noaug"
    ckpt_path = OUTPUT_DIR / f"{name}_{cfg['preset']}_{aug_tag}.pt"
    torch.manual_seed(SEED)
    model = model_cls(cfg["trace_len"], NUM_CLASSES).to(DEVICE)

    if SAVE_CHECKPOINTS and ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
        vl, pi = evaluate_model(model, val_loader)
        print(f"[{name}] Checkpoint carregado | val={vl:.4f} | PI={pi:+.4f} bits")
        return model, {"val_loss": vl, "pi_bits": pi, "time_s": 0.0}

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    best_loss, best_state = float("inf"), None
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if cfg["use_shift_aug"]:
                xb = random_shift_batch(xb, cfg["aug_shift"])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        vl, pi = evaluate_model(model, val_loader)
        if vl < best_loss:
            best_loss = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % max(1, cfg["epochs"] // 4) == 0 or epoch == cfg["epochs"]:
            print(f"[{name}] Ep {epoch:02d}/{cfg['epochs']} | val={vl:.4f} | PI={pi:+.4f} bits")

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    if SAVE_CHECKPOINTS:
        torch.save(best_state, ckpt_path)
    vl, pi = evaluate_model(model, val_loader)
    print(f"--> {name} salvo em {elapsed:.1f}s | Melhor val={vl:.4f} | PI={pi:+.4f} bits\n")
    return model, {"val_loss": vl, "pi_bits": pi, "time_s": elapsed}


trained_models, train_stats = {}, {}
for name, cls in [("MLP_SCA", MLP_SCA), ("CNN1D_SCA", CNN1D_SCA), ("DilatedAttnSCA", DilatedAttnSCA)]:
    trained_models[name], train_stats[name] = train_or_load(name, cls, CFG)
"""))

cells.append(code_cell(r"""
# Diagnóstico de calibração global E de cauda rara (HW in {0, 1, 10, 11})
def log_softmax_np(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    shifted = logits - m
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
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
    temps = np.logspace(-0.5, 0.7, 81)
    best_t, best_nll = 1.0, float("inf")
    with torch.no_grad():
        for t in temps:
            nll = F.cross_entropy(logits_t / float(t), labels_t).item()
            if nll < best_nll:
                best_nll = nll
                best_t = float(t)
    return best_t


tail_mask = np.isin(y_val, TAIL_CLASSES)
calib_info = {}
print(f"{'Modelo':18s} | {'PI (bits)':>9s} | {'ECE_glob':>8s} | {'Tail_NLL':>8s} | {'T*':>5s} | {'P_mod(0)/P_real(0)':>18s}")
print("-" * 82)
for name, model in trained_models.items():
    vl = predict_logits(model, X_val)
    lp = log_softmax_np(vl)
    probs = np.exp(lp)
    p_marg = np.clip(probs.mean(axis=0), 1e-12, 1.0)
    ece = compute_ece(probs, y_val)
    tail_nll = float(-lp[tail_mask, y_val[tail_mask]].mean()) if tail_mask.any() else float("nan")

    temp = fit_temperature(vl, y_val)
    probs_t = np.exp(log_softmax_np(vl / temp))
    p_marg_t = np.clip(probs_t.mean(axis=0), 1e-12, 1.0)

    calib_info[name] = {
        "ece": ece, "tail_nll": tail_nll, "temp": temp,
        "p_marg": p_marg, "log_p_marg": np.log(p_marg),
        "p_marg_t": p_marg_t, "log_p_marg_t": np.log(p_marg_t),
    }
    print(
        f"{name:18s} | {train_stats[name]['pi_bits']:+9.4f} | {ece:8.4f} | "
        f"{tail_nll:8.4f} | {temp:5.2f} | {p_marg[0] / DATA_PRIOR[0]:17.2f}x"
    )
"""))

cells.append(code_cell(r"""
# Ataque de recuperação de chave (4 estratégias de verossimilhança)
def eval_attack_method(model_logits_list: list, trials_meta: list, method: str, cinfo: dict):
    n_trials = len(trials_meta)
    n_traces = len(trials_meta[0][0])
    ranks_all = np.zeros((n_trials, n_traces), dtype=np.float64)
    per_key = {int(h): [] for h in KEY_HYPOTHESES}

    for i, (logits, (a_att, true_s)) in enumerate(zip(model_logits_list, trials_meta)):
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
        "ge": ge, "sr": sr, "ntge": ntge,
        "per_key_sr": {k: float(np.mean(v)) for k, v in per_key.items()},
    }


rng_att = np.random.default_rng(SEED + 999)
X_att_list, trials_meta = [], []
for i in range(CFG["n_attack_trials"]):
    true_s = int(KEY_HYPOTHESES[i % len(KEY_HYPOTHESES)])
    X_att_raw, a_att = generate_attack_trial(true_s, CFG["n_attack_traces"], CFG, rng_att)
    X_att_list.append(normalize_traces(X_att_raw))
    trials_meta.append((a_att, true_s))

METHODS = ["data_prior", "model_marginal_prior", "temp_scaled_marginal", "exclude_hw0"]
all_results = {name: {} for name in trained_models}

for name, model in trained_models.items():
    logits_list = [predict_logits(model, X_att) for X_att in X_att_list]
    print(f"\n=== {name} (PI={train_stats[name]['pi_bits']:+.4f} bits, T*={calib_info[name]['temp']:.2f}) ===")
    for meth in METHODS:
        res = eval_attack_method(logits_list, trials_meta, meth, calib_info[name])
        all_results[name][meth] = res
        ntge_str = str(res["ntge"]) if res["ntge"] is not None else f">{CFG['n_attack_traces']}"
        pk = {k: round(v, 2) for k, v in res["per_key_sr"].items()}
        print(f"  {meth:22s} | GE={res['ge'][-1]:.2f} | SR={res['sr'][-1]*100:5.1f}% | NTGE={ntge_str:>5s} | per_key={pk}")
"""))

cells.append(code_cell(r"""
x_traces = np.arange(1, CFG["n_attack_traces"] + 1)
fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6), sharey="row")
colors = {
    "data_prior": "#d62728",
    "model_marginal_prior": "#1f77b4",
    "temp_scaled_marginal": "#2ca02c",
    "exclude_hw0": "#9467bd",
}

for col, name in enumerate(trained_models.keys()):
    for meth in METHODS:
        r = all_results[name][meth]
        axes[0, col].plot(x_traces, r["ge"], color=colors[meth], linewidth=1.8, label=meth)
        axes[1, col].plot(x_traces, r["sr"] * 100.0, color=colors[meth], linewidth=1.8, label=meth)
    axes[0, col].axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    axes[0, col].set_title(f"{name} — GE ({PRESET})")
    axes[0, col].set_ylim(0.85, 5.1)
    axes[0, col].grid(alpha=0.25)
    axes[1, col].set_title(f"{name} — SR (%)")
    axes[1, col].set_xlabel("Traços de ataque")
    axes[1, col].set_ylim(-2, 105)
    axes[1, col].grid(alpha=0.25)

axes[0, 0].set_ylabel("Rank médio (1 a 5)")
axes[1, 0].set_ylabel("SR (%)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02), fontsize=10)
plt.tight_layout(rect=[0, 0, 1, 0.96])

fig_path = OUTPUT_DIR / f"results_v3_{PRESET}.png"
plt.savefig(fig_path, dpi=150, bbox_inches="tight")
plt.show()

summary = {
    "preset": PRESET,
    "config": CFG,
    "num_classes": NUM_CLASSES,
    "tvla_1st_max": float(np.max(np.abs(t_1st))),
    "tvla_2nd_max": float(np.max(np.abs(t_2nd))),
    "models": {},
}
for name in trained_models:
    summary["models"][name] = {
        "pi_bits": float(train_stats[name]["pi_bits"]),
        "val_loss": float(train_stats[name]["val_loss"]),
        "time_s": float(train_stats[name]["time_s"]),
        "ece": calib_info[name]["ece"],
        "tail_nll": calib_info[name]["tail_nll"],
        "temp": calib_info[name]["temp"],
        "hw0_bias_ratio": float(calib_info[name]["p_marg"][0] / DATA_PRIOR[0]),
        "methods": {
            m: {
                "ge_final": float(all_results[name][m]["ge"][-1]),
                "sr_final": float(all_results[name][m]["sr"][-1]),
                "ntge": all_results[name][m]["ntge"],
                "per_key_sr": all_results[name][m]["per_key_sr"],
            }
            for m in METHODS
        },
    }

json_path = OUTPUT_DIR / f"summary_v3_{PRESET}.json"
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
print(f"Notebook v3 criado e verificado: {NB_PATH} ({len(parsed['cells'])} células, {len(code_cells)} código, {NB_PATH.stat().st_size/1024:.1f} KB)")
