# ML-KEM (FIPS 203) — Deep Learning Side-Channel Analysis (`pqc-dl-sca`)

Estudo reprodutível de ataques **DL-SCA** contra uma operação crítica do **ML-KEM-768/1024 (FIPS 203)** — $y = (a \cdot s) \bmod 3329$, $s \in \{-2, -1, 0, 1, 2\}$ — sob **mascaramento booleano de 1ª ordem**, desalinhamento temporal (*jitter*) e **calibração de classes raras (`HW = 0`)**.

Todos os experimentos foram projetados para rodar no **Google Colab gratuito (GPU T4)** em ~4–5 minutos por rodada.

## Principais resultados

### Validação TVLA (limiar $\pm 4{,}5$)

| Cenário | `noise_std` | `max_jitter` | TVLA 1ª ordem máx $\|t\|$ | TVLA 2ª ordem máx $\|t\|$ |
|---|---:|---:|---:|---:|
| v2 (`masked_1st_order`) | 0,55 | 0 | **2,34** *(passa)* | **6,84** *(vaza)* |
| v3 (`masked_plus_jitter`) | 0,45 | ±6 | **2,65** *(passa)* | **4,92** *(atenua)* |

### Comparativo consolidado (50 ataques independentes, 10 por chave $s$)

| Versão / Cenário | Modelo | Tempo (T4) | `PI (bits)` | `P_mod(0)/P_real(0)` | `data_prior` | `temp_scaled_marginal` | `exclude_hw0` |
|---|---|---:|---:|---:|---:|---:|---:|
| v2 · `masked_1st_order` | `MLP_SCA` | 24,2 s | — *(v1: +0,0219)* | **8,17×** | 20% (`GE=1,84`) | 78% *(`s=0`: 0%)* | **82%** (`GE=1,18`) |
| v2 · `masked_1st_order` | `CNN1D_SCA` | 176,4 s | — *(v1: +0,0335)* | **1,19×** | **100%** (`NTGE=186`) | 98% (`NTGE=208`) | 96% (`NTGE=263`) |
| v2 · `masked_1st_order` | `DilatedGatedSCA` | 42,6 s | — *(v1: +0,0291)* | **5,14×** | 20% (`GE=1,84`) | 76% *(`s=0`: 0%)* | **94%** (`GE=1,06`) |
| v3 · `masked_plus_jitter` | `MLP_SCA` | **29,0 s** | **+0,0403** | 1,25× | 100% (`NTGE=212`) | 100% (`NTGE=207`) | 100% (`NTGE=207`) |
| v3 · `masked_plus_jitter` | `CNN1D_SCA` | 210,3 s | +0,0283 | **2,26×** | **20%** (`GE=1,80`) | **100%** (`NTGE=321`) | **100%** (`NTGE=406`) |
| v3 · `masked_plus_jitter` | `DilatedAttnSCA` | **65,0 s** | +0,0355 | **1,12×** | 100% (`NTGE=210`) | **100% (`NTGE=198`)** | 100% (`NTGE=276`) |
| v4A · 3 seeds (`42,123,2026`) | `MLP_SCA` | ~20 s/seed | **+0,0499 ± 0,0127** | **0,94 ± 0,23×** | 93,3 ± 9,4% | **100,0 ± 0,0%** | **100,0 ± 0,0%** |
| v4A · 3 seeds (`42,123,2026`) | `CNN1D_SCA` | ~30 s/seed | +0,0386 ± 0,0141 | 2,03 ± 0,36× | 20,0 ± 0,0% | 97,3 ± 3,8% | **100,0 ± 0,0%** |
| v4A · 3 seeds (`42,123,2026`) | `DilatedAttnSCA` | ~38 s/seed | +0,0423 ± 0,0139 | 2,41 ± 0,99× | 33,3 ± 18,9% | 94,0 ± 2,8% | **99,3 ± 0,9%** |
| v4B · `cross_device` (`per_trace`) | `MLP / CNN1D / Attn` | ~9–16 s | +1,35 a +1,41 | 1,22× / 4,12× / 4,44× | 100% / 20% / 20% | **100% (`NTGE=11–12`)** | **100% (`NTGE=11–16`)** |

## Achados-chave (18/18 execuções verificadas, v2–v4)

1. **Transição de fase monotônica em `hw0_bias_ratio` (18/18 sem exceção):**
   - `0,65×` → **80% SR** (falha espelhada: `s = 0` cai a 0%, demais 100%).
   - `0,95× – 1,25×` (6/6) → **100% SR** em todas as 5 chaves no `data_prior`.
   - `1,40×` → **60% SR** (fronteira exata: `s = 0` = 100%, demais = 50%).
   - `1,64× – 8,17×` (10/10) → **20% SR** (`s = 0` sequestra o 1º lugar).
2. **Estabilidade multi-semente (v4 Exp A, 3 sementes):** `exclude_hw0` atingiu **100,0 ± 0,0%** (`MLP_SCA` e `CNN1D_SCA`) e **99,3 ± 0,9%** (`DilatedAttnSCA`), contra `20,0 ± 0,0%` no `data_prior` para `CNN1D_SCA`.
3. **Efeito combinado no *Cross-Device* (v4 Exp B):** em `CNN1D_SCA` e `DilatedAttnSCA`, apenas `per_trace_norm` (20%) ou apenas calibração (20–23%) falharam — **a combinação dos dois atingiu 100% em 11 traços**.
4. **Métricas globais enganam:** na v2, `DilatedGatedSCA` obteve o melhor `ECE` global (`0,0124`) mas colapsou; `CNN1D_SCA` teve o pior (`0,0241`) e venceu com 100%.
5. **Espaço de classes exato em $q = 3329$:** `HW = 12` é impossível em `[0, 3328]` ($4095 > 3328$; máximo real é `HW = 11` em `3071`), corrigido desde a v3 para 12 classes (`0..11`).

## Estrutura do repositório

- [`mlkem_dl_sca_colab.ipynb`](mlkem_dl_sca_colab.ipynb) — Baseline v1 (TVLA 1ª/2ª ordem, correção de Bayes, GE/SR/NTGE).
- [`mlkem_dl_sca_v2_calibration.ipynb`](mlkem_dl_sca_v2_calibration.ipynb) — v2 (diagnóstico de calibração, ECE e 4 métodos sem retreino).
- [`mlkem_dl_sca_v3.ipynb`](mlkem_dl_sca_v3.ipynb) — v3 (12 classes exatas `0..11`, `masked_plus_jitter`, `DilatedAttnSCA`, *random shift augmentation* e `Tail_NLL`).
- [`mlkem_dl_sca_v4_multiseed_crossdevice.ipynb`](mlkem_dl_sca_v4_multiseed_crossdevice.ipynb) — v4 (multi-semente com AMP fp16 + ablação *cross-device* `global_prof_norm` vs. `per_trace_norm`).
- [`relatorio_tecnico_mlkem_dlsca.md`](relatorio_tecnico_mlkem_dlsca.md) — Relatório técnico consolidado (v1 → v4).
- [`tracos_reais/`](tracos_reais/) — o ataque e o viés de `HW = 0` em traços reais de ML-KEM-512 (Cortex-M4, Zenodo 25553043).
- [`results/`](results/) — JSONs exatos obtidos nas execuções no Colab (GPU T4).

## Como reproduzir (Google Colab gratuito)

1. Abra [colab.research.google.com](https://colab.research.google.com) → **Upload** → selecione qualquer um dos notebooks (recomendado: `mlkem_dl_sca_v3.ipynb`).
2. Selecione **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4**.
3. Clique em **Executar tudo**.
4. Para trocar o cenário, altere `PRESET` (`unmasked`, `jitter`, `masked_1st_order`, `masked_plus_jitter`, `cross_device`).

## Limitações atuais e próximos passos

- Traços atuais (v1–v4) são **sintéticos** (modelo *Hamming Weight* + ruído gaussiano).
- A pasta [`tracos_reais/`](tracos_reais/) começa a validação em **traços reais de hardware**: o modo de falha se repete, mas só com muito ruído. Falta testar outra implementação e outra chave, por exemplo com o **SOLO-Dataset** (`ML-KEM_Decaps_VariableKey_10000.h5`).

## Licença

MIT — consulte ou ajuste o arquivo `LICENSE` ao publicar.
