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

## Achados-chave

1. **Correlação 6/6 com o viés em `HW = 0`:** modelos com `hw0_bias_ratio ≤ 1,25×` atingiram **100% SR** no `data_prior`; modelos com `≥ 2,26×` colapsaram para **20% SR** (apenas `s = 0` recuperada).
2. **Efeito independente da arquitetura:** os papéis se inverteram entre v2 (`CNN1D_SCA` 100%, `MLP_SCA` 20%) e v3 (`CNN1D_SCA` 20%, `MLP_SCA`/`DilatedAttnSCA` 100%).
3. **Métricas globais enganam:** na v2, `DilatedGatedSCA` obteve o melhor `ECE` global (`0,0124`) mas colapsou; `CNN1D_SCA` teve o pior (`0,0241`) e venceu com 100%.
4. **Espaço de classes exato em $q = 3329$:** `HW = 12` é impossível em `[0, 3328]` ($4095 > 3328$; máximo real é `HW = 11` em `3071`), corrigido na v3 para 12 classes (`0..11`).
5. **`DilatedAttnSCA`:** melhor ataque calibrado na v3 (`NTGE = 198`) em **65 s** (3,2× mais rápido que `CNN1D_SCA`).

## Estrutura do repositório

- [`mlkem_dl_sca_colab.ipynb`](mlkem_dl_sca_colab.ipynb) — Baseline v1 (TVLA 1ª/2ª ordem, correção de Bayes, GE/SR/NTGE).
- [`mlkem_dl_sca_v2_calibration.ipynb`](mlkem_dl_sca_v2_calibration.ipynb) — v2 (diagnóstico de calibração, ECE e comparação dos 4 métodos sem retreino).
- [`mlkem_dl_sca_v3.ipynb`](mlkem_dl_sca_v3.ipynb) — v3 (12 classes exatas `0..11`, `masked_plus_jitter`, `DilatedAttnSCA`, *random shift augmentation* e `Tail_NLL`).
- [`relatorio_tecnico_mlkem_dlsca.md`](relatorio_tecnico_mlkem_dlsca.md) — Relatório técnico consolidado.
- [`results/`](results/) — JSONs exatos obtidos nas execuções no Colab (GPU T4).

## Como reproduzir (Google Colab gratuito)

1. Abra [colab.research.google.com](https://colab.research.google.com) → **Upload** → selecione qualquer um dos notebooks (recomendado: `mlkem_dl_sca_v3.ipynb`).
2. Selecione **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4**.
3. Clique em **Executar tudo**.
4. Para trocar o cenário, altere `PRESET` (`unmasked`, `jitter`, `masked_1st_order`, `masked_plus_jitter`, `cross_device`).

## Limitações atuais e próximos passos

- Traços atuais são **sintéticos** (modelo *Hamming Weight* + ruído gaussiano) com **1 semente fixa** (`SEED = 42`).
- Próximos passos planejados: ablação `cross_device`, execução com múltiplas sementes (média ± desvio-padrão) e validação em **traços reais de hardware** (ex.: datasets públicos de ML-KEM/Kyber ou ASCAD).

## Licença

MIT — consulte ou ajuste o arquivo `LICENSE` ao publicar.
