# Calibração de Classes Raras em DL-SCA contra ML-KEM (FIPS 203) Mascarado

**Rascunho Técnico — Resultados Consolidados (v1 → v3)**
*Ambiente de execução:* Google Colab (GPU T4 gratuita) · *Custo total por rodada:* ~4–5 minutos

---

## 1. Resumo

Investigamos ataques de *Deep Learning Side-Channel Analysis* (DL-SCA) contra uma operação crítica do **ML-KEM-768/1024 (FIPS 203)**: $y = (a \cdot s) \bmod 3329$ ($s \in \{-2, -1, 0, 1, 2\}$, $\eta_1 = 2$), sob **mascaramento booleano de 1ª ordem** (com e sem desalinhamento temporal / *jitter*) utilizando vazamento *Hamming Weight* (HW).

Além de recuperar todas as 5 chaves com **100% de *Success Rate*** em cenários que passam no **TVLA de 1ª ordem**, identificamos e validamos um modo de falha crítico e recorrente: **métricas globais (`PI > 0` e baixo `ECE` global) não garantem recuperação de chave** quando a classe rara **`HW = 0`** ($P(0) = 1/3329$) está superestimada pela rede.

---

## 2. Configuração Experimental

- **Alvo criptográfico:** $y = (a \cdot s) \bmod 3329$, $a \sim \mathcal{U}[0, 3328]$, $s \in \{-2, -1, 0, 1, 2\}$.
- **Representação:** 12 bits (`HW ∈ {0..11}` corrigido na v3; `HW = 12` é matematicamente impossível pois $4095 > 3328$, e causava `NaN` na entropia teórica da v2).
- **Mascaramento booleano de 1ª ordem:** $y_1 \sim \mathcal{U}[0, 4095]$, $y_0 = y \oplus y_1$, vazando em instantes distantes ($t_0 = 55$, $t_1 = 145$, comprimento total $L = 200$).
- **Avaliação:** 50 ataques independentes (10 por valor possível de $s$), com *mid-rank* em empates para evitar viés otimista na *Guessing Entropy (GE)*.
- **Verossimilhança Bayesiana:**
  $$\text{score}(\hat{s}) = \sum_{i=1}^{N_a} \Big(\log \hat{p}(c_i(\hat{s}) \mid T_i) - \log P(c_i(\hat{s}))\Big)$$
  comparando 4 variantes: `data_prior`, `model_marginal_prior`, `temp_scaled_marginal` e `exclude_hw0`.

### Validação estatística do vazamento (TVLA)

| Experimento | `noise_std` | `max_jitter` | TVLA 1ª ordem máx $\|t\|$ | TVLA 2ª ordem máx $\|t\|$ |
|---|---:|---:|---:|---:|
| v2 (`masked_1st_order`) | 0,55 | 0 | **2,34** *(passa < 4,5)* | **6,84** *(vaza > 4,5)* |
| v3 (`masked_plus_jitter`) | 0,45 | ±6 | **2,65** *(passa < 4,5)* | **4,92** *(atenua com jitter)* |

---

## 3. Resultados Consolidados

### 3.1 v1 — Baseline (`masked_1st_order`, 13 classes, `data_prior`)

| Modelo | Tempo (T4) | Val Loss | `PI (bits)` | GE final | SR final | NTGE | `per_key_sr` (`-2,-1,0,1,2`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `MLP_SCA` | 24,2 s | 1,8993 | +0,0219 | 1,84 | 20,0% | >600 | `0, 0, 1, 0, 0` |
| `CNN1D_SCA` | 176,4 s | **1,8912** | **+0,0335** | **1,00** | **100,0%** | **191** | `1, 1, 1, 1, 1` |
| `DilatedGatedSCA` | 42,6 s | 1,8942 | +0,0291 | 1,84 | 20,0% | >600 | `0, 0, 1, 0, 0` |

### 3.2 v2 — Calibração em `masked_1st_order` (sem retreino entre métodos)

| Modelo | `ECE_glob` | `T*` | `P_mod(0)/P_real(0)` | `data_prior` | `model_marginal` | `temp_scaled_marginal` | `exclude_hw0` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MLP_SCA` | 0,0165 | 0,99 | **8,17×** | 20% (`GE=1,84`) | 78% *(`s=0`: 0%)* | 78% *(`s=0`: 0%)* | **82%** (`GE=1,18`) |
| `CNN1D_SCA` | 0,0241 | 1,10 | **1,19×** | **100%** (`NTGE=186`) | 98% (`NTGE=210`) | 98% (`NTGE=208`) | 96% (`NTGE=263`) |
| `DilatedGatedSCA` | **0,0124** | 0,95 | **5,14×** | 20% (`GE=1,84`) | 76% *(`s=0`: 0%)* | 76% *(`s=0`: 0%)* | **94%** (`GE=1,06`) |

*Observação:* Na v2, `pi_bits` resultou em `NaN` porque `HW = 12` possui probabilidade teórica `0` em `[0, 3328]` (corrigido na v3).

### 3.3 v3 — `masked_plus_jitter` (±6 amostras, 12 classes, `aug_shift = 4`, `n_prof = 55k`)

| Modelo | Tempo (T4) | `PI (bits)` | `ECE_glob` | `Tail_NLL` | `P_mod(0)/P_real(0)` | `data_prior` | `model_marginal` | `temp_scaled_marginal` | `exclude_hw0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `MLP_SCA` | **29,0 s** | **+0,0403** | **0,0094** | **4,8090** | 1,25× | 100% (`212`) | 100% (`207`) | 100% (`207`) | 100% (`207`) |
| `CNN1D_SCA` | 210,3 s | +0,0283 | 0,0119 | 4,9234 | **2,26×** | **20%** (`GE=1,80`) | **100%** (`321`) | **100%** (`321`) | **100%** (`406`) |
| `DilatedAttnSCA` | **65,0 s** | +0,0355 | 0,0109 | 4,9713 | **1,12×** | 100% (`210`) | 100% (`205`) | **100% (`NTGE=198`)** | 100% (`276`) |

---

## 4. Principais Descobertas

1. **Correlação exata (6/6 execuções) entre viés na classe rara `HW = 0` e colapso do ataque:**
   - Todos os modelos com `hw0_bias_ratio ≤ 1,25×` (`1,12×`, `1,19×`, `1,25×`) obtiveram **SR = 100%** já no `data_prior`.
   - Todos os modelos com `hw0_bias_ratio ≥ 2,26×` (`2,26×`, `5,14×`, `8,17×`) colapsaram para **SR = 20% (`s = 0` = 100%, demais = 0%)**.
2. **Inversão entre arquiteturas prova que a causa não é o tipo de rede:**
   - Na v2, `CNN1D_SCA` venceu (100%) enquanto `MLP_SCA` e `DilatedGatedSCA` colapsaram (20%).
   - Na v3, os papéis se inverteram: `CNN1D_SCA` colapsou (20%, `2,26×`) enquanto `MLP_SCA` e `DilatedAttnSCA` atingiram 100%.
3. **Métricas globais enganam em PQC:**
   - Na v2, `DilatedGatedSCA` apresentou o **melhor `ECE_glob` (`0,0124`)** e ainda assim falhou no ataque original; `CNN1D_SCA` teve o **pior `ECE_glob` (`0,0241`)** e atingiu 100%.
4. **Eficiência e eficácia da `DilatedAttnSCA`:**
   - Melhor ataque calibrado na v3 (`NTGE = 198` com `temp_scaled_marginal`), rodando **3,2× mais rápido** que `CNN1D_SCA` (`65,0 s` vs. `210,3 s`).
5. **Estratégias de mitigação pós-treino:**
   - Quando o modelo apenas desloca `HW = 0` com viés moderado (v3, `CNN1D_SCA`: `2,26×`), `model_marginal_prior` / `temp_scaled_marginal` resgatam **20% → 100%**.
   - Quando o modelo perde capacidade discriminativa em `HW = 0` (v2, `MLP_SCA`: `8,17×`; `DilatedGatedSCA`: `5,14×`), `model_marginal_prior` inverte o erro (`s = 0` cai para 0%), enquanto `exclude_hw0` recupera todas as 5 chaves (**82%** e **94%**).

---

## 5. Limitações Atuais e Próximos Passos

- **Limitação 1 (Simulação):** Os traços são sintéticos (modelo *Hamming Weight* + pulsos gaussianos + ruído branco). Em hardware real existem ruído correlacionado, *coupling*, e vazamentos *Hamming Distance*.
- **Limitação 2 (Sem *seed averaging*):** Cada cenário foi avaliado com 1 semente (`SEED = 42`). Repetir em 3–5 sementes dará barras de erro e confirmará a variância do `hw0_bias_ratio`.
- **Limitação 3 (Sem *domain shift* ainda):** Falta medir o cenário `cross_device` (`PER_TRACE_NORM = False` vs. `True`).

### Sequência recomendada
1. Rodar **`cross_device`** no `mlkem_dl_sca_v3.ipynb` (`PER_TRACE_NORM = False` e depois `True`) para fechar a ablação sintética.
2. Repetir o experimento chave com **múltiplas sementes** (ex.: 3 sementes) para obter média ± desvio-padrão.
3. Migrar o *pipeline* e as métricas de calibração (`hw0_bias_ratio`, `temp_scaled_marginal`, `exclude_hw0`) para um **dataset público real** (ex.: traços reais de **Kyber/ML-KEM** em ARM Cortex-M4 ou **ASCAD**).
