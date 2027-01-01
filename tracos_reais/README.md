# O ataque e o viés de `HW = 0` em traços reais de ML-KEM-512

Dados: [Zenodo 25553043](https://doi.org/10.5281/zenodo.25553043) (Lopez Matos, CC BY 4.0) · Alvo: multiplicação ponto a ponto (basemul) da decapsulação, PQClean ML-KEM-512, STM32F303 numa ChipWhisperer-Lite.

## Resumo

Esta pasta leva o estudo dos traços sintéticos (v1 a v4) para traços reais. O mesmo firmware roda sem máscara e com mascaramento aritmético de 1ª ordem (s = s1 + s2 mod q).

- **Sem máscara**, uma CPA simples põe a chave em 1º lugar em 67% dos coeficientes com 12 traços e em 97% com 50. Uma rede pequena (MLP) treinada nos traços mascarados chega a 75% com 5 traços e a 97% com 8.
- **Com máscara**, a CPA de 1ª ordem não acha nenhum dos 106 coeficientes, mesmo com 10 000 traços (posto mediano 1788 de 3329, perto do acaso).
- Mas cada parte da máscara vaza forte: correlação de 0,92 a 0,94 com o valor certo, e a rede tira 1,84 bit por intermediário (nos traços sintéticos da v3 era 0,04 bit).
- Num ataque de **2ª ordem semi-real** (traços reais das duas partes, pareados por rótulo), a rede acha 86% dos coeficientes com 20 traços e 100% com 40. O controle com pareamento aleatório fica no acaso (0%, posto mediano 1442).
- **Viés de HW=0 em dados reais:** a razão P_modelo(0)/P_real(0) deu 1,09 (parte 1) e 1,04 (parte 2), dentro da faixa segura de 0,95 a 1,25 achada nos traços sintéticos. Aqui o `exclude_hw0` não ajuda (com 20 traços: 80% contra 86% do `data_prior`). Isso bate com o relatório deste repositório: a correção só serve quando o modelo erra o peso da classe rara.

![Taxa de sucesso contra número de traços](figuras/sucesso_vs_tracos.png)

Figura 1. Fração dos 106 coeficientes em que a chave verdadeira fica em 1º lugar entre 3329 candidatos, por número de traços de ataque. As faixas são intervalos de Wilson de 95% com n = 106 coeficientes. O X vermelho é a CPA de 1ª ordem com máscara: 0 de 106 com 10 000 traços.

## Números

| Ataque | Traços | Coeficientes em 1º lugar |
|---|---:|---:|
| CPA, sem máscara | 8 / 12 / 50 / 100 | 28% / 67% / 97% / 99% |
| MLP, sem máscara | 3 / 5 / 8 / 12 | 20% / 75% / 97% / 98% |
| CPA 1ª ordem, com máscara | 10 000 | 0% |
| MLP 2ª ordem semi-real, com máscara (`data_prior`) | 10 / 20 / 40 | 29% / 86% / 100% |
| MLP 2ª ordem semi-real, com máscara (`exclude_hw0`) | 10 / 20 / 40 | 30% / 80% / 99,7% |
| Controle: pareamento aleatório | 80 | 0% |

| Medida | Parte 1 | Parte 2 |
|---|---:|---:|
| Informação percebida (bits por intermediário) | 1,842 | 1,864 |
| Acurácia em 17 classes de HW | 46,4% | 46,8% |
| Razão de viés em HW=0 | 1,09× | 1,04× |
| Linha de base clássica LDA, PI (parte 1) | 0,959 | — |

TVLA (fixo contra aleatório na chave, 3000 traços por grupo, limiar 4,5): |t| máximo de 92,2 sem máscara, 62,7 com máscara fixa e **28,9 com máscara completa**. Na máscara completa os 133 pontos acima do limiar ficam todos nas amostras 0 a 252, antes do primeiro produto (por volta da amostra 300). Minha hipótese, não confirmada: o vazamento vem da divisão da chave, que roda logo antes do gatilho e mexe com s sem máscara.

## O que foi feito

1. Com o firmware publicado junto da base, calculei os intermediários exatos do PQClean: o produto de Montgomery `fqmul(s_j, û_j)` e o produto com o vizinho do par, dois por coeficiente.
2. Recriei as máscaras de cada traço a partir da semente guardada (xoshiro128**, little-endian, 512 amostras por execução, bloco 1 + i). Conferi: a correlação com a máscara recriada é de 0,93.
3. Fiz a CPA com os pontos de vazamento achados numa campanha separada (semente 7101) e o ataque em outras 1500 execuções.
4. Treinei uma MLP 81-256-256-17 com janelas de 81 amostras, numa CPU, em cerca de 75 s. Foram 8000 traços de treino e 2000 de teste por janela de parte, e o mesmo modelo serve para todos os coeficientes.
5. No ataque de 2ª ordem, a verossimilhança das duas partes é combinada por convolução circular em Z_q: score(s) = Σ log Σ_m p1(m) p2(s − m).

## Limites (leia antes de citar)

- **As duas partes vêm de execuções diferentes.** As janelas 1 e 2 foram capturadas em campanhas separadas, com sementes de máscara diferentes. Por isso não existe nenhum traço em que s1 e s2 venham da mesma execução, e um ataque de 2ª ordem 100% real não é possível com este dataset. O ataque "semi-real" pareia cada traço real da parte 1 com um traço real da parte 2 cujos rótulos verdadeiros batem com s − m. Isso supõe que o vazamento depende só do peso de Hamming e que o ruído das duas janelas é independente. Os dois resultados são otimistas para quem ataca.
- **Uma chave só** (vetor KAT 0) em todas as capturas. A portabilidade testada aqui é entre campanhas e entre código com e sem máscara no mesmo chip. Não é entre chaves nem entre placas.
- Os pontos de vazamento da rede foram achados com as máscaras conhecidas, como num ataque perfilado padrão.
- Ficaram de fora o dataset 15614359 (6,1 GB, outra implementação) e os outros 406 coeficientes (pasta 08).

## Rodada 2: o viés de HW=0 aparece em traços reais?

**Resposta curta:** aparece, mas só com pouco sinal. Com o sinal natural deste chip, o ataque não cai nem com um viés de 16×. Com ruído forte somado, ele cai, e a fronteira fica perto da achada nos traços sintéticos. As duas correções consertam.

![Viés em HW=0 contra sucesso do ataque](figuras/vies_hw0_tracos_reais.png)

Figura 2. Teste de injeção de viés em traços reais. A probabilidade de HW=0 dada pela rede foi multiplicada por 1 a 8 e renormalizada. O eixo x é a razão resultante nos traços de ataque. Foram 256 traços por coeficiente, ruído somado de 16× o desvio da janela e 3 sementes (uma linha por semente).

### 1. Redes enfraquecidas naturalmente (36 redes)

Variei três coisas: o tamanho do treino (50, 250 e 2000 traços por parte), o ruído somado (0, 1, 2 e 4× o desvio mediano da janela, que é de 8,54 unidades do ADC) e a semente (3). Todas treinaram 3000 passos.

- A razão de viés medida nos traços de teste ficou entre **0,18× e 1,29×**. Nenhuma rede passou de 1,4× sozinha. Nos traços de ataque, que vêm de outra campanha, a razão pode ser maior: a rede de 2000 traços com ruído 2× (semente 0) foi de 1,18× nos de teste para 3,13× nos de ataque, e mesmo assim acertou 98%.
- Com 16 traços, o ataque sem correção acertou de 96% a 98% dos coeficientes em todos os casos, menos nas redes de 50 traços com ruído 4×, que ficaram entre 73% e 80%.
- **A informação percebida (PI) engana, como nos traços sintéticos.** As redes de 50 traços com ruído 2× deram PI entre 0,07 e 0,18 bit e ainda assim acertaram 98%. Elas ficam confiantes demais, o que pune a entropia cruzada sem estragar a ordem dos palpites.
- **O `exclude_hw0` pode criar a própria falha.** Ao ignorar HW=0, o palpite s=0 passa a ter pontuação exatamente zero. Quando a rede é confiante demais, os palpites certos acumulam pontuação negativa e o s=0 vence. Nas redes de 50 traços com ruído 2×, o s=0 tomou o 1º lugar em 50% a 56% dos coeficientes. Com ruído 4×, em 100%.

### 2. Viés injetado de propósito

- **Sinal natural** (rede de 2000 traços, ruído 2×): mesmo multiplicando P(HW=0) por 64 (razão de 16× nos traços de ataque), o ataque com 16 traços ficou em 98%. Cada traço tem informação demais contra HW=0 para o viés virar o jogo.
- **Ruído de 8×:** só com razão de 8,9× apareceu um pouco de sequestro (4% dos coeficientes).
- **Ruído de 16×** (Figura 2, 3 sementes, 256 traços):

| Razão de viés | Sem correção | model_marginal | exclude_hw0 |
|---|---:|---:|---:|
| 0,52 a 1,41× | 98% a 99% | 98% a 99% | 98% a 99% |
| 1,56 a 1,87× | 88% a 96% | 98% a 99% | 98% a 99% |
| 2,07 a 2,80× | 43% a 60% | 98% a 99% | 98% a 99% |
| 3,10 a 3,72× | 23% a 39% | 98% a 99% | 98% a 99% |
| 4,13 a 7,38× | 0% a 12% | 98% a 99% | 98% a 99% |

Nos casos de falha, quem toma o 1º lugar é o s=0: a fração sequestrada sobe de 0% para 88% a 100%. É o mesmo mecanismo do relatório, agora medido em hardware real. A fronteira aqui fica entre 1,4× e 2×. Com traços sintéticos, 1,40× já dava 60% e 1,64× já colapsava.

### O que isso muda nas conclusões

1. O modo de falha é real e se reproduz em traços físicos, mas **depende da relação sinal-ruído**. Com o vazamento forte deste Cortex-M4 sem proteção, ele não aparece. Ele deve importar mais em alvos ruidosos ou protegidos, que é justo onde o DL-SCA é usado.
2. O `model_marginal` foi a correção mais segura aqui. O `exclude_hw0` conserta o viés, mas pode criar o sequestro sozinho quando a rede é confiante demais. Vale ou tirar o s=0 da regra ou testá-lo à parte.
3. Limite: a chave KAT não tem nenhum coeficiente s=0 entre os 106 atacados. Por isso a falha espelhada (o s=0 verdadeiro se perder quando o viés é baixo) não pôde ser testada aqui.

## Como rodar

```
pip install numpy scikit-learn torch matplotlib
```

Baixe `mlkem512-stm32f303-cpa-dataset.zip` (0,9 GB) da [base no Zenodo](https://doi.org/10.5281/zenodo.25553043), extraia e rode nesta ordem, dentro desta pasta:

```
export MLKEM_DADOS=/caminho/mlkem512-stm32f303-cpa-dataset/data
python rodada1_ataques.py
python rodada2_vies_hw0.py
```

Não precisa de GPU. Testado em uma máquina com 16 GB de memória. Os traços não estão neste repositório. Os números de cada rodada ficam em [`resultados/`](resultados/).
