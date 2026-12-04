# Fase 3 — Rateio, popularidade e acumulado

Gerado em 2026-12-04 · 3408 concursos regulares com dados de arrecadação
(concurso 429–3845). Valores **brutos** (antes de IR).

> Nada aqui altera a probabilidade de qualquer bilhete (1 em 3,268,760). Muda (i) quanto você
> recebe SE acertar 14/15 e (ii) em que concursos jogar.

## 1. Orçamento: o que "mais bilhetes ou mais números" realmente faz
Preço proporcional ao nº de combinações (apostas de 16+ dezenas = C(n,15) bilhetes; confira o
valor no volante, não consegui verificar no site oficial). Logo **P(15) é linear no gasto** e
o EV por real é o mesmo; aposta múltipla não dá desconto e tira o controle de quais
combinações você tem (relevante para a seção 3).

| bilhetes | gasto/concurso | P(15 acertos) | P(14+) | P(11+ ao menos uma vez) |
|---|---|---|---|---|
| 1 | R$ 3.50 | 3.06e-07 (1 em 3,268,760) | 0.005% | 10.6% |
| 10 | R$ 35.00 | 3.06e-06 (1 em 326,876) | 0.046% | 67.3% |
| 30 | R$ 105.00 | 9.18e-06 (1 em 108,959) | 0.138% | 96.5% |
| 100 | R$ 350.00 | 3.06e-05 (1 em 32,688) | 0.461% | 100.0% |
| 300 | R$ 1,050.00 | 9.18e-05 (1 em 10,896) | 1.376% | 100.0% |
| 1,000 | R$ 3,500.00 | 3.06e-04 (1 em 3,269) | 4.515% | 100.0% |
| 10,000 | R$ 35,000.00 | 3.06e-03 (1 em 327) | 36.995% | 100.0% |

Retorno esperado por real gasto (bruto): mediana 0.362, p5 0.351, p95 0.434,
**máximo histórico 0.665**; fração de concursos com EV ≥ 1: 0.0%.
Ou seja, perda esperada ≈ 64% do gasto em um concurso mediano.

## 2. Popularidade do resultado é previsível (fora da amostra)
Variável: log(ganhadores_k / (E·P_k)), com E = combinações vendidas (arrecadação ÷ preço inferido),
sem tendência local. Ridge nas características do resultado (25 dezenas + 10 estruturais).
Treino: primeiros 70% dos concursos; teste: os 30% mais recentes (não vistos).

| faixa | sd(y) | R² treino | R² teste |
|---|---|---|---|
| 11 | 0.077 | 0.598 | **0.714** |
| 12 | 0.144 | 0.588 | **0.669** |
| 13 | 0.252 | 0.479 | **0.502** |
| 14 | 0.397 | 0.409 | **0.404** |

Maiores coeficientes (14 acertos, padronizados): 

| característica | coef |
|---|---|
| consec | -0.153 |
| linha_max | -0.152 |
| linhas_cheias | +0.107 |
| d6 | -0.059 |
| linha_min | +0.056 |
| d16 | -0.056 |
| cols_cheias | +0.053 |
| d1 | -0.048 |

Validação direta na cauda (concursos de teste agrupados pelo score previsto, **antes** de ver
ganhadores):

| grupo | n | ganhadores14 / esperado | prêmio médio 14 | vs. média do teste |
|---|---|---|---|---|
| 5% menos populares | 52 | 0.746 | R$ 2,108 | +26% |
| 10% menos populares | 103 | 0.697 | R$ 2,159 | +29% |
| 20% menos populares | 205 | 0.719 | R$ 2,113 | +27% |
| 50% menos populares | 512 | 0.802 | R$ 1,949 | +17% |

## 3. Quanto isso vale em EV
Usando o valor **validado** da cauda: os 10% menos populares do período de teste pagaram, por
ganhador de 14, +29% sobre a média (1.29×). O modelo, extrapolado aos
melhores bilhetes, prevê 1.75× — otimista nas pontas — então uso 1.29×.

| β (quanto da popularidade da faixa 14 vale para a combinação exata de 15) | fator 14 | fator 15 | ganho de EV por R$ |
|---|---|---|---|
| 0 (só afeta 14) | 1.29× | 1.00× | +0.0078 |
| 0,5 | 1.29× | 1.09× | +0.0143 |
| 1 | 1.29× | 1.18× | +0.0207 |

Base: EV de 0.358 por R$ (concurso sem acumulado). Ganho equivale a reduzir a perda esperada em
1.2%–3.2%. β é desconhecido; por isso o intervalo.

## 4. Acumulado (carry-in): a alavanca maior
c = acumulado trazido ÷ arrecadação do concurso. EV de 15 = (base + c)·(1 − e^(−λ)),
λ = bilhetes vendidos × P15 (outros ganhadores Poisson), com base = 0.08 da arrecadação.

| c | n | EV15 previsto | EV15 realizado | EV total |
|---|---|---|---|---|
| 0.00–0.01 | 2787 | 0.074 | 0.068 | 0.358 |
| 0.01–0.05 | 129 | 0.119 | 0.111 | 0.403 |
| 0.05–0.10 | 447 | 0.142 | 0.133 | 0.426 |
| 0.10–9.99 | 45 | 0.200 | 0.194 | 0.484 |

Modelo calibrado (realizado ligeiramente abaixo do previsto em todas as faixas). Concursos com c ≥ 0,10 devolvem bem mais
que os sem acumulado, mas continuam abaixo de 1. IR de 30% sobre prêmios altos reduz o EV líquido.

## 5. Lista de bilhetes
`out/bilhetes_baixa_popularidade.csv`: 200 bilhetes elegíveis de menor
score (3,170,949 de 3,268,760 combinações elegíveis; só entram bilhetes dentro da
região em que o modelo foi validado, score ≥ -2.11). Distância de Hamming média entre
eles: 5.6 dezenas diferentes (de 15): são parecidos entre si, então seus acertos
de 11+ ficam correlacionados (mesmo EV, mais variância).

## Limites
- Popularidade pode mudar com o comportamento dos apostadores; refaça o ajuste periodicamente.
- β (efeito na combinação exata de 15) não é identificável com ganhadores de 15 (muito ruidoso).
- EV bruto: IR não modelado (limites de isenção não verificados aqui).
- Tudo isso é sobre o **valor** do prêmio, não sobre acertar.
