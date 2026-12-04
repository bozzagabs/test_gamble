# Diagnóstico de aleatoriedade — Lotofácil

Gerado em 2026-12-04 · concursos 1–3845 (N = 3845). Baseline: sorteio uniforme de
15 em 25 (1 em 3.268.760 por combinação). Todas as p-valores bilaterais; correção BH onde há
múltiplos testes.

## 1. Uniformidade por dezena

Estatística com covariância correta: Σ(c−e)²/(0,25·N), 24 gl (as contagens de inclusão têm
variância N·0,24 e covariância negativa; o Pearson ingênuo Σ(c−e)²/e subestima por 2,4×).

- **χ² = 56.2, p = 0.0002** → rejeita uniformidade exata.
- Pearson ingênuo: 23.4 (p = 0.49) — *miscalibrado*.
  Calibração por simulação (400 datasets nulos de mesmo N): média da estatística correta
  24.1 (teórico 24) e rejeição a 5% = 6.8%;
  média do ingênuo 10.0 e rejeição a 5% = 0.0%.

| dezena | saiu | esperado | z | p | q (BH) |
|---|---|---|---|---|---|
| 16 | 2201 | 2307 | -3.49 | 0.0005 | 0.012 |
| 20 | 2395 | 2307 | +2.90 | 0.0038 | 0.047 |
| 25 | 2388 | 2307 | +2.67 | 0.0077 | 0.056 |
| 8 | 2230 | 2307 | -2.53 | 0.0113 | 0.056 |
| 10 | 2384 | 2307 | +2.53 | 0.0113 | 0.056 |

Estabilidade no tempo (4 blocos cronológicos iguais):

| bloco | n | χ² | p | z da dezena 16 |
|---|---|---|---|---|
| 1 | 962 | 26.8 | 0.3130 | -1.66 |
| 2 | 961 | 29.0 | 0.2203 | -1.75 |
| 3 | 961 | 52.4 | 0.0007 | -1.36 |
| 4 | 961 | 20.9 | 0.6454 | -2.21 |

## 2. Soma
KS discreto contra a distribuição exata (DP; p por Monte Carlo): D = 0.0134, p = 0.374.
Média observada 195.14 vs 195.00 exata.

## 3. Paridade (corridas)
x = 1[#ímpares ≥ 8]: 1822 corridas vs 1842.5 esperadas,
z = -0.69, p = 0.489.

## 4. Repetição do concurso anterior
Média 8.974 (exata 9,000). χ² vs hipergeométrico: 8.66 (7 gl),
p = 0.278. Autocorrelação lags 1–5: +0.030, -0.016, -0.005, -0.025, -0.019
(banda ±0.032); Ljung-Box p = 0.135.

## 5. Pares (300 testes)
Marginais brutas: 7 pares com q < 0,05, mas isso **não** controla as
frequências individuais de cada dezena. Condicionando nas marginais (esperado = N·fᵢ·fⱼ·0,35/0,36):
maior |z| = 1.56, menor q = 1.00,
0 pares com q < 0,05.

| par | juntos | z | q |
|---|---|---|---|
| 11-20 | 1464 | +4.00 | 0.0136 |
| 16-17 | 1230 | -3.91 | 0.0136 |
| 10-25 | 1453 | +3.63 | 0.0230 |

## 6. Ordem física de sorteio
Posição média de cada bola (nula: 8,0). χ² global = 21.9 (25 gl), p = 0.640;
menor q (BH) = 0.518. Sem sinal.

## 7. Teste preditivo fora da amostra (walk-forward)
Antes de cada concurso t ≥ 500, joga-se as 15 dezenas mais frequentes até t−1.

| estratégia | n | acertos médios | z | p | % de 11+ | % de 11+ (nulo) |
|---|---|---|---|---|---|---|
| mais frequentes | 3345 | 9.024 | +1.14 | 0.253 | 10.88% | 10.59% |
| menos frequentes | 3345 | 8.956 | -2.06 | 0.039 | 9.27% | 10.59% |

## Leitura
Ver o resumo no chat/README: há heterogeneidade estatisticamente detectável por dezena
(sobretudo dezena 16, abaixo do esperado em todos os blocos), mas o efeito é pequeno
(~3 p.p. na maior dezena) e a estratégia de usá-lo não é distinguível de zero fora da amostra.
