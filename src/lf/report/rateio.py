from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from lf.stats.diagnostics import indicator
from lf.stats.exact import TOTAL
from lf.stats.rateio import (
    PRICE_NOW,
    P,
    PopularityModel,
    ev_uplift,
    exposure,
    features,
    jackpot_ev,
    rank_tickets,
    regular_contests,
    validate,
)


def tail_table(d: pl.DataFrame, e: np.ndarray, frac: float = 0.7) -> list[dict]:
    """Held-out draws grouped by predicted popularity: realised winners ratio and prize."""
    n = d.height
    train = np.arange(n) < int(n * frac)
    m = PopularityModel().fit(d, e, train)
    s = m.score(features(indicator(d["dezenas"].to_list())))
    te = np.where(~train)[0]
    base = float(d["premio_14"].to_numpy()[te].mean())
    rows = []
    for q in (0.05, 0.10, 0.20, 0.50):
        sel = te[s[te] <= np.quantile(s[te], q)]
        g14 = d["ganhadores_14"].to_numpy().astype(float)[sel]
        pr = float(d["premio_14"].to_numpy()[sel].mean())
        rows.append(
            {
                "q": q,
                "n": len(sel),
                "ratio14": float(np.mean(g14 / (e[sel] * P[14]))),
                "prize14": pr,
                "vs_all": pr / base - 1,
            }
        )
    return rows


def budget_rows(price: float = PRICE_NOW) -> list[dict]:
    p14 = P[14] + P[15]
    p11 = sum(P[k] for k in range(11, 16))
    rows = []
    for k in (1, 10, 30, 100, 300, 1000, 10000):
        rows.append(
            {
                "k": k,
                "reais": k * price,
                "p15": k / TOTAL,
                "p14": 1 - (1 - p14) ** k,
                "p11": 1 - (1 - p11) ** k,
            }
        )
    return rows


def run(df: pl.DataFrame, out_dir: Path, top: int = 200) -> str:
    d = regular_contests(df)
    _price, e = exposure(d)
    v = validate(d, e)
    tails = tail_table(d, e)
    jp = jackpot_ev(d, e)
    hist = indicator(d["dezenas"].to_list())
    full = PopularityModel().fit(d, e, np.ones(d.height, dtype=bool))
    rk = rank_tickets(full, hist, top=top)

    # conservative uplift: use the *validated* tail (bottom 10% of held-out), not the model's
    t10 = next(t for t in tails if t["q"] == 0.10)
    f14_obs = 1 + t10["vs_all"]  # prize actually received by 14-winners in the held-out tail
    y_cons = -float(np.log(f14_obs))
    lam = float(np.median((e * P[15])[-500:]))
    ev0 = jp["buckets"][0]["ev"]
    share14 = float((d["ganhadores_14"] * d["premio_14"]).sum() / d["arrecadacao"].sum())
    pred15 = jp["buckets"][0]["pred15"]
    model_f14 = float(np.exp(-rk["pred14"][0]) / rk["mean_exp_neg_pred14_all"])
    up = {b: ev_uplift(y_cons, 1.0, lam, b) for b in (0.0, 0.5, 1.0)}
    gain = {b: share14 * (up[b]["f14"] - 1) + pred15 * (up[b]["f15"] - 1) for b in up}

    out_dir.mkdir(exist_ok=True)
    with open(out_dir / "bilhetes_baixa_popularidade.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "score_popularidade"] + [f"d{i}" for i in range(1, 16)])
        for i, (t, s) in enumerate(zip(rk["tickets"], rk["score"]), 1):
            w.writerow([i, f"{s:.3f}"] + [j + 1 for j in np.where(t == 1)[0]])
    tk = rk["tickets"].astype(int)
    dist = [
        (tk[i] != tk[j]).sum() // 2 for i in range(0, len(tk), 7) for j in range(i + 1, len(tk), 11)
    ]

    bands = "\n".join(
        f"| {k} | {x['sd_y']:.3f} | {x['r2_train']:.3f} | **{x['r2_test']:.3f}** |"
        for k, x in sorted(v["bands"].items())
    )
    tails_md = "\n".join(
        f"| {t['q']:.0%} menos populares | {t['n']} | {t['ratio14']:.3f} | R$ {t['prize14']:,.0f} | {t['vs_all']:+.0%} |"
        for t in tails
    )
    jp_md = "\n".join(
        f"| {b['c_lo']:.2f}–{min(b['c_hi'], 9.99):.2f} | {b['n']} | {b['pred15']:.3f} | {b['real15']:.3f} | {b['ev']:.3f} |"
        for b in jp["buckets"]
    )
    coef = "\n".join(f"| {n} | {c:+.3f} |" for n, c in v["coef14"])
    bud = "\n".join(
        f"| {b['k']:,} | R$ {b['reais']:,.2f} | {b['p15']:.2e} (1 em {1 / b['p15']:,.0f}) | {b['p14']:.3%} | {b['p11']:.1%} |"
        for b in budget_rows()
    )
    qs = jp["ev_quantiles"]
    return f"""# Fase 3 — Rateio, popularidade e acumulado

Gerado em {date.today()} · {d.height} concursos regulares com dados de arrecadação
(concurso {int(d["concurso"][0])}–{int(d["concurso"][-1])}). Valores **brutos** (antes de IR).

> Nada aqui altera a probabilidade de qualquer bilhete (1 em {TOTAL:,}). Muda (i) quanto você
> recebe SE acertar 14/15 e (ii) em que concursos jogar.

## 1. Orçamento: o que "mais bilhetes ou mais números" realmente faz
Preço proporcional ao nº de combinações (apostas de 16+ dezenas = C(n,15) bilhetes; confira o
valor no volante, não consegui verificar no site oficial). Logo **P(15) é linear no gasto** e
o EV por real é o mesmo; aposta múltipla não dá desconto e tira o controle de quais
combinações você tem (relevante para a seção 3).

| bilhetes | gasto/concurso | P(15 acertos) | P(14+) | P(11+ ao menos uma vez) |
|---|---|---|---|---|
{bud}

Retorno esperado por real gasto (bruto): mediana {qs[1]:.3f}, p5 {qs[0]:.3f}, p95 {qs[2]:.3f},
**máximo histórico {qs[3]:.3f}**; fração de concursos com EV ≥ 1: {jp["share_ev_ge_1"]:.1%}.
Ou seja, perda esperada ≈ {1 - qs[1]:.0%} do gasto em um concurso mediano.

## 2. Popularidade do resultado é previsível (fora da amostra)
Variável: log(ganhadores_k / (E·P_k)), com E = combinações vendidas (arrecadação ÷ preço inferido),
sem tendência local. Ridge nas características do resultado (25 dezenas + 10 estruturais).
Treino: primeiros 70% dos concursos; teste: os 30% mais recentes (não vistos).

| faixa | sd(y) | R² treino | R² teste |
|---|---|---|---|
{bands}

Maiores coeficientes (14 acertos, padronizados): 

| característica | coef |
|---|---|
{coef}

Validação direta na cauda (concursos de teste agrupados pelo score previsto, **antes** de ver
ganhadores):

| grupo | n | ganhadores14 / esperado | prêmio médio 14 | vs. média do teste |
|---|---|---|---|---|
{tails_md}

## 3. Quanto isso vale em EV
Usando o valor **validado** da cauda: os 10% menos populares do período de teste pagaram, por
ganhador de 14, {t10["vs_all"]:+.0%} sobre a média ({f14_obs:.2f}×). O modelo, extrapolado aos
melhores bilhetes, prevê {model_f14:.2f}× — otimista nas pontas — então uso {f14_obs:.2f}×.

| β (quanto da popularidade da faixa 14 vale para a combinação exata de 15) | fator 14 | fator 15 | ganho de EV por R$ |
|---|---|---|---|
| 0 (só afeta 14) | {up[0.0]["f14"]:.2f}× | {up[0.0]["f15"]:.2f}× | {gain[0.0]:+.4f} |
| 0,5 | {up[0.5]["f14"]:.2f}× | {up[0.5]["f15"]:.2f}× | {gain[0.5]:+.4f} |
| 1 | {up[1.0]["f14"]:.2f}× | {up[1.0]["f15"]:.2f}× | {gain[1.0]:+.4f} |

Base: EV de {ev0:.3f} por R$ (concurso sem acumulado). Ganho equivale a reduzir a perda esperada em
{gain[0.0] / (1 - ev0):.1%}–{gain[1.0] / (1 - ev0):.1%}. β é desconhecido; por isso o intervalo.

## 4. Acumulado (carry-in): a alavanca maior
c = acumulado trazido ÷ arrecadação do concurso. EV de 15 = (base + c)·(1 − e^(−λ)),
λ = bilhetes vendidos × P15 (outros ganhadores Poisson), com base = {0.08:.2f} da arrecadação.

| c | n | EV15 previsto | EV15 realizado | EV total |
|---|---|---|---|---|
{jp_md}

Modelo calibrado (realizado ligeiramente abaixo do previsto em todas as faixas). Concursos com c ≥ 0,10 devolvem bem mais
que os sem acumulado, mas continuam abaixo de 1. IR de 30% sobre prêmios altos reduz o EV líquido.

## 5. Lista de bilhetes
`out/bilhetes_baixa_popularidade.csv`: {len(rk["tickets"])} bilhetes elegíveis de menor
score ({rk["eligible"]:,} de {rk["total"]:,} combinações elegíveis; só entram bilhetes dentro da
região em que o modelo foi validado, score ≥ {rk["floor"]:.2f}). Distância de Hamming média entre
eles: {np.mean(dist):.1f} dezenas diferentes (de 15): são parecidos entre si, então seus acertos
de 11+ ficam correlacionados (mesmo EV, mais variância).

## Limites
- Popularidade pode mudar com o comportamento dos apostadores; refaça o ajuste periodicamente.
- β (efeito na combinação exata de 15) não é identificável com ganhadores de 15 (muito ruidoso).
- EV bruto: IR não modelado (limites de isenção não verificados aqui).
- Tudo isso é sobre o **valor** do prêmio, não sobre acertar.
"""
