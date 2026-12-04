from __future__ import annotations

from datetime import date


def render(r: dict, first: int, last: int) -> str:
    u, c, k, pr, rp = (
        r["uniformity"],
        r["calibration"],
        r["sum_ks"],
        r["parity_runs"],
        r["repetition"],
    )
    pa, do, wf, st = r["pairs"], r["draw_order"], r["walk_forward"], r["stability"]
    worst = sorted(range(25), key=lambda i: -abs(u["z"][i]))[:5]
    rows = "\n".join(
        f"| {i + 1} | {u['counts'][i]} | {u['expected']:.0f} | {u['z'][i]:+.2f} | "
        f"{u['p_each'][i]:.4f} | {u['q_bh'][i]:.3f} |"
        for i in worst
    )
    blocks = "\n".join(
        f"| {j + 1} | {b['n']} | {b['stat']:.1f} | {b['p']:.4f} | {b['z'][15]:+.2f} |"
        for j, b in enumerate(st["blocks"])
    )
    top = "\n".join(
        f"| {t['pair'][0]}-{t['pair'][1]} | {t['count']} | {t['z']:+.2f} | {t['q']:.4f} |"
        for t in pa["top"][:3]
    )
    return f"""# Diagnóstico de aleatoriedade — Lotofácil

Gerado em {date.today()} · concursos {first}–{last} (N = {u["n"]}). Baseline: sorteio uniforme de
15 em 25 (1 em 3.268.760 por combinação). Todas as p-valores bilaterais; correção BH onde há
múltiplos testes.

## 1. Uniformidade por dezena

Estatística com covariância correta: Σ(c−e)²/(0,25·N), 24 gl (as contagens de inclusão têm
variância N·0,24 e covariância negativa; o Pearson ingênuo Σ(c−e)²/e subestima por 2,4×).

- **χ² = {u["stat"]:.1f}, p = {u["p"]:.4f}** → rejeita uniformidade exata.
- Pearson ingênuo: {u["naive_pearson"]:.1f} (p = {u["naive_p"]:.2f}) — *miscalibrado*.
  Calibração por simulação ({c["reps"]} datasets nulos de mesmo N): média da estatística correta
  {c["mean_proper"]:.1f} (teórico 24) e rejeição a 5% = {c["reject5_proper"]:.1%};
  média do ingênuo {c["mean_naive"]:.1f} e rejeição a 5% = {c["reject5_naive"]:.1%}.

| dezena | saiu | esperado | z | p | q (BH) |
|---|---|---|---|---|---|
{rows}

Estabilidade no tempo (4 blocos cronológicos iguais):

| bloco | n | χ² | p | z da dezena 16 |
|---|---|---|---|---|
{blocks}

## 2. Soma
KS discreto contra a distribuição exata (DP; p por Monte Carlo): D = {k["D"]:.4f}, p = {k["p"]:.3f}.
Média observada {k["mean_obs"]:.2f} vs {k["mean_exact"]:.2f} exata.

## 3. Paridade (corridas)
x = 1[#ímpares ≥ 8]: {pr["runs"]} corridas vs {pr["expected_runs"]:.1f} esperadas,
z = {pr["z"]:+.2f}, p = {pr["p"]:.3f}.

## 4. Repetição do concurso anterior
Média {rp["mean"]:.3f} (exata 9,000). χ² vs hipergeométrico: {rp["chi2"]:.2f} ({rp["df"]} gl),
p = {rp["p"]:.3f}. Autocorrelação lags 1–5: {", ".join(f"{a:+.3f}" for a in rp["acf"])}
(banda ±{rp["bartlett_band"]:.3f}); Ljung-Box p = {rp["ljung_p"]:.3f}.

## 5. Pares ({pa["n_tests"]} testes)
Marginais brutas: {pa["n_sig_q05"]} pares com q < 0,05, mas isso **não** controla as
frequências individuais de cada dezena. Condicionando nas marginais (esperado = N·fᵢ·fⱼ·0,35/0,36):
maior |z| = {pa["cond_max_abs_z"]:.2f}, menor q = {pa["cond_min_q"]:.2f},
{pa["cond_n_sig_q05"]} pares com q < 0,05.

| par | juntos | z | q |
|---|---|---|---|
{top}

## 6. Ordem física de sorteio
Posição média de cada bola (nula: 8,0). χ² global = {do["chi2"]:.1f} (25 gl), p = {do["p_global"]:.3f};
menor q (BH) = {do["q_min"]:.3f}. Sem sinal.

## 7. Teste preditivo fora da amostra (walk-forward)
Antes de cada concurso t ≥ 500, joga-se as 15 dezenas mais frequentes até t−1.

| estratégia | n | acertos médios | z | p | % de 11+ | % de 11+ (nulo) |
|---|---|---|---|---|---|---|
| mais frequentes | {wf["hot"]["n"]} | {wf["hot"]["mean_hits"]:.3f} | {wf["hot"]["z"]:+.2f} | {wf["hot"]["p"]:.3f} | {wf["hot"]["pct_11plus"]:.2%} | {wf["hot"]["pct_11plus_null"]:.2%} |
| menos frequentes | {wf["cold"]["n"]} | {wf["cold"]["mean_hits"]:.3f} | {wf["cold"]["z"]:+.2f} | {wf["cold"]["p"]:.3f} | {wf["cold"]["pct_11plus"]:.2%} | {wf["cold"]["pct_11plus_null"]:.2%} |

## Leitura
Ver o resumo no chat/README: há heterogeneidade estatisticamente detectável por dezena
(sobretudo dezena 16, abaixo do esperado em todos os blocos), mas o efeito é pequeno
(~3 p.p. na maior dezena) e a estratégia de usá-lo não é distinguível de zero fora da amostra.
"""
