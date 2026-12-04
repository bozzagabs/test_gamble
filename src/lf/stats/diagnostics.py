"""Randomness diagnostics for the Lotofácil history. Each test returns a dict with its numbers."""

from __future__ import annotations

from itertools import combinations, pairwise
from math import sqrt

import numpy as np
import polars as pl
from scipy import stats

from lf.stats.exact import N_DRAW, N_NUM, TOTAL, bh_adjust, hypergeom_pmf, sum_pmf


def indicator(dezenas: list[list[int]]) -> np.ndarray:
    """(N, 25) 0/1 matrix."""
    m = np.zeros((len(dezenas), N_NUM), dtype=np.int8)
    for i, d in enumerate(dezenas):
        m[i, np.asarray(d) - 1] = 1
    return m


def digit_uniformity(ind: np.ndarray) -> dict:
    """Per-number uniformity.

    Counts of an inclusion matrix are NOT multinomial: each number has Var = N*p*(1-p) with
    p = 0.6, and counts are negatively correlated (Cov = N*(-0.01)). The covariance-aware
    statistic is sum((c-e)^2) / (0.25 N) with 24 df. Naive Pearson (c-e)^2/e is miscalibrated
    by a factor 0.6/0.25 = 2.4; both are reported so the difference is visible.
    """
    n = ind.shape[0]
    c = ind.sum(0).astype(float)
    e = n * N_DRAW / N_NUM
    stat = float(((c - e) ** 2).sum() / (0.25 * n))
    naive = float(((c - e) ** 2 / e).sum())
    z = (c - e) / sqrt(n * 0.24)
    p = 2 * stats.norm.sf(np.abs(z))
    return {
        "n": n,
        "expected": e,
        "counts": c.astype(int).tolist(),
        "stat": stat,
        "df": 24,
        "p": float(stats.chi2.sf(stat, 24)),
        "naive_pearson": naive,
        "naive_p": float(stats.chi2.sf(naive, 24)),
        "z": z.tolist(),
        "p_each": p.tolist(),
        "q_bh": bh_adjust(p).tolist(),
    }


def calibration(n: int, reps: int = 400, seed: int = 1) -> dict:
    """Simulate null datasets; show the proper statistic is ~chi2(24) and naive Pearson is not."""
    rng = np.random.default_rng(seed)
    e = n * N_DRAW / N_NUM
    proper, naive = [], []
    for _ in range(reps):
        r = rng.random((n, N_NUM))
        ind = (r.argsort(1).argsort(1) < N_DRAW).sum(0).astype(float)
        proper.append(((ind - e) ** 2).sum() / (0.25 * n))
        naive.append(((ind - e) ** 2 / e).sum())
    return {
        "reps": reps,
        "mean_proper": float(np.mean(proper)),
        "mean_naive": float(np.mean(naive)),
        "reject5_proper": float(np.mean(np.array(proper) > stats.chi2.ppf(0.95, 24))),
        "reject5_naive": float(np.mean(np.array(naive) > stats.chi2.ppf(0.95, 24))),
    }


def sum_ks(sums: np.ndarray, mc: int = 20000, seed: int = 2) -> dict:
    """KS of the observed sums vs the exact pmf; p-value by Monte Carlo (discrete null)."""
    pmf = sum_pmf()
    cdf = np.cumsum(pmf)
    n = len(sums)
    obs = np.bincount(sums, minlength=len(pmf)) / n
    d_obs = float(np.abs(np.cumsum(obs) - cdf).max())
    rng = np.random.default_rng(seed)
    sims = rng.multinomial(n, pmf, size=mc) / n
    d_sim = np.abs(np.cumsum(sims, axis=1) - cdf).max(1)
    mean_exact = float((np.arange(len(pmf)) * pmf).sum())
    return {
        "D": d_obs,
        "p": float((d_sim >= d_obs).mean()),
        "mean_obs": float(sums.mean()),
        "mean_exact": mean_exact,
    }


def parity_runs(ind: np.ndarray) -> dict:
    """Wald-Wolfowitz runs on x_t = 1[#odd >= 8] (odd numbers: 13 of 25)."""
    odd = ind[:, 0::2].sum(1)  # numbers 1,3,...,25 are the 13 odd ones
    x = (odd >= 8).astype(int)
    n1, n0 = int(x.sum()), int((1 - x).sum())
    runs = 1 + int((x[1:] != x[:-1]).sum())
    mu = 2 * n1 * n0 / (n1 + n0) + 1
    var = (mu - 1) * (mu - 2) / (n1 + n0 - 1)
    z = (runs - mu) / sqrt(var)
    return {
        "n1": n1,
        "n0": n0,
        "runs": runs,
        "expected_runs": mu,
        "z": float(z),
        "p": float(2 * stats.norm.sf(abs(z))),
    }


def repetition(dezenas: list[list[int]], maxlag: int = 5) -> dict:
    sets = [set(d) for d in dezenas]
    rep = np.array([len(a & b) for a, b in pairwise(sets)])
    n = len(rep)
    obs = np.bincount(rep, minlength=N_DRAW + 1)[: N_DRAW + 1].astype(float)
    exp = np.array([hypergeom_pmf(k) for k in range(N_DRAW + 1)]) * n
    # pool cells with expected < 5 into the neighbours
    cells_o, cells_e, ao, ae = [], [], 0.0, 0.0
    for o, e in zip(obs, exp):
        ao += o
        ae += e
        if ae >= 5:
            cells_o.append(ao)
            cells_e.append(ae)
            ao = ae = 0.0
    if ae > 0:
        cells_o[-1] += ao
        cells_e[-1] += ae
    co, ce = np.array(cells_o), np.array(cells_e)
    chi = float(((co - ce) ** 2 / ce).sum())
    df = len(co) - 1
    x = rep - rep.mean()
    acf = [float((x[:-k] * x[k:]).sum() / (x * x).sum()) for k in range(1, maxlag + 1)]
    q = n * (n + 2) * sum(a * a / (n - k) for k, a in enumerate(acf, 1))
    return {
        "n": n,
        "mean": float(rep.mean()),
        "mean_exact": 9.0,
        "chi2": chi,
        "df": df,
        "p": float(stats.chi2.sf(chi, df)),
        "acf": acf,
        "bartlett_band": 1.96 / sqrt(n),
        "ljung_box": float(q),
        "ljung_p": float(stats.chi2.sf(q, maxlag)),
        "obs": obs.astype(int).tolist(),
        "exp": exp.round(1).tolist(),
    }


def pairs(ind: np.ndarray) -> dict:
    """300 pair co-occurrence tests, BH-corrected. P(both drawn) = 15*14/(25*24)."""
    n = ind.shape[0]
    p0 = N_DRAW * (N_DRAW - 1) / (N_NUM * (N_NUM - 1))
    co = ind.T.astype(np.int64) @ ind.astype(np.int64)
    rows = []
    for i, j in combinations(range(N_NUM), 2):
        z = (co[i, j] - n * p0) / sqrt(n * p0 * (1 - p0))
        rows.append((i + 1, j + 1, int(co[i, j]), float(z), float(2 * stats.norm.sf(abs(z)))))
    q = bh_adjust(np.array([r[4] for r in rows]))
    out = sorted(zip(rows, q), key=lambda t: t[0][4])[:5]
    # Conditional on the marginals: E[co_ij] = n f_i f_j (p0 / 0.36), 0.36 = 0.6^2.
    f = ind.mean(0)
    zc = np.array(
        [
            (co[i, j] - n * f[i] * f[j] * p0 / 0.36) / sqrt(n * p0 * (1 - p0))
            for i, j in combinations(range(N_NUM), 2)
        ]
    )
    qc = bh_adjust(2 * stats.norm.sf(np.abs(zc)))
    return {
        "n_tests": len(rows),
        "expected": n * p0,
        "min_q": float(q.min()),
        "n_sig_q05": int((q < 0.05).sum()),
        "cond_max_abs_z": float(np.abs(zc).max()),
        "cond_min_q": float(qc.min()),
        "cond_n_sig_q05": int((qc < 0.05).sum()),
        "top": [
            {"pair": (r[0], r[1]), "count": r[2], "z": r[3], "p": r[4], "q": float(qq)}
            for r, qq in out
        ],
    }


def draw_order(order: list[list[int]]) -> dict:
    """Ball-by-ball mean position in the physical draw order. Null: position ~ U{1..15}."""
    pos_sum, pos_n = np.zeros(N_NUM), np.zeros(N_NUM)
    for o in order:
        for pos, b in enumerate(o, 1):
            pos_sum[b - 1] += pos
            pos_n[b - 1] += 1
    mean = pos_sum / pos_n
    var = (N_DRAW**2 - 1) / 12
    z = (mean - 8) / np.sqrt(var / pos_n)
    p = 2 * stats.norm.sf(np.abs(z))
    chi = float((z**2).sum())  # ~ chi2(25) approx (weak dependence)
    return {
        "mean_pos": mean.round(2).tolist(),
        "z": z.tolist(),
        "chi2": chi,
        "p_global": float(stats.chi2.sf(chi, 25)),
        "q_min": float(bh_adjust(p).min()),
    }


def stability(ind: np.ndarray, parts: int = 4) -> dict:
    """Proper uniformity statistic and z of each number across equal time blocks."""
    blocks = np.array_split(np.arange(ind.shape[0]), parts)
    res = []
    for b in blocks:
        u = digit_uniformity(ind[b])
        res.append({"n": len(b), "stat": u["stat"], "p": u["p"], "z": u["z"]})
    return {"blocks": res}


def run_all(df: pl.DataFrame) -> dict:
    dez = df["dezenas"].to_list()
    ind = indicator(dez)
    sums = np.array([sum(d) for d in dez])
    od = df["dezenas_sorteio"].to_list()
    assert all(sorted(a) == b for a, b in zip(od, dez)), "draw order does not match dezenas"
    return {
        "uniformity": digit_uniformity(ind),
        "calibration": calibration(len(dez)),
        "sum_ks": sum_ks(sums),
        "parity_runs": parity_runs(ind),
        "repetition": repetition(dez),
        "pairs": pairs(ind),
        "draw_order": draw_order(od),
        "stability": stability(ind),
        "walk_forward": walk_forward(ind),
        "total_combinations": TOTAL,
    }


def walk_forward(ind: np.ndarray, start: int = 500) -> dict:
    """Out-of-sample 'hot numbers' test. Before each draw t >= start, play the 15 numbers with
    the highest count so far (also the 15 lowest, as a control) and score hits on draw t.
    Null: hits ~ hypergeometric(mean 9, var 1.5), independent across t."""
    n = ind.shape[0]
    cum = np.cumsum(ind, axis=0)
    sd = sqrt(N_DRAW * 0.6 * 0.4 * (N_NUM - N_DRAW) / (N_NUM - 1))
    res = {}
    for name, sign in (("hot", 1), ("cold", -1)):
        hits = np.empty(n - start)
        for k, t in enumerate(range(start, n)):
            pick = np.argsort(sign * cum[t - 1], kind="stable")[::-1][:N_DRAW]
            hits[k] = ind[t, pick].sum()
        m = len(hits)
        z = (hits.mean() - 9.0) / (sd / sqrt(m))
        res[name] = {
            "n": m,
            "mean_hits": float(hits.mean()),
            "z": float(z),
            "p": float(2 * stats.norm.sf(abs(z))),
            "pct_11plus": float((hits >= 11).mean()),
            "pct_11plus_null": float(sum(hypergeom_pmf(k) for k in range(11, 16))),
        }
    return res
