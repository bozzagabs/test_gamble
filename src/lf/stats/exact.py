"""Exact distributions for Lotofácil (25 numbers, 15 drawn). No normal approximations."""

from __future__ import annotations

from math import comb

import numpy as np

N_NUM, N_DRAW = 25, 15
TOTAL = comb(N_NUM, N_DRAW)  # 3_268_760


def hypergeom_pmf(k: int, drawn: int = N_DRAW, pool: int = N_NUM, hit: int = N_DRAW) -> float:
    """P(|A ∩ B| = k) for B fixed of size `hit`, A random `drawn`-subset of `pool`."""
    return comb(hit, k) * comb(pool - hit, drawn - k) / comb(pool, drawn)


def sum_pmf() -> np.ndarray:
    """Exact pmf of the sum of a random 15-subset of 1..25, by DP. Index = sum value."""
    smax = sum(range(1, N_NUM + 1))
    dp = np.zeros((N_DRAW + 1, smax + 1), dtype=object)
    dp[0][0] = 1
    for n in range(1, N_NUM + 1):
        for k in range(min(n, N_DRAW), 0, -1):
            dp[k][n:] = dp[k][n:] + dp[k - 1][: smax + 1 - n]
    out = np.array([int(x) for x in dp[N_DRAW]], dtype=float)
    assert int(sum(dp[N_DRAW])) == TOTAL
    return out / TOTAL


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = p[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out
