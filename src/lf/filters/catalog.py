"""Structural 'anchors' (filters). Each is a range on a feature of the 15-number set.

CLAUDE.md rule 1: an anchor never changes P(hit) of any specific combination. It only
removes combinations; every report must show the retention and say EV does not change.
Exact retention is computed by enumerating all C(25,15) = 3,268,760 combinations.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy import stats

from lf.stats.exact import bh_adjust, hypergeom_pmf
from lf.stats.rateio import all_combinations

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23)
FIB = (1, 2, 3, 5, 8, 13, 21)
MULT3 = (3, 6, 9, 12, 15, 18, 21, 24)
MOLDURA = (1, 2, 3, 4, 5, 6, 10, 11, 15, 16, 20, 21, 22, 23, 24, 25)  # border of the 5x5 grid


@dataclass(frozen=True)
class Anchor:
    name: str
    label: str
    lo: int
    hi: int
    default: bool = True
    needs_prev: bool = False


CATALOG: dict[str, Anchor] = {
    a.name: a
    for a in (
        Anchor("soma", "soma das dezenas", 170, 220),
        Anchor("impares", "quantidade de ímpares", 6, 9),
        Anchor("primos", "quantidade de primos", 4, 7),
        Anchor("repeticao", "repetidas do concurso anterior", 8, 10, needs_prev=True),
        Anchor("moldura", "dezenas na moldura do volante", 7, 12),
        Anchor("consecutivos", "pares de dezenas consecutivas", 3, 14),
        Anchor("mult3", "múltiplos de 3", 3, 6, default=False),
        Anchor("fibonacci", "dezenas de Fibonacci", 2, 5, default=False),
    )
}


def _mask(nums: tuple[int, ...]) -> np.ndarray:
    m = np.zeros(25, dtype=np.int16)
    m[np.asarray(nums) - 1] = 1
    return m


def values(ind: np.ndarray, prev: frozenset[int] | None = None) -> dict[str, np.ndarray]:
    """Feature value of every row of an (n, 25) 0/1 matrix. 'repeticao' needs `prev`."""
    x = ind.astype(np.int16)
    out = {
        "soma": x @ np.arange(1, 26, dtype=np.int16),
        "impares": x[:, 0::2].sum(1),
        "primos": x @ _mask(PRIMES),
        "moldura": x @ _mask(MOLDURA),
        "consecutivos": (x[:, 1:] * x[:, :-1]).sum(1),
        "mult3": x @ _mask(MULT3),
        "fibonacci": x @ _mask(FIB),
    }
    if prev is not None:
        out["repeticao"] = x @ _mask(tuple(prev))
    return out


def passes(dezenas: frozenset[int], ctx: dict, names: list[str]) -> bool:
    """Pure per-set filter: filtro(dezenas, contexto) -> bool. ctx = {'prev': frozenset|None}."""
    ind = np.zeros((1, 25), dtype=np.int8)
    ind[0, [d - 1 for d in dezenas]] = 1
    v = values(ind, ctx.get("prev"))
    return all(CATALOG[n].lo <= int(v[n][0]) <= CATALOG[n].hi for n in names)


def default_names() -> list[str]:
    return [n for n, a in CATALOG.items() if a.default]


def universe_values(prev: frozenset[int] | None, chunk: int = 500_000) -> dict[str, np.ndarray]:
    """Anchor values for ALL 3,268,760 combinations (same row order as all_combinations())."""
    comb = all_combinations()
    parts: dict[str, list[np.ndarray]] = {}
    for s in range(0, len(comb), chunk):
        for k, v in values(comb[s : s + chunk], prev).items():
            parts.setdefault(k, []).append(v.astype(np.int16))
    return {k: np.concatenate(v) for k, v in parts.items()}


def anchor_mask(
    uv: dict[str, np.ndarray], names: list[str], ranges: dict[str, tuple[int, int]] | None = None
) -> np.ndarray:
    """Boolean mask over the universe. `ranges` overrides the catalog ranges (e.g. central 90%)."""
    m = np.ones(len(next(iter(uv.values()))), dtype=bool)
    for n in names:
        lo, hi = (ranges or {}).get(n, (CATALOG[n].lo, CATALOG[n].hi))
        m &= (uv[n] >= lo) & (uv[n] <= hi)
    return m


def tight_ranges(uv: dict[str, np.ndarray], mass: float = 0.90) -> dict[str, tuple[int, int]]:
    """Central-`mass` range of each anchor's exact distribution."""
    return {n: central_range(v, mass)[:2] for n, v in uv.items()}


def central_range(v: np.ndarray, mass: float = 0.90) -> tuple[int, int, float]:
    """Narrowest-from-the-tails range with >= `mass` of the exact distribution."""
    vals, cnt = np.unique(v, return_counts=True)
    cdf = np.cumsum(cnt) / cnt.sum()
    lo = vals[np.searchsorted(cdf, (1 - mass) / 2, side="left")]
    hi = vals[np.searchsorted(cdf, 1 - (1 - mass) / 2, side="left")]
    r = float(((v >= lo) & (v <= hi)).mean())
    return int(lo), int(hi), r


def empirical_table(dez: list[list[int]], uv: dict[str, np.ndarray]) -> list[dict]:
    """Exact vs historical retention of each anchor, binomial p-value, BH q-value."""
    ind = np.zeros((len(dez), 25), dtype=np.int8)
    for i, d in enumerate(dez):
        ind[i, np.asarray(d) - 1] = 1
    base = values(ind, frozenset(dez[0]))  # 'repeticao' replaced below with the true lag-1 value
    rep = np.array([len(set(a) & set(b)) for a, b in pairwise(dez)])
    rows = []
    for n, a in CATALOG.items():
        if n == "repeticao":
            v = rep
            exact = sum(hypergeom_pmf(k) for k in range(a.lo, a.hi + 1))
        else:
            v = base[n]
            exact = float(((uv[n] >= a.lo) & (uv[n] <= a.hi)).mean())
        ok = int(((v >= a.lo) & (v <= a.hi)).sum())
        p = float(stats.binomtest(ok, len(v), exact).pvalue)
        lo, hi, r = central_range(uv[n]) if n in uv else (a.lo, a.hi, exact)
        rows.append(
            {
                "name": n,
                "label": a.label,
                "lo": a.lo,
                "hi": a.hi,
                "default": a.default,
                "exact": exact,
                "hist": ok / len(v),
                "n": len(v),
                "p": p,
                "c90": (lo, hi, r),
            }
        )
    q = bh_adjust(np.array([r["p"] for r in rows]))
    for r, qq in zip(rows, q, strict=True):
        r["q"] = float(qq)
    return rows
