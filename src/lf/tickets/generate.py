"""Weekly ticket generator.

Pipeline (each layer separate, CLAUDE.md rule 4):
  1. anchors      -> structural filters (retention measured exactly; EV unchanged)
  2. popularity   -> only tickets inside the region where the popularity model was validated,
                     then the lowest predicted popularity (more prize per 14/15 hit)
  3. diversity    -> seeded random draw from that pool, with a minimum Hamming distance
Nothing here changes P(hit) of a ticket: 1 in 3,268,760 for every one of them.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from lf.filters.catalog import (
    CATALOG,
    anchor_mask,
    tight_ranges,
    universe_values,
    values,
)
from lf.stats.diagnostics import indicator
from lf.stats.rateio import (
    PopularityModel,
    all_combinations,
    exposure,
    features,
    regular_contests,
)
from lf.stats.vies import ViesModel


@dataclass
class Plan:
    tickets: np.ndarray  # (n, 25) 0/1
    scores: np.ndarray
    anchors: list[str]
    ranges: dict[str, tuple[int, int]]
    n_total: int
    n_anchor: int
    n_eligible: int
    n_pool: int
    prev: frozenset[int] | None
    floor: float
    bias: np.ndarray | None = None  # P_model/P_uniform of each chosen ticket (None = viés off)
    bias_mean_pool: float | None = None


def _keys(m: np.ndarray) -> np.ndarray:
    return m.astype(np.int64) @ (1 << np.arange(25, dtype=np.int64))


def load_played(path: Path) -> np.ndarray:
    if not path.exists():
        return np.empty(0, dtype=np.int64)
    ks = []
    with open(path) as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            nums = [int(x) for x in row[-15:]]
            ks.append(sum(1 << (n - 1) for n in nums))
    return np.array(ks, dtype=np.int64)


def generate(
    df: pl.DataFrame,
    n: int,
    anchors: list[str],
    tight: bool,
    seed: int,
    dmin: int = 4,
    pool_frac: float = 0.03,
    prev: frozenset[int] | None = None,
    played: np.ndarray | None = None,
    support_q: float = 0.01,
    vies: ViesModel | None = None,
    pop_frac: float = 0.2,
    pick_frac: float = 0.03,
) -> Plan:
    d = regular_contests(df)
    _, e = exposure(d)
    hist = indicator(d["dezenas"].to_list())
    model = PopularityModel().fit(d, e, np.ones(d.height, dtype=bool))
    fh = features(hist)
    lo, hi = np.quantile(fh[:, 25:], 0.005, axis=0), np.quantile(fh[:, 25:], 0.995, axis=0)
    floor = float(np.quantile(model.score(fh), support_q))

    if prev is None and "repeticao" in anchors:
        prev = frozenset(df.sort("concurso")["dezenas"][-1].to_list())
    uv = universe_values(prev)
    ranges = tight_ranges(uv) if tight else None
    am = anchor_mask(uv, anchors, ranges)
    used = {a: ((ranges or {}).get(a, (CATALOG[a].lo, CATALOG[a].hi))) for a in anchors}

    comb = all_combinations()
    score = np.empty(len(comb), dtype=np.float32)
    ok_pop = np.empty(len(comb), dtype=bool)
    for s in range(0, len(comb), 400_000):
        f = features(comb[s : s + 400_000])
        score[s : s + 400_000] = model.score(f)
        ok_pop[s : s + 400_000] = ((f[:, 25:] >= lo) & (f[:, 25:] <= hi)).all(1)
    ok_pop &= score >= floor
    elig = am & ok_pop
    if played is not None and len(played):
        elig &= ~np.isin(_keys(comb), played)

    idx = np.where(elig)[0]
    bias_log = None
    if vies is not None:
        # layer 1 (validated): keep the `pop_frac` least popular eligible tickets;
        # layer 2 (hypothesis): inside it, keep the `pick_frac` with the highest bias ratio.
        bias_log = np.empty(len(comb), dtype=np.float32)
        for s0 in range(0, len(comb), 500_000):
            bias_log[s0 : s0 + 500_000] = vies.log_ratio(comb[s0 : s0 + 500_000])
        low = idx[score[idx] <= np.quantile(score[idx], pop_frac)]
        pool = low[bias_log[low] >= np.quantile(bias_log[low], 1 - pick_frac)]
    else:
        cut = np.quantile(score[idx], pool_frac)
        pool = idx[score[idx] <= cut]
    rng = np.random.default_rng(seed)
    pool = pool.copy()
    rng.shuffle(pool)
    chosen: list[int] = []
    for i in pool:
        if all((comb[i] != comb[j]).sum() // 2 >= dmin for j in chosen):
            chosen.append(int(i))
            if len(chosen) == n:
                break
    if len(chosen) < n:
        raise RuntimeError(f"só {len(chosen)} bilhetes com distância >= {dmin}; reduza dmin")
    sel = np.array(chosen)
    return Plan(
        comb[sel],
        score[sel],
        anchors,
        used,
        len(comb),
        int(am.sum()),
        int(elig.sum()),
        len(pool),
        prev,
        floor,
        None if bias_log is None else np.exp(bias_log[sel].astype(np.float64)),
        None if bias_log is None else float(np.exp(bias_log[pool].astype(np.float64)).mean()),
    )


def describe(t: np.ndarray, prev: frozenset[int] | None) -> list[dict]:
    v = values(t, prev)
    return [{k: int(x[i]) for k, x in v.items()} for i in range(len(t))]


def save_csv(path: Path, plan: Plan, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["semana", "score_popularidade", "vies"] + [f"d{i}" for i in range(1, 16)])
        bias = plan.bias if plan.bias is not None else [float("nan")] * len(plan.tickets)
        for t, s, b in zip(plan.tickets, plan.scores, bias, strict=True):
            w.writerow(
                [label, f"{s:.3f}", "off" if np.isnan(b) else f"{b:.3f}"]
                + [int(j) + 1 for j in np.where(t == 1)[0]]
            )
