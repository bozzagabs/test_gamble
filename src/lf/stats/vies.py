"""Digit-bias hypothesis, as a frozen, testable model.

Exploratory finding (Phase 2): some numbers appear more/less than 60% of the time (16 low; 20,
25, 10, 11 high). The tilt model  P(S) ∝ Π_{i∈S} w_i  (conditional Poisson) is fitted so that
its inclusion probabilities match the *shrunk* observed frequencies 0.6 + lam*(f - 0.6).

The model is FROZEN at the last contest used to fit it (`through`). Contests after `through`
are genuine out-of-sample data for `forward_test`. Refitting resets that test on purpose.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from math import comb, log
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats
from scipy.optimize import root

from lf.stats.diagnostics import indicator

PATH = Path("data/vies_modelo.json")
LAM_DEFAULT = 0.5  # fraction of the observed deviation assumed real
LOG_C = log(comb(25, 15))


def esym(w: np.ndarray, k: int = 15) -> float:
    """Elementary symmetric polynomial e_k(w), by DP."""
    e = np.zeros(k + 1)
    e[0] = 1.0
    for x in w:
        e[1:] = e[1:] + x * e[:-1]
    return float(e[k])


def _marginals(w: np.ndarray) -> np.ndarray:
    z = esym(w)
    return np.array([w[i] * esym(np.delete(w, i), 14) / z for i in range(len(w))])


@dataclass
class ViesModel:
    w: np.ndarray
    lam: float
    through: int
    n_fit: int
    created: str

    @property
    def log_w(self) -> np.ndarray:
        return np.log(self.w)

    @property
    def log_z(self) -> float:
        return log(esym(self.w))

    def log_ratio(self, ind: np.ndarray) -> np.ndarray:
        """log( P_model(S) / P_uniform(S) ) for each row of an (n,25) 0/1 matrix."""
        return ind.astype(np.float64) @ self.log_w - self.log_z + LOG_C

    def to_json(self) -> str:
        return json.dumps(
            {
                "w": self.w.tolist(),
                "lam": self.lam,
                "through": self.through,
                "n_fit": self.n_fit,
                "created": self.created,
            },
            indent=1,
        )

    @staticmethod
    def from_json(s: str) -> ViesModel:
        d = json.loads(s)
        return ViesModel(np.array(d["w"]), d["lam"], d["through"], d["n_fit"], d["created"])


def fit(df: pl.DataFrame, lam: float = LAM_DEFAULT) -> ViesModel:
    d = df.sort("concurso")
    ind = indicator(d["dezenas"].to_list()).astype(np.float64)
    f = ind.mean(0)
    tgt = 0.6 + lam * (f - 0.6)
    tgt = tgt * 15 / tgt.sum()
    sol = root(lambda lw: _marginals(np.exp(lw)) - tgt, np.zeros(25), method="hybr")
    if not sol.success:
        raise RuntimeError("tilt model did not converge")
    w = np.exp(sol.x)
    w = w / np.exp(np.log(w).mean())  # scale-free; fix normalisation
    return ViesModel(w, lam, int(d["concurso"][-1]), d.height, str(date.today()))


def load_or_freeze(df: pl.DataFrame, path: Path = PATH) -> tuple[ViesModel, bool]:
    """Returns (model, created_now). The model is frozen on first use."""
    if path.exists():
        return ViesModel.from_json(path.read_text()), False
    m = fit(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(m.to_json())
    return m, True


def forward_test(df: pl.DataFrame, m: ViesModel, n_null: int = 200_000, seed: int = 11) -> dict:
    """Out-of-sample test on contests after `m.through`.

    Statistic: mean over new draws of log(P_model/P_uniform). Null (uniform sorteio):
    distribution of that statistic obtained from `n_null` uniform draws. One-sided: bias real
    => larger mean."""
    new = df.filter(pl.col("concurso") > m.through).sort("concurso")
    n = new.height
    rng = np.random.default_rng(seed)
    r = rng.random((n_null, 25))
    null_ind = (r.argsort(1).argsort(1) < 15).astype(np.int8)
    null = m.log_ratio(null_ind)
    out = {
        "through": m.through,
        "n_new": n,
        "null_mean": float(null.mean()),
        "null_sd": float(null.std()),
    }
    if n == 0:
        return {**out, "obs_mean": None, "z": None, "p_one_sided": None}
    obs = m.log_ratio(indicator(new["dezenas"].to_list()))
    z = (obs.mean() - null.mean()) / (null.std() / np.sqrt(n))
    return {
        **out,
        "obs_mean": float(obs.mean()),
        "z": float(z),
        "p_one_sided": float(stats.norm.sf(z)),
    }
