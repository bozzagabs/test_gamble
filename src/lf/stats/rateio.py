"""Phase 3: prize-sharing (rateio) analysis.

Three separable layers (CLAUDE.md rule 4):
  (a) price/exposure model     -> E_t, expected number of 15-combinations sold per contest
  (b) popularity model         -> how many winners the *draw* attracts, predicted from its features
  (c) jackpot (carry-in) model -> EV per real as a function of the accumulated prize

Nothing here changes P(hit). It changes E[prize | hit] and the *choice of when to play*.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import polars as pl

from lf.stats.diagnostics import indicator
from lf.stats.exact import N_NUM, hypergeom_pmf

P = {k: hypergeom_pmf(k) for k in range(11, 16)}
PRICES = np.array([1.25, 1.5, 2.0, 2.5, 3.0, 3.5])
PRICE_NOW = 3.5
BASE15 = 0.08  # empirical: share of arrecadacao going to the 15-hit pool (median, see report)


def regular_contests(df: pl.DataFrame) -> pl.DataFrame:
    """Contests with sales data, non-special, with a known carry-in (jackpot brought forward)."""
    d = df.sort("concurso").with_columns(carry_in=pl.col("acumulado_proximo").shift(1))
    return d.filter(
        (pl.col("arrecadacao") > 0) & (~pl.col("especial")) & pl.col("carry_in").is_not_null()
    )


def exposure(d: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Infer the ticket price regime from sales / (winners11 / P11), snap to known prices.

    Returns (price, E) with E = arrecadacao / price = number of 15-combinations sold."""
    ph = (d["arrecadacao"] / (d["ganhadores_11"] / P[11])).to_numpy()
    n = len(ph)
    rm = np.array([np.median(ph[max(0, i - 50) : i + 51]) for i in range(n)])
    price = PRICES[np.abs(rm[:, None] - PRICES).argmin(1)]
    return price, d["arrecadacao"].to_numpy() / price


def features(ind: np.ndarray) -> np.ndarray:
    """Popularity-relevant features of a set of 15 numbers on the 5x5 volante.

    25 centered inclusion indicators + structural features (consecutive pairs, low numbers,
    sum, odd count, row/column extremes, full rows/columns)."""
    n = ind.shape[0]
    x = ind.astype(np.float32)
    cons = (x[:, 1:] * x[:, :-1]).sum(1)
    grid = x.reshape(n, 5, 5)
    rows, cols = grid.sum(2), grid.sum(1)
    extra = np.column_stack(
        [
            cons,
            x[:, :12].sum(1),
            (x * np.arange(1, 26)).sum(1) / 10,
            x[:, 0::2].sum(1),
            rows.max(1),
            rows.min(1),
            cols.max(1),
            cols.min(1),
            (rows == 5).sum(1),
            (cols == 5).sum(1),
        ]
    )
    return np.column_stack([x - 0.6, extra]).astype(np.float32)


def _ridge(z: np.ndarray, y: np.ndarray, lam: float = 50.0) -> np.ndarray:
    a = np.column_stack([np.ones(len(z)), z])
    pen = np.eye(a.shape[1])
    pen[0, 0] = 0
    return np.linalg.solve(a.T @ a + lam * pen, a.T @ y)


def _r2(z: np.ndarray, y: np.ndarray, b: np.ndarray) -> float:
    p = np.column_stack([np.ones(len(z)), z]) @ b
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


class PopularityModel:
    """log(winners_k / (E * P_k)), detrended, ridge on draw features, for k in (13, 14)."""

    def __init__(self, ks: tuple[int, ...] = (13, 14)):
        self.ks = ks
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.coef: dict[int, np.ndarray] = {}
        self.sigma: dict[int, float] = {}
        self.scale: dict[int, float] = {}

    def _y(self, d: pl.DataFrame, e: np.ndarray, k: int) -> np.ndarray:
        g = d[f"ganhadores_{k}"].to_numpy().astype(float)
        y = np.log(np.maximum(g, 1) / (e * P[k]))
        n = len(y)
        trend = np.array([np.median(y[max(0, i - 100) : i + 101]) for i in range(n)])
        return y - trend  # removes level shifts (price/regime changes, promotions)

    def fit(self, d: pl.DataFrame, e: np.ndarray, train: np.ndarray) -> PopularityModel:
        f = features(indicator(d["dezenas"].to_list()))
        self.mu, self.sd = f[train].mean(0), f[train].std(0) + 1e-9
        z = (f - self.mu) / self.sd
        for k in self.ks:
            y = self._y(d, e, k)
            self.coef[k] = _ridge(z[train], y[train])
            pred = np.column_stack([np.ones(train.sum()), z[train]]) @ self.coef[k]
            self.sigma[k] = float(np.std(y[train] - pred))
            self.scale[k] = float(np.std(pred))  # fixed at fit time, never input-dependent
        return self

    def predict(self, f: np.ndarray, k: int) -> np.ndarray:
        assert self.mu is not None and self.sd is not None
        z = (f - self.mu) / self.sd
        return np.column_stack([np.ones(len(z)), z]) @ self.coef[k]

    def score(self, f: np.ndarray) -> np.ndarray:
        """Predicted log-popularity, average of the standardised 13- and 14-band predictions."""
        return np.mean([self.predict(f, k) / self.scale[k] for k in self.ks], 0)


def validate(d: pl.DataFrame, e: np.ndarray, frac: float = 0.7) -> dict:
    """Train on the first `frac` of the history; evaluate on the later, unseen contests."""
    n = d.height
    train = np.arange(n) < int(n * frac)
    m = PopularityModel().fit(d, e, train)
    f = features(indicator(d["dezenas"].to_list()))
    out: dict = {"n_train": int(train.sum()), "n_test": int((~train).sum()), "bands": {}}
    z = (f - m.mu) / m.sd
    for k in m.ks + (11, 12):
        y = m._y(d, e, k)
        b = m.coef[k] if k in m.coef else _ridge(z[train], y[train])
        out["bands"][k] = {
            "sd_y": float(y.std()),
            "r2_train": _r2(z[train], y[train], b),
            "r2_test": _r2(z[~train], y[~train], b),
        }
    # quintiles of the held-out draws by predicted popularity -> realised winners ratio
    s = m.score(f[~train])
    q = np.digitize(s, np.quantile(s, [0.2, 0.4, 0.6, 0.8]))
    rows = []
    for i in range(5):
        sel = np.where(~train)[0][q == i]
        r = {"quintile": i + 1, "n": len(sel)}
        for k in (13, 14):
            g = d[f"ganhadores_{k}"].to_numpy().astype(float)[sel]
            r[f"ratio{k}"] = float(np.mean(g / (e[sel] * P[k])))
            pr = d[f"premio_{k}"].to_numpy()[sel]
            r[f"prize{k}"] = float(np.mean(pr))
        rows.append(r)
    out["quintiles"] = rows
    names = [f"d{i}" for i in range(1, 26)] + [
        "consec",
        "baixas<=12",
        "soma",
        "impares",
        "linha_max",
        "linha_min",
        "col_max",
        "col_min",
        "linhas_cheias",
        "cols_cheias",
    ]
    full = PopularityModel().fit(d, e, np.ones(n, dtype=bool))
    out["coef14"] = sorted(zip(names, full.coef[14][1:].tolist()), key=lambda t: -abs(t[1]))[:8]
    return out


def jackpot_ev(d: pl.DataFrame, e: np.ndarray) -> dict:
    """EV per real spent vs carry-in c = accumulated / sales.

    15-band per real = (BASE15 + c) * (1 - exp(-lam)),  lam = E * P15  (Poisson other winners).
    Fixed bands (11-13) and the 14 band are taken at their realised historical return."""
    arrec = d["arrecadacao"].to_numpy()
    c = d["carry_in"].to_numpy() / arrec
    lam = e * P[15]
    fixed = (
        sum((d[f"ganhadores_{k}"] * d[f"premio_{k}"]).sum() for k in (11, 12, 13, 14)) / arrec.sum()
    )
    ev = fixed + (BASE15 + c) * (1 - np.exp(-lam))
    real15 = d["ganhadores_15"].to_numpy() * d["premio_15"].to_numpy() / arrec
    bins = [0, 0.01, 0.05, 0.1, 10]
    idx = np.digitize(c, bins[1:-1])
    buckets = []
    for i in range(len(bins) - 1):
        m = idx == i
        if m.any():
            buckets.append(
                {
                    "c_lo": bins[i],
                    "c_hi": bins[i + 1],
                    "n": int(m.sum()),
                    "pred15": float(((BASE15 + c[m]) * (1 - np.exp(-lam[m]))).mean()),
                    "real15": float(real15[m].mean()),
                    "ev": float(ev[m].mean()),
                }
            )
    return {
        "fixed_plus_14": float(fixed),
        "ev_quantiles": np.quantile(ev, [0.05, 0.5, 0.95, 1]).tolist(),
        "share_ev_ge_1": float((ev >= 1).mean()),
        "max_c": float(c.max()),
        "median_lam": float(np.median(lam)),
        "buckets": buckets,
    }


def all_combinations() -> np.ndarray:
    """All C(25,15) = 3,268,760 tickets as an int8 0/1 matrix (rows = tickets)."""
    excl = np.fromiter((v for c in combinations(range(N_NUM), 10) for v in c), dtype=np.int8)
    excl = excl.reshape(-1, 10)
    m = np.ones((len(excl), N_NUM), dtype=np.int8)
    m[np.arange(len(excl))[:, None], excl] = 0
    return m


def rank_tickets(
    model: PopularityModel,
    hist: np.ndarray,
    top: int = 200,
    chunk: int = 400_000,
    support_q: float = 0.01,
) -> dict:
    """Score every possible ticket. A ticket is eligible only if it lies inside the region where
    the model was validated: structural features within the historical 0.5-99.5% range AND
    score >= the `support_q` quantile of historical draws (no linear extrapolation).
    Returns the `top` lowest-popularity eligible tickets plus baselines over eligible tickets."""
    fh = features(hist)
    lo, hi = np.quantile(fh[:, 25:], 0.005, axis=0), np.quantile(fh[:, 25:], 0.995, axis=0)
    hs = model.score(fh)
    floor = float(np.quantile(hs, support_q))
    comb = all_combinations()
    best_s, best_i, e14_all, n_ok = [], [], 0.0, 0
    for s in range(0, len(comb), chunk):
        f = features(comb[s : s + chunk])
        ok = ((f[:, 25:] >= lo) & (f[:, 25:] <= hi)).all(1)
        sc = model.score(f)
        ok &= sc >= floor
        e14_all += float(np.exp(-model.predict(f[ok], 14)).sum())
        n_ok += int(ok.sum())
        sc = np.where(ok, sc, np.inf)
        j = np.argsort(sc)[:top]
        best_s.append(sc[j])
        best_i.append(j + s)
    best_s, best_i = np.concatenate(best_s), np.concatenate(best_i)
    o = np.argsort(best_s)[:top]
    t = comb[best_i[o]]
    ft = features(t)
    return {
        "idx": best_i[o],
        "score": best_s[o],
        "tickets": t,
        "eligible": n_ok,
        "total": len(comb),
        "floor": floor,
        "hist_mean": float(hs.mean()),
        "hist_sd": float(hs.std()),
        "pred14": model.predict(ft, 14),
        "mean_exp_neg_pred14_all": e14_all / n_ok,
    }


def ev_uplift(pred14: float, sigma_scale: float, lam: float, beta: float) -> dict:
    """Relative EV change for a ticket whose predicted log-popularity is `pred14` (natural-log
    units of winners). 14-band: EV ∝ exp(-pred14). 15-band: Poisson-sharing with
    lam_eff = lam * exp(beta * pred14), beta in [0,1] = how much the 14-band popularity
    carries over to the exact 15-combination (unknown; bounded)."""
    f14 = float(np.exp(-pred14))
    le = lam * np.exp(beta * pred14)
    f15 = float(((1 - np.exp(-le)) / le) / ((1 - np.exp(-lam)) / lam))
    return {"f14": f14, "f15": f15}
