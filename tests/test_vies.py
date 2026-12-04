import numpy as np
import polars as pl

from lf.stats.rateio import all_combinations
from lf.stats.vies import ViesModel, _marginals, esym, fit, forward_test


def test_esym_matches_bruteforce():
    from itertools import combinations

    w = np.array([0.5, 1.0, 2.0, 3.0, 0.7])
    assert abs(esym(w, 3) - sum(np.prod(c) for c in combinations(w, 3))) < 1e-12


def _df():
    return pl.read_parquet("data/curated/lotofacil.parquet").sort("concurso")


def test_model_is_a_proper_distribution_and_frozen_semantics():
    m = fit(_df())
    comb = all_combinations()
    lr = np.concatenate([m.log_ratio(comb[s : s + 500_000]) for s in range(0, len(comb), 500_000)])
    assert abs(np.exp(lr).mean() - 1) < 1e-6  # E_uniform[P_model/P_uniform] = 1
    assert abs(_marginals(m.w).sum() - 15) < 1e-6
    assert ViesModel.from_json(m.to_json()).through == m.through


def test_forward_test_uses_only_new_contests():
    df = _df()
    m = fit(df.filter(pl.col("concurso") <= 3000))
    r = forward_test(df, m, n_null=20_000)
    assert r["n_new"] == df.filter(pl.col("concurso") > 3000).height
    assert r["through"] == 3000
