import numpy as np
import polars as pl

from lf.filters.catalog import default_names, passes
from lf.tickets.generate import generate


def _df():
    return pl.read_parquet("data/curated/lotofacil.parquet").sort("concurso")


def test_generate_properties_and_reproducibility():
    df = _df()
    prev = frozenset(df["dezenas"][-1].to_list())
    a = generate(df, 6, default_names(), False, seed=7, dmin=4)
    b = generate(df, 6, default_names(), False, seed=7, dmin=4)
    c = generate(df, 6, default_names(), False, seed=8, dmin=4)
    assert (a.tickets == b.tickets).all()
    assert not (a.tickets == c.tickets).all()
    assert (a.tickets.sum(1) == 15).all()
    sets = [frozenset(int(j) + 1 for j in np.where(t == 1)[0]) for t in a.tickets]
    assert len(set(sets)) == 6
    assert all(passes(s, {"prev": prev}, default_names()) for s in sets)
    for i in range(6):
        for j in range(i + 1, 6):
            assert len(sets[i] ^ sets[j]) // 2 >= 4


def test_played_are_excluded():
    df = _df()
    a = generate(df, 3, default_names(), False, seed=1)
    keys = a.tickets.astype(np.int64) @ (1 << np.arange(25, dtype=np.int64))
    b = generate(df, 3, default_names(), False, seed=1, played=keys)
    bk = b.tickets.astype(np.int64) @ (1 << np.arange(25, dtype=np.int64))
    assert not set(keys.tolist()) & set(bk.tolist())
