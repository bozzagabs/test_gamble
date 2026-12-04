import numpy as np

from lf.filters.catalog import CATALOG, anchor_mask, central_range, passes, universe_values, values


def test_pure_filter_matches_vectorised():
    rng = np.random.default_rng(0)
    prev = frozenset(range(1, 16))
    for _ in range(50):
        s = frozenset(int(x) for x in rng.choice(np.arange(1, 26), 15, replace=False))
        ind = np.zeros((1, 25), dtype=np.int8)
        ind[0, [d - 1 for d in s]] = 1
        v = values(ind, prev)
        expect = all(
            CATALOG[n].lo <= int(v[n][0]) <= CATALOG[n].hi
            for n in ("soma", "impares", "primos", "repeticao", "moldura", "consecutivos")
        )
        names = ["soma", "impares", "primos", "repeticao", "moldura", "consecutivos"]
        assert passes(s, {"prev": prev}, names) == expect
        assert int(v["repeticao"][0]) == len(s & prev)


def test_universe_exact_facts():
    uv = universe_values(frozenset(range(1, 16)))
    assert len(uv["soma"]) == 3_268_760
    assert uv["consecutivos"].min() == 4  # 'minimo 3' is vacuous
    assert anchor_mask(uv, ["consecutivos"]).all()
    assert uv["soma"].min() == 120 and uv["soma"].max() == 270
    lo, hi, r = central_range(uv["soma"])
    assert r >= 0.90 and lo < 195 < hi
