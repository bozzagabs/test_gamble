import numpy as np

from lf.stats.rateio import all_combinations, ev_uplift, features


def test_all_combinations_complete_and_unique():
    c = all_combinations()
    assert c.shape == (3_268_760, 25)
    assert (c.sum(1) == 15).all()
    keys = c.astype(np.int64) @ (1 << np.arange(25, dtype=np.int64))
    assert len(np.unique(keys)) == len(keys)


def test_features_shape_and_center():
    c = all_combinations()[:1000]
    f = features(c)
    assert f.shape == (1000, 35)
    assert np.allclose(f[:, :25].sum(1), 15 - 25 * 0.6, atol=1e-4)


def test_uplift_identity_and_monotone():
    u0 = ev_uplift(0.0, 1.0, 2.0, 1.0)
    assert abs(u0["f14"] - 1) < 1e-12 and abs(u0["f15"] - 1) < 1e-12
    lo, hi = ev_uplift(-0.3, 1.0, 2.0, 1.0), ev_uplift(-0.3, 1.0, 2.0, 0.0)
    assert lo["f15"] > hi["f15"] == 1.0
