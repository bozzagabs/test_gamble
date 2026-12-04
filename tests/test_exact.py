from math import comb

import numpy as np

from lf.stats.exact import TOTAL, bh_adjust, hypergeom_pmf, sum_pmf


def test_total():
    assert TOTAL == 3_268_760


def test_hypergeom_sums_to_one_and_cover():
    assert abs(sum(hypergeom_pmf(k) for k in range(16)) - 1) < 1e-12
    assert sum(comb(15, k) * comb(10, 15 - k) for k in range(11, 16)) == 346_126


def test_sum_pmf_exact():
    p = sum_pmf()
    assert abs(p.sum() - 1) < 1e-12
    assert abs((np.arange(len(p)) * p).sum() - 195.0) < 1e-9
    assert p[120] > 0 and p[119] == 0  # min sum = 1+..+15 = 120


def test_bh_monotone_and_bounds():
    q = bh_adjust(np.array([0.001, 0.04, 0.03, 0.5]))
    assert q.max() <= 1 and q[0] <= q[2] <= q[1] + 1e-12
