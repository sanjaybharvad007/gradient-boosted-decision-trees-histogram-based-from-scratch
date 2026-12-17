import numpy as np
import pytest

from gbdt.binning import MISSING, BinMapper

RNG = np.random.default_rng(0)


def test_few_distinct_values_get_one_bin_each():
    X = np.array([[3.0], [1.0], [2.0], [3.0], [1.0]])
    m = BinMapper().fit(X)
    assert m.transform(X)[:, 0].tolist() == [2, 0, 1, 2, 0]
    assert m.edges[0].tolist() == [1.5, 2.5] and m.n_bins[0] == 3


def test_binning_preserves_order():
    X = RNG.normal(size=(5000, 3))
    b = BinMapper(64).fit_transform(X)
    for j in range(3):
        order = np.argsort(X[:, j])
        assert (np.diff(b[order, j].astype(int)) >= 0).all()
        assert b[:, j].max() <= 63


def test_quantile_bins_are_roughly_equally_full():
    X = RNG.exponential(size=(20000, 1))
    counts = np.bincount(BinMapper(50).fit_transform(X)[:, 0])
    assert len(counts) == 50 and counts.min() > 300 and counts.max() < 500


def test_missing_values_get_their_own_bin():
    X = np.array([[1.0, np.nan], [np.nan, 2.0], [3.0, 4.0]])
    b = BinMapper().fit_transform(X)
    assert b[1, 0] == MISSING and b[0, 1] == MISSING and b[0, 0] == 0 and b[2, 0] == 1


def test_threshold_matches_the_split_rule():
    X = RNG.normal(size=(3000, 1))
    m = BinMapper(32).fit(X)
    b = m.transform(X)[:, 0]
    for k in (0, 7, 20, 30):
        assert ((b <= k) == (X[:, 0] <= m.threshold(0, k))).all()
    assert m.threshold(0, 31) == float("inf")


def test_unseen_values_fall_in_the_end_bins():
    m = BinMapper(16).fit(RNG.uniform(0, 1, size=(1000, 1)))
    assert m.transform(np.array([[-5.0], [5.0]]))[:, 0].tolist() == [0, 15]


def test_constant_feature_and_bad_arguments():
    assert BinMapper().fit(np.ones((10, 1))).n_bins[0] == 1
    with pytest.raises(ValueError):
        BinMapper(300)
    with pytest.raises(ValueError):
        BinMapper().fit(np.ones((5, 2))).transform(np.ones((5, 3)))
