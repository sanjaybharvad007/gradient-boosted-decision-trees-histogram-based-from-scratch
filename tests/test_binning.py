import numpy as np
import pytest

from gbdt.binning import MISSING, BinMapper

RNG = np.random.default_rng(0)


def test_few_distinct_values_get_one_bin_each():
    X = np.array([[3.0], [1.0], [2.0], [3.0], [1.0]])
    m = BinMapper().fit(X)
    assert m.transform(X)[:, 0].tolist() == [2, 0, 1, 2, 0]
    assert m.edges[0].tolist() == [1.5, 2.5] and m.n_bins[0] == 3
