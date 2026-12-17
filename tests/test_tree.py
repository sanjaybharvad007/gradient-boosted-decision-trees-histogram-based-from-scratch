import numpy as np
import pytest

from gbdt import histogram
from gbdt.binning import MISSING, BinMapper
from gbdt.tree import TreeParams, find_split, grow

RNG = np.random.default_rng(1)


def data(n=400, f=4, bins=16, missing=0.0):
    X = RNG.normal(size=(n, f))
    if missing:
        X[RNG.random(X.shape) < missing] = np.nan
    return BinMapper(bins).fit_transform(X), RNG.normal(size=n), RNG.uniform(0.5, 2.0, size=n)


def test_histogram_equals_plain_loops():
    b, g, h = data(missing=0.1)
    rows = RNG.choice(400, 150, replace=False)
    for r in (None, rows):
        fast, slow = histogram.build(b, r, g, h), histogram.build_slow(b, r, g, h)
        for name in ("grad", "hess", "count"):
            np.testing.assert_allclose(getattr(fast, name), getattr(slow, name), atol=1e-10)


def test_every_feature_histogram_sums_to_the_node_totals():
    b, g, h = data()
    hist = histogram.build(b, None, g, h)
    np.testing.assert_allclose(hist.grad.sum(axis=1), g.sum())
    np.testing.assert_allclose(hist.count.sum(axis=1), 400)
