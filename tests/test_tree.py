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


def test_constant_hessian_shortcut_and_subtraction():
    b, g, _ = data()
    ones = np.ones(400)
    np.testing.assert_allclose(histogram.build(b, None, g, ones, constant_hessian=True).hess, histogram.build(b, None, g, ones).hess)
    left = np.arange(150)
    diff = histogram.build(b, None, g, ones) - histogram.build(b, left, g, ones)
    np.testing.assert_allclose(diff.grad, histogram.build(b, np.arange(150, 400), g, ones).grad, atol=1e-10)


def brute_force(b, g, h, params):
    """Try every feature, threshold and missing direction by direct summation."""
    best, lam = (-np.inf, None), params.reg_lambda
    parent = g.sum() ** 2 / (h.sum() + lam)
    for f in range(b.shape[1]):
        for t in range(MISSING):
            for missing_left in (False, True):
                left = (b[:, f] <= t) | ((b[:, f] == MISSING) & missing_left)
                left &= ~((b[:, f] == MISSING) & (not missing_left))
                right = ~left
                if left.sum() < params.min_samples_leaf or right.sum() < params.min_samples_leaf:
                    continue
                gain = 0.5 * (g[left].sum() ** 2 / (h[left].sum() + lam) + g[right].sum() ** 2 / (h[right].sum() + lam) - parent)
                if gain > best[0] + 1e-12:
                    best = (gain, (f, t, missing_left))
    return best
