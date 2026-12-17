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


@pytest.mark.parametrize("missing", [0.0, 0.15])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_split_search_equals_brute_force(missing, seed):
    global RNG
    RNG = np.random.default_rng(seed)
    b, g, h = data(n=200, f=3, bins=12, missing=missing)
    params = TreeParams(min_samples_leaf=5, reg_lambda=0.7)
    split = find_split(histogram.build(b, None, g, h), params)
    gain, _ = brute_force(b, g, h, params)
    assert split.gain == pytest.approx(gain, rel=1e-9)


def test_no_split_when_nothing_is_allowed():
    b, g, h = data(n=30)
    assert find_split(histogram.build(b, None, g, h), TreeParams(min_samples_leaf=20)) is None
    assert find_split(histogram.build(b, None, g * 0, h), TreeParams(min_samples_leaf=1)) is None
    allowed = np.array([False, True, False, False])
    assert find_split(histogram.build(b, None, g, h), TreeParams(min_samples_leaf=1), allowed).feature == 1


def test_leaf_values_are_the_newton_step():
    b, g, h = data()
    params = TreeParams(max_leaves=6, min_samples_leaf=10, reg_lambda=2.0)
    tree = grow(b, g, h, params)
    leaf = tree.apply(b)
    for node in np.unique(leaf):
        rows = leaf == node
        assert tree.value[node] == pytest.approx(-g[rows].sum() / (h[rows].sum() + 2.0))
        assert tree.count[node] == rows.sum() >= 10
    assert tree.n_leaves == 6


def test_a_deep_tree_fits_a_step_function_exactly():
    X = RNG.integers(0, 50, size=(1000, 2)) / 50.0        # 50 distinct values: every one gets its own bin
    y = np.where(X[:, 0] > 0.5, 3.0, -1.0) + np.where(X[:, 1] > 0.3, 0.5, 0.0)
    b = BinMapper().fit_transform(X)
    tree = grow(b, -y, np.ones(1000), TreeParams(max_leaves=8, min_samples_leaf=1, reg_lambda=0.0, min_gain=1e-9))      # gradient of squared error at 0
    np.testing.assert_allclose(tree.predict(b), y, atol=1e-9)
    assert tree.n_leaves == 4


def test_missing_values_are_sent_to_the_side_that_helps():
    x = RNG.uniform(size=2000)
    y = (x > 0.5).astype(float)
    gone = RNG.random(2000) < 0.3
    y[gone] = 1.0                       # missing rows behave like large x
    X = np.where(gone, np.nan, x)[:, None]
    b = BinMapper().fit_transform(X)
    tree = grow(b, -(y - y.mean()), np.ones(2000), TreeParams(max_leaves=2, min_samples_leaf=1, reg_lambda=0.0))
    assert not tree.missing_left[0]
    assert np.abs(tree.predict(b) + y.mean() - y).mean() < 0.02          # the threshold is a bin edge near 0.5, not 0.5 itself


def test_growth_limits_are_respected():
    b, g, h = data(n=2000)
    assert grow(b, g, h, TreeParams(max_leaves=64, max_depth=3, min_samples_leaf=1)).max_depth == 3
    assert grow(b, g, h, TreeParams(max_leaves=5, min_samples_leaf=1)).n_leaves == 5
    assert grow(b, g, h, TreeParams(min_gain=1e9)).n_leaves == 1
    t = grow(b, g, h, TreeParams(max_leaves=200, min_samples_leaf=100))
    assert t.count[t.feature < 0].min() >= 100


def test_leaf_wise_growth_reaches_a_lower_loss_than_depth_wise_with_the_same_leaves():
    X = RNG.normal(size=(4000, 5))
    y = np.sin(3 * X[:, 0]) * (X[:, 0] > 0) + 0.1 * X[:, 1]
    b = BinMapper().fit_transform(X)
    loss = {}
    for growth in ("leaf", "depth"):
        t = grow(b, -y, np.ones(4000), TreeParams(max_leaves=12, min_samples_leaf=5, growth=growth, reg_lambda=0.0))
        loss[growth] = np.mean((t.predict(b) - y) ** 2)
        assert t.n_leaves == 12
    assert loss["leaf"] <= loss["depth"] + 1e-12


def test_subtraction_gives_the_same_tree():
    b, g, h = data(n=3000, missing=0.05)
    a = grow(b, g, h, TreeParams(max_leaves=20, subtract=True))
    c = grow(b, g, h, TreeParams(max_leaves=20, subtract=False))
    # equal-gain splits (thresholds separated only by empty bins) may be chosen differently; the partition is the same
    np.testing.assert_allclose(a.predict(b), c.predict(b), atol=1e-9)
    assert a.n_leaves == c.n_leaves == 20


def test_rows_restrict_the_fit_but_not_prediction():
    b, g, h = data(n=1000)
    rows = np.arange(0, 1000, 2)
    t = grow(b, g, h, TreeParams(max_leaves=4), rows)
    assert t.count[0] == 500 and t.predict(b).shape == (1000,)
