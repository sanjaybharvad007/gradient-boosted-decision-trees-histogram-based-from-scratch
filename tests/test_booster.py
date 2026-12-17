import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_digits, make_friedman1
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

from gbdt import GBDTClassifier, GBDTRegressor, losses

X, Y = make_friedman1(3000, 8, noise=0.5, random_state=0)
XA, XB, YA, YB = train_test_split(X, Y, random_state=0)


@pytest.mark.parametrize("loss,y,shape", [(losses.SquaredError(), np.random.default_rng(0).normal(size=50), 1),
                                          (losses.Logistic(), np.random.default_rng(0).integers(0, 2, 50).astype(float), 1),
                                          (losses.Softmax(4), np.random.default_rng(0).integers(0, 4, 50), 4)])
def test_gradients_and_hessians_match_finite_differences(loss, y, shape):
    raw = np.random.default_rng(1).normal(size=(50, shape))
    grad, hess = loss.gradients(y, raw)
    n = len(y)
    for i in (0, 7, 31):
        for c in range(shape):
            step = np.zeros_like(raw)
            step[i, c] = 1e-4
            up, mid, down = loss.loss(y, raw + step), loss.loss(y, raw), loss.loss(y, raw - step)
            assert grad[i, c] == pytest.approx(n * (up - down) / 2e-4, abs=1e-5)
            assert hess[i, c] == pytest.approx(n * (up - 2 * mid + down) / 1e-8, abs=2e-3)


def test_initial_score_minimises_the_loss_among_constants():
    y = np.array([0, 0, 0, 1.0])
    for loss in (losses.SquaredError(), losses.Logistic()):
        best = loss.init(y)[0]
        base = loss.loss(y, np.full((4, 1), best))
        assert base <= loss.loss(y, np.full((4, 1), best + 0.05)) and base <= loss.loss(y, np.full((4, 1), best - 0.05))
    cls = np.array([0, 1, 1, 2, 2, 2])
    np.testing.assert_allclose(losses.softmax(losses.Softmax(3).init(cls)[None])[0], [1 / 6, 2 / 6, 3 / 6])


def test_training_loss_never_goes_up():
    m = GBDTRegressor(n_estimators=40).fit(XA, YA)
    assert (np.diff(m.train_loss_) < 0).all() and len(m.trees_) == 40


def test_regression_is_close_to_scikit_learn():
    ours = GBDTRegressor(n_estimators=100, min_samples_leaf=20).fit(XA, YA)
    ref = HistGradientBoostingRegressor(max_iter=100, early_stopping=False).fit(XA, YA)
    rmse = lambda p: np.sqrt(np.mean((p - YB) ** 2))
    assert rmse(ours.predict(XB)) < 1.05 * rmse(ref.predict(XB))
    assert rmse(ours.predict(XB)) < 0.35 * YB.std()


def test_binary_classification():
    Xc, yc = load_breast_cancer(return_X_y=True)
    xa, xb, ya, yb = train_test_split(Xc, yc, random_state=0)
    m = GBDTClassifier(n_estimators=60).fit(xa, ya)
    proba = m.predict_proba(xb)
    assert (m.predict(xb) == yb).mean() > 0.94
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert ((proba[:, 1] > 0.5) == (m.predict(xb) == 1)).all()


def test_multiclass_classification_with_arbitrary_labels():
    Xd, yd = load_digits(return_X_y=True)
    labels = np.array(list("abcdefghij"))[yd]
    xa, xb, ya, yb = train_test_split(Xd, labels, random_state=0)
    m = GBDTClassifier(n_estimators=40, min_samples_leaf=5).fit(xa, ya)
    assert (m.predict(xb) == yb).mean() > 0.94
    assert m.predict_proba(xb).shape == (len(xb), 10) and m.n_trees == 400
    assert set(m.predict(xb)) <= set("abcdefghij")


def test_early_stopping_keeps_the_best_round():
    m = GBDTRegressor(n_estimators=2000, learning_rate=0.5, early_stopping_rounds=10).fit(XA, YA, eval_set=(XB, YB))
    assert len(m.trees_) < 2000
    assert m.best_iteration_ == int(np.argmin(m.val_loss_)) + 1 == len(m.trees_) - 10
    np.testing.assert_allclose(m.predict(XB), m.predict(XB, n_rounds=m.best_iteration_))
    assert 0.5 * np.mean((m.predict(XB) - YB) ** 2) == pytest.approx(min(m.val_loss_))


def test_staged_predictions_end_at_the_final_prediction():
    m = GBDTRegressor(n_estimators=15).fit(XA, YA)
    stages = list(m.staged_raw(XB))
    assert len(stages) == 15
    np.testing.assert_allclose(stages[-1][:, 0], m.predict(XB))
    np.testing.assert_allclose(stages[4][:, 0], m.predict(XB, n_rounds=5))


def test_same_seed_same_model_and_subsampling_changes_it():
    a = GBDTRegressor(n_estimators=10, subsample=0.5, colsample=0.5, seed=3).fit(XA, YA).predict(XB)
    b = GBDTRegressor(n_estimators=10, subsample=0.5, colsample=0.5, seed=3).fit(XA, YA).predict(XB)
    c = GBDTRegressor(n_estimators=10, subsample=0.5, colsample=0.5, seed=4).fit(XA, YA).predict(XB)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_feature_importance_finds_the_informative_features():
    m = GBDTRegressor(n_estimators=50).fit(XA, YA)        # Friedman 1 uses features 0-4 only
    imp = m.feature_importances()
    assert imp.sum() == pytest.approx(1.0) and imp[:5].sum() > 0.97
    assert m.feature_importances("split").sum() == pytest.approx(1.0)


def test_missing_values_at_prediction_time_and_in_training():
    Xm = XA.copy()
    Xm[np.random.default_rng(0).random(Xm.shape) < 0.2] = np.nan
    m = GBDTRegressor(n_estimators=50).fit(Xm, YA)
    Xt = XB.copy()
    Xt[::3, 0] = np.nan
    pred = m.predict(Xt)
    assert np.isfinite(pred).all() and np.sqrt(np.mean((pred - YB) ** 2)) < 0.8 * YB.std()


def test_stronger_regularisation_gives_smaller_leaf_values():
    small = GBDTRegressor(n_estimators=1, reg_lambda=0.0).fit(XA, YA).trees_[0][0]
    big = GBDTRegressor(n_estimators=1, reg_lambda=1000.0).fit(XA, YA).trees_[0][0]
    assert np.abs(big.value).max() < np.abs(small.value).max()


def test_bad_arguments():
    for kw in ({"growth": "sideways"}, {"subsample": 0.0}, {"colsample": 1.5}):
        with pytest.raises(ValueError):
            GBDTRegressor(**kw)
    with pytest.raises(ValueError):
        GBDTClassifier().fit(XA, np.zeros(len(XA)))
