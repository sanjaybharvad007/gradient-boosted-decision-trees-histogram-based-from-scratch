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
