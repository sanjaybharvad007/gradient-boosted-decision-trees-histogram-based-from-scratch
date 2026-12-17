"""Boosting: add trees one at a time, each fitted to the gradient of the loss
at the current predictions."""
import time

import numpy as np

from . import losses, tree as tree_module
from .binning import BinMapper


class _Booster:
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1, max_leaves: int = 31, max_depth: int = 0, min_samples_leaf: int = 20,
                 min_child_weight: float = 1e-3, reg_lambda: float = 1.0, min_gain: float = 0.0, max_bins: int = 255, subsample: float = 1.0,
                 colsample: float = 1.0, growth: str = "leaf", early_stopping_rounds: int = 0, subtract: bool = True, seed: int = 0):
        if growth not in ("leaf", "depth"):
            raise ValueError("growth must be 'leaf' or 'depth'")
        if not 0 < subsample <= 1 or not 0 < colsample <= 1:
            raise ValueError("subsample and colsample must be in (0, 1]")
        self.n_estimators, self.learning_rate, self.max_bins = n_estimators, learning_rate, max_bins
        self.subsample, self.colsample, self.early_stopping_rounds, self.seed = subsample, colsample, early_stopping_rounds, seed
        self.params = tree_module.TreeParams(max_leaves, max_depth, min_samples_leaf, min_child_weight, reg_lambda, min_gain, growth, subtract)

    # subclasses provide _make_loss(y) and _encode(y)

    def fit(self, X, y, eval_set=None):
        """Fit. With eval_set=(X_val, y_val) the validation loss is recorded after
        every round, and training stops early if early_stopping_rounds is set."""
        rng = np.random.default_rng(self.seed)
        y = self._encode(np.asarray(y), fit=True)
        self.loss_ = self._make_loss(y)
        self.mapper_ = BinMapper(self.max_bins, seed=self.seed).fit(X)
        binned = self.mapper_.transform(X)
        n, n_features = binned.shape
        k = self.loss_.n_outputs
        self.init_ = self.loss_.init(y)
        raw = np.tile(self.init_, (n, 1))
        if eval_set is not None:
            val_binned, val_y = self.mapper_.transform(eval_set[0]), self._encode(np.asarray(eval_set[1]))
            val_raw = np.tile(self.init_, (len(val_y), 1))
        self.trees_, self.train_loss_, self.val_loss_, self.seconds_ = [], [], [], []
        best, best_round, t0 = np.inf, 0, time.perf_counter()
        for _ in range(self.n_estimators):
            grad, hess = self.loss_.gradients(y, raw)
            rows = np.sort(rng.choice(n, max(1, int(self.subsample * n)), replace=False)) if self.subsample < 1 else None
            allowed = None
            if self.colsample < 1:
                allowed = np.zeros(n_features, dtype=bool)
                allowed[rng.choice(n_features, max(1, int(round(self.colsample * n_features))), replace=False)] = True
            round_trees = []
            for c in range(k):
                t = tree_module.grow(binned, grad[:, c], hess[:, c], self.params, rows, allowed, self.loss_.constant_hessian)
                t.value = t.value * self.learning_rate
                raw[:, c] += t.predict(binned)
                if eval_set is not None:
                    val_raw[:, c] += t.predict(val_binned)
                round_trees.append(t)
            self.trees_.append(round_trees)
            self.train_loss_.append(self.loss_.loss(y, raw))
            self.seconds_.append(time.perf_counter() - t0)
            if eval_set is not None:
                self.val_loss_.append(self.loss_.loss(val_y, val_raw))
                if self.val_loss_[-1] < best - 1e-12:
                    best, best_round = self.val_loss_[-1], len(self.trees_)
                elif self.early_stopping_rounds and len(self.trees_) - best_round >= self.early_stopping_rounds:
                    break
        self.best_iteration_ = best_round if (eval_set is not None and self.early_stopping_rounds) else len(self.trees_)
        self.n_features_ = n_features
        return self

    def _raw(self, X, n_rounds=None):
        binned = self.mapper_.transform(X)
        raw = np.tile(self.init_, (len(binned), 1))
        for round_trees in self.trees_[: n_rounds if n_rounds is not None else self.best_iteration_]:
            for c, t in enumerate(round_trees):
                raw[:, c] += t.predict(binned)
        return raw

    def staged_raw(self, X):
        """Raw scores after 1, 2, ... rounds (a generator)."""
        binned = self.mapper_.transform(X)
        raw = np.tile(self.init_, (len(binned), 1))
        for round_trees in self.trees_:
            for c, t in enumerate(round_trees):
                raw[:, c] += t.predict(binned)
            yield raw.copy()

    def feature_importances(self, kind: str = "gain") -> np.ndarray:
        """Share of the total split gain (or of the number of splits) due to each feature."""
        out = np.zeros(self.n_features_)
        for round_trees in self.trees_[: self.best_iteration_]:
            for t in round_trees:
                internal = t.feature >= 0
                np.add.at(out, t.feature[internal], t.gain[internal] if kind == "gain" else 1.0)
        return out / out.sum() if out.sum() > 0 else out

    @property
    def n_trees(self):
        return self.best_iteration_ * self.loss_.n_outputs


class GBDTRegressor(_Booster):
    def _make_loss(self, y):
        return losses.SquaredError()

    def _encode(self, y, fit=False):
        return y.astype(np.float64)

    def predict(self, X, n_rounds=None):
        return self._raw(X, n_rounds)[:, 0]


class GBDTClassifier(_Booster):
    def _make_loss(self, y):
        return losses.Logistic() if len(self.classes_) == 2 else losses.Softmax(len(self.classes_))

    def _encode(self, y, fit=False):
        if fit:
            self.classes_ = np.unique(y)
            if len(self.classes_) < 2:
                raise ValueError("need at least two classes")
        codes = np.searchsorted(self.classes_, y)
        return codes.astype(np.float64) if len(self.classes_) == 2 else codes

    def predict_proba(self, X, n_rounds=None):
        raw = self._raw(X, n_rounds)
        if len(self.classes_) == 2:
            p = losses.sigmoid(raw[:, 0])
            return np.column_stack([1 - p, p])
        return losses.softmax(raw)

    def predict(self, X, n_rounds=None):
        return self.classes_[np.argmax(self.predict_proba(X, n_rounds), axis=1)]
