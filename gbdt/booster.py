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
