"""Turn real-valued features into small integers.

Tree learning only ever asks "is x below a threshold?", so each feature can be
replaced by the index of the interval it falls in. With at most 255 intervals
a feature fits in one byte, and finding the best split of a node means looking
at 255 candidates instead of every distinct value.
"""
import numpy as np

MISSING = 255   # the bin reserved for missing values, whatever max_bins is


class BinMapper:
    def __init__(self, max_bins: int = 255, subsample: int = 200_000, seed: int = 0):
        if not 2 <= max_bins <= 255:
            raise ValueError("max_bins must be between 2 and 255")
        self.max_bins, self.subsample, self.seed = max_bins, subsample, seed

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.seed)
        if len(X) > self.subsample:
            X = X[rng.choice(len(X), self.subsample, replace=False)]
        self.edges = [self._edges(col[~np.isnan(col)]) for col in X.T]
        self.n_bins = np.array([len(e) + 1 for e in self.edges])
        return self
