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

    def _edges(self, values):
        """Upper boundaries of all bins but the last: bin b holds edges[b-1] < x <= edges[b]."""
        distinct = np.unique(values)
        if len(distinct) <= 1:
            return np.empty(0)
        if len(distinct) <= self.max_bins:
            return (distinct[:-1] + distinct[1:]) / 2.0            # one bin per value, cut halfway between
        cuts = np.quantile(values, np.linspace(0, 1, self.max_bins + 1)[1:-1], method="midpoint")
        return np.unique(cuts)

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != len(self.edges):
            raise ValueError("wrong number of features")
        out = np.empty(X.shape, dtype=np.uint8)
        for j, edges in enumerate(self.edges):
            col = X[:, j]
            out[:, j] = np.searchsorted(edges, col, side="left")
            out[np.isnan(col), j] = MISSING
        return out

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def threshold(self, feature: int, bin_index: int) -> float:
        """The real-valued threshold of the split "bin <= bin_index"."""
        edges = self.edges[feature]
        return float(edges[bin_index]) if bin_index < len(edges) else float("inf")
