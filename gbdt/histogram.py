"""Histograms of gradients: for every feature and every bin, the sum of the
gradients, the sum of the hessians and the number of samples that fall there.
Everything a node needs to choose its split is in these three tables."""
import numpy as np

N_SLOTS = 256   # bins 0..254 plus the missing bin 255


class Histogram:
    __slots__ = ("grad", "hess", "count")

    def __init__(self, grad, hess, count):
        self.grad, self.hess, self.count = grad, hess, count

    def __sub__(self, other):
        return Histogram(self.grad - other.grad, self.hess - other.hess, self.count - other.count)


def build(binned, rows, grad, hess, constant_hessian: bool = False) -> Histogram:
    """Histogram of the samples in `rows`. One pass: every (sample, feature)
    pair is turned into a slot number and np.bincount does the summing."""
    n_features = binned.shape[1]
    sub = binned if rows is None else binned[rows]
    g = grad if rows is None else grad[rows]
    slots = (sub.astype(np.int64) + np.arange(n_features) * N_SLOTS).ravel()
    size = n_features * N_SLOTS
    count = np.bincount(slots, minlength=size).reshape(n_features, N_SLOTS).astype(np.float64)
    grad_hist = np.bincount(slots, weights=np.repeat(g, n_features), minlength=size).reshape(n_features, N_SLOTS)
    if constant_hessian:
        hess_hist = count.copy()
    else:
        h = hess if rows is None else hess[rows]
        hess_hist = np.bincount(slots, weights=np.repeat(h, n_features), minlength=size).reshape(n_features, N_SLOTS)
    return Histogram(grad_hist, hess_hist, count)


def build_slow(binned, rows, grad, hess) -> Histogram:
    """The same thing with plain loops, for tests."""
    n_features = binned.shape[1]
    out = Histogram(*(np.zeros((n_features, N_SLOTS)) for _ in range(3)))
    for i in (range(len(binned)) if rows is None else rows):
        for j in range(n_features):
            b = binned[i, j]
            out.grad[j, b] += grad[i]
            out.hess[j, b] += hess[i]
            out.count[j, b] += 1
    return out
