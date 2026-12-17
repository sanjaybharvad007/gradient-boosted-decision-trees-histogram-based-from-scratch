"""Histograms of gradients: for every feature and every bin, the sum of the
gradients, the sum of the hessians and the number of samples that fall there.
Everything a node needs to choose its split is in these three tables."""
import numpy as np

N_SLOTS = 256   # bins 0..254 plus the missing bin 255


class Histogram:
    __slots__ = ("grad", "hess", "count")

    def __init__(self, grad, hess, count):
        self.grad, self.hess, self.count = grad, hess, count
