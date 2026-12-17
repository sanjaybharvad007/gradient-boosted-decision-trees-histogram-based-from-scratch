"""One regression tree fitted to gradients and hessians (Newton boosting).

A leaf with gradient sum G and hessian sum H gets the value -G / (H + lambda),
which lowers the loss by G^2 / (2 (H + lambda)). A split is worth the gain of
its two children minus the gain of the parent.
"""
import heapq
from dataclasses import dataclass

import numpy as np

from . import histogram
from .binning import MISSING


@dataclass
class TreeParams:
    max_leaves: int = 31
    max_depth: int = 0              # 0 = no limit
    min_samples_leaf: int = 20
    min_child_weight: float = 1e-3
    reg_lambda: float = 1.0
    min_gain: float = 0.0
    growth: str = "leaf"            # "leaf": always split the leaf with the largest gain; "depth": level by level
    subtract: bool = True           # get the larger child's histogram by subtraction


@dataclass
class Split:
    gain: float
    feature: int
    bin: int
    missing_left: bool


def find_split(hist, params: TreeParams, allowed=None):
    """Best split of a node from its histogram, or None. Tries every feature,
    every threshold, and both sides for the missing values."""
    lam = params.reg_lambda
    g_missing, h_missing, c_missing = hist.grad[:, MISSING], hist.hess[:, MISSING], hist.count[:, MISSING]
    gl = np.cumsum(hist.grad[:, :MISSING], axis=1)
    hl = np.cumsum(hist.hess[:, :MISSING], axis=1)
    cl = np.cumsum(hist.count[:, :MISSING], axis=1)
    g_total, h_total, c_total = gl[0, -1] + g_missing[0], hl[0, -1] + h_missing[0], cl[0, -1] + c_missing[0]
    parent = g_total ** 2 / (h_total + lam)
    best = None
    for missing_left in (False, True):
        if missing_left:
            if not c_missing.any():
                continue
            g_left, h_left, c_left = gl + g_missing[:, None], hl + h_missing[:, None], cl + c_missing[:, None]
        else:
            g_left, h_left, c_left = gl, hl, cl
        g_right, h_right, c_right = g_total - g_left, h_total - h_left, c_total - c_left
        with np.errstate(divide="ignore", invalid="ignore"):        # empty sides with lambda = 0; masked out just below
            gain = 0.5 * (g_left ** 2 / (h_left + lam) + g_right ** 2 / (h_right + lam) - parent)
        ok = ((c_left >= params.min_samples_leaf) & (c_right >= params.min_samples_leaf)
              & (h_left >= params.min_child_weight) & (h_right >= params.min_child_weight))
        if allowed is not None:
            ok &= allowed[:, None]
        gain = np.where(ok, gain, -np.inf)
        flat = int(np.argmax(gain))
        f, b = divmod(flat, gain.shape[1])
        if gain[f, b] > params.min_gain and (best is None or gain[f, b] > best.gain):
            best = Split(float(gain[f, b]), f, b, missing_left)
    return best


class Tree:
    """Stored as parallel arrays; node 0 is the root."""

    def __init__(self):
        self.feature, self.bin, self.missing_left, self.left, self.right = [], [], [], [], []
        self.value, self.gain, self.count, self.depth = [], [], [], []

    def _add(self, value, count, depth):
        for arr, v in ((self.feature, -1), (self.bin, 0), (self.missing_left, False), (self.left, -1), (self.right, -1),
                       (self.value, value), (self.gain, 0.0), (self.count, count), (self.depth, depth)):
            arr.append(v)
        return len(self.value) - 1

    def freeze(self):
        for name in ("feature", "bin", "left", "right", "count", "depth"):
            setattr(self, name, np.array(getattr(self, name), dtype=np.int64))
        self.missing_left = np.array(self.missing_left, dtype=bool)
        self.value, self.gain = np.array(self.value), np.array(self.gain)
        return self

    @property
    def n_leaves(self):
        return int((self.feature < 0).sum())

    @property
    def max_depth(self):
        return int(self.depth.max())

    def apply(self, binned) -> np.ndarray:
        """Index of the leaf each row ends in."""
        node = np.zeros(len(binned), dtype=np.int64)
        active = np.nonzero(self.feature[node] >= 0)[0]
        while len(active):
            cur = node[active]
            b = binned[active, self.feature[cur]]
            go_left = np.where(b == MISSING, self.missing_left[cur], b <= self.bin[cur])
            node[active] = np.where(go_left, self.left[cur], self.right[cur])
            active = active[self.feature[node[active]] >= 0]
        return node

    def predict(self, binned) -> np.ndarray:
        return self.value[self.apply(binned)]


def grow(binned, grad, hess, params: TreeParams, rows=None, allowed=None, constant_hessian=False) -> Tree:
    """Fit one tree. `rows` restricts it to a subsample; `allowed` to a subset of features."""
    tree = Tree()
    lam = params.reg_lambda
    rows = np.arange(len(binned)) if rows is None else rows
    hist = histogram.build(binned, rows, grad, hess, constant_hessian)

    def leaf_value(h):
        g_sum = h.grad[0].sum()
        return -g_sum / (h.hess[0].sum() + lam)

    root = tree._add(leaf_value(hist), len(rows), 0)
    queue, order = [], 0            # entries: (priority, tie-break, node, rows, histogram, split)

    def consider(node, node_rows, node_hist):
        nonlocal order
        if params.max_depth and tree.depth[node] >= params.max_depth:
            return
        if len(node_rows) < 2 * params.min_samples_leaf:
            return
        split = find_split(node_hist, params, allowed)
        if split is not None:
            priority = -split.gain if params.growth == "leaf" else float(tree.depth[node])
            heapq.heappush(queue, (priority, order, node, node_rows, node_hist, split))
            order += 1

    consider(root, rows, hist)
    leaves = 1
    while queue and leaves < params.max_leaves:
        _, _, node, node_rows, node_hist, split = heapq.heappop(queue)
        b = binned[node_rows, split.feature]
        go_left = (b <= split.bin) if not split.missing_left else ((b <= split.bin) | (b == MISSING))
        if not split.missing_left:
            go_left &= b != MISSING
        left_rows, right_rows = node_rows[go_left], node_rows[~go_left]
        if params.subtract:
            small, large = (left_rows, right_rows) if len(left_rows) <= len(right_rows) else (right_rows, left_rows)
            small_hist = histogram.build(binned, small, grad, hess, constant_hessian)
            large_hist = node_hist - small_hist
            left_hist, right_hist = (small_hist, large_hist) if small is left_rows else (large_hist, small_hist)
        else:
            left_hist = histogram.build(binned, left_rows, grad, hess, constant_hessian)
            right_hist = histogram.build(binned, right_rows, grad, hess, constant_hessian)
        depth = tree.depth[node] + 1
        left = tree._add(leaf_value(left_hist), len(left_rows), depth)
        right = tree._add(leaf_value(right_hist), len(right_rows), depth)
        tree.feature[node], tree.bin[node], tree.missing_left[node] = split.feature, split.bin, split.missing_left
        tree.left[node], tree.right[node], tree.gain[node] = left, right, split.gain
        leaves += 1
        consider(left, left_rows, left_hist)
        consider(right, right_rows, right_hist)
    return tree.freeze()
