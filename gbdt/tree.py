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
