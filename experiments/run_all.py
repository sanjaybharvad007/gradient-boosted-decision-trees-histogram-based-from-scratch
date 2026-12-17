"""Run every experiment and write results/results.json.

    python3 experiments/run_all.py            # about six minutes on two cores
    python3 experiments/run_all.py --quick    # under a minute, for CI
"""
import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits, make_classification, make_friedman1  # noqa: E402
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, HistGradientBoostingClassifier,  # noqa: E402
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

from gbdt import GBDTClassifier, GBDTRegressor  # noqa: E402

warnings.filterwarnings("ignore")
ROUNDS = 100


def friedman(n, seed=0):
    return make_friedman1(n, 10, noise=1.0, random_state=seed)


def synthetic_classes(n, seed=0):
    return make_classification(n, 20, n_informative=8, n_redundant=4, flip_y=0.05, class_sep=0.8, random_state=seed)


DATASETS = {
    "diabetes (442 rows)": ("regression", lambda: load_diabetes(return_X_y=True)),
    "friedman (20,000 rows)": ("regression", lambda: friedman(20000)),
    "breast cancer (569 rows)": ("classification", lambda: load_breast_cancer(return_X_y=True)),
    "digits, 10 classes (1,797 rows)": ("classification", lambda: load_digits(return_X_y=True)),
    "synthetic classes (20,000 rows)": ("classification", lambda: synthetic_classes(20000)),
}
