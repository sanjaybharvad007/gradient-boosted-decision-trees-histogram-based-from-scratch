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


def score(kind, model, X, y):
    if kind == "regression":
        return float(np.sqrt(np.mean((model.predict(X) - y) ** 2)))
    return float(np.mean(model.predict(X) != y))


def models(kind, seed):
    reg = kind == "regression"
    return {
        "this project": (GBDTRegressor if reg else GBDTClassifier)(n_estimators=ROUNDS, seed=seed),
        "scikit-learn histogram boosting": (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(max_iter=ROUNDS, early_stopping=False, random_state=seed),
        "scikit-learn exact boosting": (GradientBoostingRegressor if reg else GradientBoostingClassifier)(n_estimators=ROUNDS, random_state=seed),
        "random forest": (RandomForestRegressor if reg else RandomForestClassifier)(n_estimators=ROUNDS, random_state=seed, n_jobs=1),
        "single tree": (DecisionTreeRegressor if reg else DecisionTreeClassifier)(min_samples_leaf=5, random_state=seed),
    }


def accuracy(seeds):
    out = []
    for name, (kind, load) in DATASETS.items():
        X, y = load()
        acc = {}
        for seed in range(seeds):
            xa, xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=seed)
            for m, model in models(kind, seed).items():
                if m == "scikit-learn exact boosting" and len(xa) > 5000 and kind == "classification" and len(np.unique(y)) > 2:
                    continue
                t0 = time.perf_counter()
                model.fit(xa, ya)
                acc.setdefault(m, []).append((score(kind, model, xb, yb), time.perf_counter() - t0))
        out.append({"dataset": name, "kind": kind, "metric": "RMSE" if kind == "regression" else "error rate",
                    "models": {m: {"score": float(np.mean([v[0] for v in vals])), "sd": float(np.std([v[0] for v in vals])), "seconds": float(np.mean([v[1] for v in vals]))} for m, vals in acc.items()}})
    return out


def speed(sizes):
    out = []
    for n in sizes:
        X, y = friedman(n, seed=1)
        row = {"rows": n}
        for m, model in models("regression", 0).items():
            if m in ("random forest", "single tree") or (m == "scikit-learn exact boosting" and n > 50_000):
                continue
            t0 = time.perf_counter()
            model.fit(X, y)
            row[m] = time.perf_counter() - t0
        t0 = time.perf_counter()
        GBDTRegressor(n_estimators=ROUNDS, subtract=False).fit(X, y)
        row["this project, no histogram subtraction"] = time.perf_counter() - t0
        out.append(row)
    return out


def sweep(n, seeds):
    """One setting at a time, on the Friedman problem."""
    grid = {
        "max_bins": [4, 8, 16, 32, 64, 128, 255],
        "max_leaves": [2, 4, 8, 16, 31, 63, 127],
        "learning_rate": [0.01, 0.03, 0.1, 0.3, 1.0],
        "reg_lambda": [0.0, 1.0, 10.0, 100.0, 1000.0],
        "min_samples_leaf": [1, 5, 20, 100, 500],
        "subsample": [0.1, 0.25, 0.5, 0.75, 1.0],
        "colsample": [0.2, 0.4, 0.6, 0.8, 1.0],
    }
    out = []
    for name, values in grid.items():
        for v in values:
            test, train, secs = [], [], []
            for seed in range(seeds):
                X, y = friedman(n, seed)
                xa, xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=seed)
                t0 = time.perf_counter()
                m = GBDTRegressor(n_estimators=ROUNDS, seed=seed, **{name: v}).fit(xa, ya)
                secs.append(time.perf_counter() - t0)
                test.append(score("regression", m, xb, yb))
                train.append(score("regression", m, xa, ya))
            out.append({"setting": name, "value": v, "test": float(np.mean(test)), "train": float(np.mean(train)), "seconds": float(np.mean(secs))})
    return out
