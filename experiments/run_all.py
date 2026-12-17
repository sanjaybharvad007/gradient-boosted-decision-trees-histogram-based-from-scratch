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


def growth(n, seeds):
    out = []
    for leaves in (4, 8, 16, 32, 64):
        row = {"leaves": leaves}
        for policy in ("leaf", "depth"):
            vals = []
            for seed in range(seeds):
                X, y = friedman(n, seed)
                xa, xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=seed)
                m = GBDTRegressor(n_estimators=ROUNDS, max_leaves=leaves, growth=policy, seed=seed).fit(xa, ya)
                vals.append((score("regression", m, xb, yb), score("regression", m, xa, ya), np.mean([t[0].max_depth for t in m.trees_])))
            row[policy] = {"test": float(np.mean([v[0] for v in vals])), "train": float(np.mean([v[1] for v in vals])), "depth": float(np.mean([v[2] for v in vals]))}
        out.append(row)
    return out


def shrinkage(n, rounds):
    X, y = friedman(n, 0)
    xa, xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=0)
    out = {}
    for lr in (0.02, 0.1, 0.5, 1.0):
        m = GBDTRegressor(n_estimators=rounds, learning_rate=lr).fit(xa, ya, eval_set=(xb, yb))
        out[str(lr)] = {"val_rmse": np.sqrt(2 * np.array(m.val_loss_)).tolist(), "train_rmse": np.sqrt(2 * np.array(m.train_loss_)).tolist(),
                        "best_round": int(np.argmin(m.val_loss_)) + 1}
    return out


def missing(n, seeds):
    """Remove values and compare the tree's own handling with filling in the column mean."""
    out = []
    for pattern in ("at random", "large values only"):
        for share in (0.0, 0.1, 0.3, 0.5):
            native, imputed = [], []
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                X, y = friedman(n, seed)
                if pattern == "at random":
                    gone = rng.random(X.shape) < share
                else:                                   # the largest values of each column disappear: missingness carries information
                    gone = X > np.quantile(X, 1 - share, axis=0) if share else np.zeros_like(X, dtype=bool)
                Xm = np.where(gone, np.nan, X)
                xa, xb, ya, yb = train_test_split(Xm, y, test_size=0.25, random_state=seed)
                native.append(score("regression", GBDTRegressor(n_estimators=ROUNDS, seed=seed).fit(xa, ya), xb, yb))
                means = np.nanmean(xa, axis=0)
                fill = lambda A: np.where(np.isnan(A), means, A)
                imputed.append(score("regression", GBDTRegressor(n_estimators=ROUNDS, seed=seed).fit(fill(xa), ya), fill(xb), yb))
            out.append({"pattern": pattern, "share": share, "native": float(np.mean(native)), "mean_imputation": float(np.mean(imputed))})
    return out


def importance(n):
    X, y = friedman(n, 0)                               # y depends on features 0-4; 5-9 are noise
    m = GBDTRegressor(n_estimators=ROUNDS).fit(X, y)
    return {"gain": m.feature_importances("gain").tolist(), "split": m.feature_importances("split").tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    q = args.quick
    global ROUNDS
    if q:
        ROUNDS = 15
    t0 = time.time()
    res = {"rounds": ROUNDS}
    steps = [("accuracy", lambda: accuracy(1 if q else 5)), ("speed", lambda: speed([1000, 4000] if q else [1000, 3000, 10_000, 30_000, 100_000, 300_000])),
             ("sweep", lambda: sweep(1500 if q else 8000, 1 if q else 3)), ("growth", lambda: growth(1500 if q else 8000, 1 if q else 3)),
             ("shrinkage", lambda: shrinkage(1500 if q else 8000, 30 if q else 600)), ("missing", lambda: missing(1500 if q else 8000, 1 if q else 3)),
             ("importance", lambda: importance(1500 if q else 8000))]
    for name, fn in steps:
        res[name] = fn()
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)
    res["seconds"] = time.time() - t0
    pathlib.Path(args.out).write_text(json.dumps(res))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
