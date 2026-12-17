"""Fit a classifier, stop early on a validation set, look inside the first tree.

    python3 examples/quickstart.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from sklearn.datasets import load_breast_cancer  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from gbdt import GBDTClassifier  # noqa: E402

data = load_breast_cancer()
x_train, x_test, y_train, y_test = train_test_split(data.data, data.target, random_state=0)
x_fit, x_val, y_fit, y_val = train_test_split(x_train, y_train, random_state=0)

model = GBDTClassifier(n_estimators=500, learning_rate=0.05, early_stopping_rounds=20).fit(x_fit, y_fit, eval_set=(x_val, y_val))
print(f"stopped after {len(model.trees_)} rounds, kept {model.best_iteration_}")
print(f"test accuracy {100 * (model.predict(x_test) == y_test).mean():.1f}%")

print("\nmost important features:")
importance = model.feature_importances()
for i in importance.argsort()[::-1][:5]:
    print(f"  {data.feature_names[i]:25s} {100 * importance[i]:5.1f}% of the gain")

tree = model.trees_[0][0]
print(f"\nfirst tree: {tree.n_leaves} leaves, depth {tree.max_depth}; its root asks:")
f, b = tree.feature[0], tree.bin[0]
print(f"  is '{data.feature_names[f]}' <= {model.mapper_.threshold(f, b):.3f}?")
