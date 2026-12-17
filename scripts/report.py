"""Draw the figures and tables from results/results.json."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
MODEL_COLOR = {"this project": BLUE, "scikit-learn histogram boosting": ORANGE, "scikit-learn exact boosting": YELLOW, "random forest": AQUA, "single tree": REF,
               "this project, no histogram subtraction": REF}
SETTING = {"max_bins": "bins per feature", "max_leaves": "leaves per tree", "learning_rate": "learning rate", "reg_lambda": "L2 penalty on leaf values",
           "min_samples_leaf": "smallest leaf, samples", "subsample": "share of rows per tree", "colsample": "share of features per tree"}


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
