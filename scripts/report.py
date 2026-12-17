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


def fig_accuracy():
    rows = R["accuracy"]
    fig, axes = plt.subplots(1, len(rows), figsize=(3.3 * len(rows), 4.1))
    for ax, r in zip(axes, rows):
        names = [m for m in MODEL_COLOR if m in r["models"]]
        vals = [r["models"][m]["score"] for m in names]
        ax.bar(range(len(names)), vals, 0.72, color=[MODEL_COLOR[m] for m in names], yerr=[r["models"][m]["sd"] for m in names], ecolor=MUTED, capsize=2)
        for i, v in enumerate(vals):
            ax.text(i, v + r["models"][names[i]]["sd"], f"{v:.3f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_title(r["dataset"].split(" (")[0], fontsize=10)
        ax.set_xlabel(r["dataset"].split(" (")[1].rstrip(")"), fontsize=8.5)
        ax.set_ylabel(r["metric"] + " (lower is better)", fontsize=8.5)
        ax.set_xticks([])
        ax.set_ylim(0, 1.18 * max(v + r["models"][m]["sd"] for v, m in zip(vals, names)))
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for m, c in list(MODEL_COLOR.items())[:5]]
    fig.legend(handles, list(MODEL_COLOR)[:5], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "fig1_accuracy.png")


def fig_speed():
    rows = R["speed"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for m, ls in (("scikit-learn exact boosting", "-"), ("this project, no histogram subtraction", "--"), ("this project", "-"), ("scikit-learn histogram boosting", "-")):
        pts = [(r["rows"], r[m]) for r in rows if m in r]
        ax.plot(*zip(*pts), color=MODEL_COLOR[m], ls=ls, lw=2, marker="o", ms=5, mec="white", label=m)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training rows (10 features)")
    ax.set_ylabel(f"seconds to fit {R['rounds']} trees")
    ax.set_title("Training time")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "fig2_speed.png")


def fig_sweeps():
    names = ["max_bins", "max_leaves", "learning_rate", "reg_lambda", "min_samples_leaf", "subsample"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6))
    for ax, name in zip(axes.ravel(), names):
        rows = [r for r in R["sweep"] if r["setting"] == name]
        x = [f"{r['value']:g}" for r in rows]
        ax.plot(x, [r["train"] for r in rows], color=REF, lw=2, marker="o", ms=5, mec="white", label="training data")
        ax.plot(x, [r["test"] for r in rows], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="held-out data")
        ax.axhline(1.0, color=INK, lw=1, ls=":")
        ax.set_title(SETTING[name])
        ax.set_ylim(0, 2.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE")
    axes[0, 0].legend(loc="upper right")
    axes[0, 0].text(0.02, 1.04, "noise in the data: the best possible", fontsize=8, color=INK, transform=axes[0, 0].get_yaxis_transform())
    save(fig, "fig3_settings.png")
