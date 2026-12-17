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


def fig_shrinkage():
    d = R["shrinkage"]
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for (lr, v), color in zip(d.items(), (AQUA, BLUE, YELLOW, ORANGE)):
        y = v["val_rmse"]
        ax.plot(np.arange(1, len(y) + 1), y, color=color, lw=2, label=f"learning rate {lr} (best at round {v['best_round']})")
        ax.scatter([v["best_round"]], [y[v["best_round"] - 1]], color=color, s=40, edgecolor="white", zorder=3)
    ax.set_xscale("log")
    ax.set_ylim(1.0, 2.2)
    ax.set_xlabel("boosting rounds")
    ax.set_ylabel("RMSE on held-out data")
    ax.set_title("Smaller steps need more trees and end lower")
    ax.legend(loc="upper right")
    save(fig, "fig4_shrinkage.png")


def fig_growth_missing():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    g = R["growth"]
    x = [str(r["leaves"]) for r in g]
    axes[0].plot(x, [r["depth"]["test"] for r in g], color=ORANGE, lw=2, marker="o", ms=5, mec="white", label="level by level")
    axes[0].plot(x, [r["leaf"]["test"] for r in g], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="best leaf first")
    axes[0].set_xlabel("leaves per tree")
    axes[0].set_ylabel("RMSE on held-out data")
    axes[0].set_title("Two ways to grow a tree")
    axes[0].legend(loc="upper right")
    m = [r for r in R["missing"] if r["pattern"] == "large values only"]
    x = [f"{100 * r['share']:.0f}%" for r in m]
    axes[1].plot(x, [r["mean_imputation"] for r in m], color=ORANGE, lw=2, marker="o", ms=5, mec="white", label="fill in the column mean")
    axes[1].plot(x, [r["native"] for r in m], color=BLUE, lw=2, marker="o", ms=5, mec="white", label="let the tree route missing values")
    axes[1].set_xlabel("share of values missing (the largest in each column)")
    axes[1].set_title("Missing values that carry information")
    axes[1].legend(loc="upper left")
    save(fig, "fig5_growth_and_missing.png")


def fig_importance():
    imp = R["importance"]
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    x = np.arange(len(imp["gain"]))
    ax.bar(x - 0.2, imp["gain"], 0.38, color=BLUE, label="share of total gain")
    ax.bar(x + 0.2, imp["split"], 0.38, color=REF, label="share of splits")
    ax.axvline(4.5, color=INK, lw=1, ls=":")
    ax.text(4.6, 0.55 * max(imp["gain"]), "x5 to x9 are pure noise", fontsize=8.5)
    ax.set_xticks(x, [f"x{i}" for i in x])
    ax.set_ylabel("importance")
    ax.set_title("Which features the model used")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    save(fig, "fig6_importance.png")


def tables():
    out = ["# Result tables", "", f"Generated by `scripts/report.py`. {R['rounds']} boosting rounds unless stated.", "", "## Accuracy on held-out data (mean of 5 splits, standard deviation in brackets)", ""]
    names = list(MODEL_COLOR)[:5]
    out += ["| Dataset | Metric | " + " | ".join(names) + " |", "|---|---|" + "---:|" * len(names)]
    for r in R["accuracy"]:
        out.append(f"| {r['dataset']} | {r['metric']} | " + " | ".join(f"{r['models'][m]['score']:.4f} ({r['models'][m]['sd']:.4f})" if m in r["models"] else "–" for m in names) + " |")
    out += ["", "### Seconds to fit", "", "| Dataset | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for r in R["accuracy"]:
        out.append(f"| {r['dataset']} | " + " | ".join(f"{r['models'][m]['seconds']:.2f}" if m in r["models"] else "–" for m in names) + " |")
    cols = ["this project", "this project, no histogram subtraction", "scikit-learn histogram boosting", "scikit-learn exact boosting"]
    out += ["", "## Training time, seconds (Friedman data, 10 features)", "", "| Rows | " + " | ".join(cols) + " | This project ÷ scikit-learn histogram |", "|---:|" + "---:|" * (len(cols) + 1)]
    for r in R["speed"]:
        out.append(f"| {r['rows']:,} | " + " | ".join(f"{r[c]:.2f}" if c in r else "–" for c in cols) + f" | {r['this project'] / r['scikit-learn histogram boosting']:.1f} |")
    out += ["", "## One setting at a time (Friedman data, 6,000 training rows, noise standard deviation 1)", "", "| Setting | Value | RMSE, held-out | RMSE, training | Seconds |", "|---|---:|---:|---:|---:|"]
    out += [f"| {SETTING[r['setting']]} | {r['value']:g} | {r['test']:.3f} | {r['train']:.3f} | {r['seconds']:.2f} |" for r in R["sweep"]]
    out += ["", "## Growth policy", "", "| Leaves | Best leaf first: held-out | training | mean depth | Level by level: held-out | training | mean depth |", "|---:|" + "---:|" * 6]
    out += [f"| {r['leaves']} | " + " | ".join(f"{r[p][k]:.3f}" if k != "depth" else f"{r[p][k]:.1f}" for p in ("leaf", "depth") for k in ("test", "train", "depth")) + " |" for r in R["growth"]]
    out += ["", "## Learning rate", "", "| Learning rate | Best round | RMSE at best round | RMSE at the last round |", "|---:|---:|---:|---:|"]
    out += [f"| {lr} | {v['best_round']} | {min(v['val_rmse']):.3f} | {v['val_rmse'][-1]:.3f} |" for lr, v in R["shrinkage"].items()]
    out += ["", "## Missing values (RMSE on held-out data)", "", "| Which values are missing | Share | Tree routes them | Column mean filled in |", "|---|---:|---:|---:|"]
    out += [f"| {r['pattern']} | {100 * r['share']:.0f}% | {r['native']:.3f} | {r['mean_imputation']:.3f} |" for r in R["missing"]]
    out += ["", "## Feature importance (Friedman data: only x0 to x4 matter)", "", "| Feature | Share of gain | Share of splits |", "|---|---:|---:|"]
    out += [f"| x{i} | {g:.3f} | {s:.3f} |" for i, (g, s) in enumerate(zip(R["importance"]["gain"], R["importance"]["split"]))]
    (ROOT / "results" / "tables.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_accuracy(); fig_speed(); fig_sweeps(); fig_shrinkage(); fig_growth_missing(); fig_importance(); tables()
    print("wrote 6 figures and tables.md")
