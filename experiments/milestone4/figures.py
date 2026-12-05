"""Figures for the Milestone 4 report, from results/milestone4/*.csv. Writes reports/milestone4/figures/."""

import ast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from football_without_xg.config import DATA_RAW, RESULTS, ROOT  # noqa: E402

IN = RESULTS / "milestone4"
OUT = ROOT / "reports" / "milestone4" / "figures"
OURS, THEIRS, NEUTRAL, INK, MUTED = "#257de0", "#f47230", "#b0b0b0", "#191919", "#666666"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def fig_cut():
    """Columns of each FBref table before and after the January 2026 cut."""
    old = pd.read_csv(DATA_RAW / "s2425.csv", nrows=0).columns  # raw header, before harmonize()
    new = set(pd.read_csv(DATA_RAW / "v36.csv", nrows=0).columns)
    names = {
        "keeper_adv": "advanced keeping",
        "gca": "goal and shot creation",
        "misc": "miscellaneous",
        "passing_types": "pass types",
        "playing_time": "playing time",
    }

    def group(c):
        if "_stats_" not in c:
            return "first copy of each name"
        g = c.split("_stats_")[1]
        return names.get(g, g)

    df = pd.DataFrame({"group": [group(c) for c in old], "kept": [c in new for c in old]})
    t = df.groupby("group")["kept"].agg(kept="sum", total="size")
    t["removed"] = t["total"] - t["kept"]
    t = t.sort_values(["kept", "total"])
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    y = np.arange(len(t))
    ax.barh(y, t["kept"], color=OURS, height=0.62, label="kept after the cut")
    ax.barh(y, t["removed"], left=t["kept"], color=NEUTRAL, height=0.62, label="removed", edgecolor="white", lw=1)
    for i, (k, r) in enumerate(zip(t["kept"], t["removed"], strict=True)):
        ax.text(k + r + 0.6, i, f"{k} of {k + r}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, t.index)
    ax.set_xlabel("columns in the 2024/25 file (267 in total; 102 survive)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(OUT / "fig1_cut.png")


def fig_xg():
    d = pd.read_csv(IN / "a_recovered_v25.csv")
    fig, ax = plt.subplots(figsize=(3.3, 3.1))
    order = d.sort_values("xG")
    ax.vlines(order["xG"], order["lo"], order["hi"], color=OURS, alpha=0.12, lw=0.8, label="80% interval")
    ax.scatter(d["xG"], d["xG_hat"], s=9, color=OURS, alpha=0.6, lw=0, label="player")
    m = max(d["xG"].max(), d["xG_hat"].max()) * 1.05
    ax.plot([0, m], [0, m], color=MUTED, lw=1, ls="--", label="perfect recovery")
    ax.set(xlim=(0, m), ylim=(0, m), xlabel="true xG, 2025/26 (version 25)", ylabel="recovered xG")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.savefig(OUT / "fig2_xg.png")


def fig_confusion():
    c = pd.read_csv(IN / "b_confusion.csv")
    pick = [
        ("2025/26 v36", "Logistic regression", "basic"),
        ("2025/26 v36", "Logistic regression", "basic + engineered + recovered xG"),
        ("2025/26 v25", "Logistic regression", "advanced"),
    ]
    titles = [
        "basic columns\n(2025/26 final file)",
        "basic + engineered\n+ recovered xG",
        "all 267 columns\n(ceiling, version 25)",
    ]
    labs = ["FW", "MF", "DF"]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4))
    for ax, key, title in zip(axes, pick, titles, strict=True):
        r = c[(c.test == key[0]) & (c.model == key[1]) & (c.features == key[2])].iloc[0]
        m = np.array(ast.literal_eval(r["matrix"]), dtype=float)
        m = m / m.sum(axis=1, keepdims=True)
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j,
                    i,
                    f"{m[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if m[i, j] > 0.55 else INK,
                )
        ax.set_xticks(range(3), labs)
        ax.set_yticks(range(3), labs)
        ax.grid(False)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xlabel("predicted")
    axes[0].set_ylabel("true position")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_confusion.png")


def fig_head():
    m = pd.read_csv(IN / "metrics.csv")
    panels = [
        ("C2 top third (sistemas)", "roc_auc", "Top third classifier\nROC AUC, 2025/26"),
        ("C3 goals (ardabaranbaytar)", "r2", "Goals, R²\n2026/27, their test rows"),
        ("C3 assists (ardabaranbaytar)", "r2", "Assists, R²\n2026/27, their test rows"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.7), gridspec_kw={"width_ratios": [6, 4, 4]})
    pretty = {
        "LogisticRegression": "logistic regression",
        "HistGradientBoosting": "gradient boosting",
        "RandomForest": "random forest",
        "MLP_baseline": "MLP",
        "Random Forest": "random forest",
        "Ridge Regression": "ridge regression",
        "Linear Regression": "linear regression",
        "gradient boosting, Poisson loss (tuned)": "gradient boosting",
    }
    for ax, (task, metric, title) in zip(axes, panels, strict=True):
        d = m[(m.task == task) & (m.metric == metric)].copy()
        d["ours"] = d.model.str.startswith("Ours")
        d = d.sort_values(["ours", "value"], ascending=[False, False])
        names = [
            pretty.get(
                n.split(": ")[1].replace(" (tuned)", "") if "Poisson" not in n else n.split(": ")[1],
                n.split(": ")[1].replace(" (tuned)", ""),
            )
            for n in d.model
        ]
        x = np.arange(len(d))
        ax.bar(x, d.value, color=np.where(d.ours, OURS, THEIRS), width=0.7, edgecolor="white", lw=1.5)
        ax.errorbar(x, d.value, yerr=[d.value - d.lo, d.hi - d.value], fmt="none", ecolor=INK, lw=0.8, capsize=2)
        for xi, v, hi in zip(x, d.value, d.hi, strict=True):
            ax.text(xi, hi + 0.012, f"{v:.2f}", ha="center", fontsize=6.5, color=INK)
        ax.set_xticks(x, names, rotation=40, ha="right", fontsize=7)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_ylim(0.5 if metric == "roc_auc" else 0, max(d.hi) + 0.08)
        ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=OURS), plt.Rectangle((0, 0), 1, 1, color=THEIRS)]
    fig.legend(
        handles,
        ["ours (trained on past seasons only)", "Kaggle author, rerun on the same data"],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.06),
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig4_head_to_head.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_cut, fig_xg, fig_confusion, fig_head):
        f()
        plt.close("all")
    print(f"wrote {sorted(p.name for p in OUT.glob('*.png'))}")
