"""Rerun the two newest Kaggle notebooks on the pinned data versions.

The notebook code in vendor/ is unchanged. This runner only points its input and output
paths at local folders, turns plots off, and stops the long notebook after the cell that
writes its model metrics. It saves each author's test rows and predictions so that our
models can be scored on exactly the same rows (experiments/milestone4/head_to_head.py).
"""

import builtins
import shutil
import tempfile
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from football_without_xg.config import DATA_RAW, RESULTS  # noqa: E402

VENDOR = Path(__file__).parent / "vendor"
OUT = RESULTS / "milestone4" / "prior_work"


def run_cells(path, replace, stop_after=None):
    """Execute the notebook cells in one namespace, like a kernel would."""
    code = path.read_text()
    for old, new in replace.items():
        assert old in code, f"{old!r} not found in {path.name}"
        code = code.replace(old, new)
    ns = {"__name__": "__notebook__", "display": lambda *a, **k: None}
    plt.show = lambda *a, **k: None
    for cell in code.split("\n# ----\n"):
        exec(compile(cell, str(path), "exec"), ns)
        plt.close("all")
        if stop_after and stop_after in cell:
            break
    return ns


def sistemas():
    """moissmartin: top third of goals plus assists per 90 within position, train 24/25, test 25/26."""
    tmp = Path(tempfile.mkdtemp())
    (tmp / "input").mkdir()
    shutil.copy(DATA_RAW / "s2425.csv", tmp / "input" / "players_data-2024_2025.csv")
    shutil.copy(DATA_RAW / "v36.csv", tmp / "input" / "players_data-2025_2026.csv")
    ns = run_cells(
        VENDOR / "sistemas_notebook44.py",
        {'Path("/kaggle/input")': f'Path("{tmp / "input"}")', 'Path("/kaggle/working")': f'Path("{tmp / "working"}")'},
        stop_after='"model_metrics.csv"',
    )
    metrics = ns["results_table"]
    metrics.to_csv(OUT / "sistemas_metrics.csv", index=False)
    keep = ["Player", "Born", "Squad", "season", "Pos_primary", "high_offensive_output"]
    for split, df, X in [("train", ns["train_df"], ns["X_train_scaled"]), ("test", ns["test_df"], ns["X_test_scaled"])]:
        rows = df[keep].copy()
        if split == "test":
            for name, model in ns["fitted_models"].items():
                rows[f"proba_{name}"] = model.predict_proba(X)[:, 1]
        rows.to_csv(OUT / f"sistemas_{split}_rows.csv", index=False)
    shutil.rmtree(tmp)
    print(metrics.round(3).to_string(index=False))


def ardabaranbaytar():
    """ardabaranbaytar: goals and assists on 2026/27, random 80/20 split with seed 42."""
    old = "/kaggle/input/datasets/hubertsidorowicz/football-players-stats-2026-2027/players_data_light-2026_2027.csv"
    ns = run_cells(VENDOR / "ardabaranbaytar_goals_vs_assists.py", {old: str(DATA_RAW / "s2627_light.csv")})
    test_index = ns["X_test"].index
    rows = ns["outfield"].loc[test_index, ["Player", "Born", "Squad", "Pos", "Min", "Gls", "Ast"]].copy()
    for target, models in [("gls", ns["gls_models"]), ("ast", ns["ast_models"])]:
        for name, model in models.items():
            rows[f"{target}_{name}"] = model.predict(ns["X_test"])
    rows.to_csv(OUT / "ardabaranbaytar_test_rows.csv")
    table = pd.concat({"goals": ns["gls_results_df"], "assists": ns["ast_results_df"]})
    table.to_csv(OUT / "ardabaranbaytar_metrics.csv")
    print(table.round(3).to_string())


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    real_print = builtins.print
    for job in (sistemas, ardabaranbaytar):
        builtins.print = lambda *a, **k: None  # the notebooks print a lot
        try:
            job()
        finally:
            builtins.print = real_print
        real_print(f"== {job.__name__} done")
        for f in sorted(OUT.glob(f"{job.__name__}*metrics.csv")):
            real_print(pd.read_csv(f).round(3).to_string(index=False))
