"""Video insight: who is finishing above or below their recovered xG in 2026/27, a season with no xG.

Uses the task A ridge model (trained on 2024/25). Writes results/milestone4/insight_2627.csv.
Run: OMP_NUM_THREADS=4 PYTHONPATH=. python3 experiments/milestone4/insight_2627.py
"""

import sys
import warnings
from pathlib import Path

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from experiments import OUT, groups, tune, xg_design  # noqa: E402
from football_without_xg.dataset import load, prep  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    s25, v25, s27 = prep(load("s2425")), prep(load("v25")), prep(load("s2627"))
    X = xg_design(s25)
    model, _, _ = tune(
        make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10, 100]}, X, s25["xG"], groups(s25), "r2"
    )
    for label, df in [("2025/26 v25 (check against true xG)", v25), ("2026/27 v14", s27)]:
        df = df.assign(xG_hat=model.predict(xg_design(df, X.columns)))
        df["np_gap"] = df["Gls"] - df["PK"] - (df["xG_hat"] - 0.76 * df["PKatt"])  # non penalty goals minus xG
        if "xG" in df:
            print(
                label,
                "r(gap, true gap) =",
                round(df["np_gap"].corr(df["Gls"] - df["PK"] - (df["xG"] - 0.76 * df["PKatt"])), 3),
            )
    cols = ["Player", "Squad", "Comp", "Pos", "Min", "Sh", "SoT", "Gls", "PK", "xG_hat", "np_gap"]
    t = df[cols].sort_values("np_gap")
    t.round(2).to_csv(OUT / "insight_2627.csv", index=False)
    print("over:\n", t.tail(8).round(2).to_string(index=False))
    print("under:\n", t.head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
