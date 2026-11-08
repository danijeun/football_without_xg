"""Baselines for the three tasks. Writes results/metrics.csv, the source of the README table.

Train on 2024/25. Test on 2025/26: version 25 for tasks A and B (it still has xG and the
advanced columns), version 36 for task C (the final file for the full season).
"""

import warnings

import pandas as pd

from football_without_xg.config import MIN_MINUTES, RESULTS
from football_without_xg.dataset import load, prep
from football_without_xg.features import basic_features
from football_without_xg.modeling import output, position, xg


def main():
    warnings.filterwarnings("ignore")
    v36_columns = set(load("v36").columns)
    train, test = prep(load("s2425")), prep(load("v25"))
    test36 = prep(load("v36"))
    print(f"outfield, Min >= {MIN_MINUTES}: train {len(train)}, test {len(test)}, test v36 {len(test36)}")

    rows = xg.run(train, test, v36_columns)
    rows += position.run(train, test, v36_columns)
    rows += output.run(train, test36, basic_features(train, test, v36_columns))

    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "metrics.csv", index=False)
    key = ["task", "model", "features"]
    wide = table.pivot_table(index=key, columns="metric", values="value", sort=False)
    print(wide.to_string(float_format=lambda v: f"{v:.3f}", na_rep=""))
    print(f"\nwrote {RESULTS / 'metrics.csv'}")


if __name__ == "__main__":
    main()
