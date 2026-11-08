"""Task A: recover xG from the basic stats that survived the January 2026 cut."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from football_without_xg import evaluate
from football_without_xg.config import SEED

TASK = "A. xG"
# Shot volume, penalties attempted, crossing, fouls drawn and offsides. No goal column.
BASE = ["Sh", "SoT", "PKatt", "Min", "Crs", "Fld", "Off"]
GOALS = ["PK", "Gls"]


def design(df, feats, columns=None):
    X = pd.get_dummies(df[feats + ["league"]], columns=["league"]).astype(float)
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


def run(train, test, basic_columns):
    """Train on 2024/25, test on the first half of 2025/26 where true xG still exists."""
    rate = train.groupby("league")["xG"].sum() / train.groupby("league")["Sh"].sum()
    naive = test["Sh"] * test["league"].map(rate)
    rows = evaluate.regression(TASK, "Shots x league xG per shot", "baseline", test["xG"], naive)

    for label, feats in [("basic, with goals", BASE + GOALS), ("basic, without goals", BASE)]:
        missing = set(feats) - set(basic_columns)
        if missing:
            raise ValueError(f"not available after the cut: {sorted(missing)}")
        Xtr = design(train, feats)
        Xte = design(test, feats, Xtr.columns)
        for name, model in [
            ("Linear regression", LinearRegression()),
            ("Gradient boosting", HistGradientBoostingRegressor(random_state=SEED)),
        ]:
            pred = model.fit(Xtr, train["xG"]).predict(Xte)
            rows += evaluate.regression(TASK, name, label, test["xG"], pred)
    return rows
