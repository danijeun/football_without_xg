"""Task C: goals plus assists as a count, with no output column among the features."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from football_without_xg import evaluate
from football_without_xg.config import SEED
from football_without_xg.features import OUTPUT, assert_no_leakage, per90

TASK = "C. G+A"
FEATURES = "basic, no output columns"


def features(basic, test):
    feats = [c for c in basic if c not in OUTPUT and c in test.columns]
    assert_no_leakage(feats)
    return feats


def design(df, feats):
    return per90(df, feats).join(np.log(df[["Min"]]))


def run(train, test, basic):
    """Train on 2024/25, test on the final 2025/26 file (version 36)."""
    feats = features(basic, test)
    Xtr, Xte = design(train, feats), design(test, feats)
    ytr, yte = train["G+A"], test["G+A"]

    baseline = (ytr.sum() / train["Min"].sum()) * test["Min"]
    rows = evaluate.counts(TASK, "League rate x minutes", "baseline", yte, baseline)

    for name, model in [
        ("Linear regression", make_pipeline(StandardScaler(), LinearRegression())),
        ("Poisson GLM", make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=3000))),
        ("Gradient boosting, Poisson loss", HistGradientBoostingRegressor(loss="poisson", random_state=SEED)),
    ]:
        pred = np.clip(model.fit(Xtr, ytr).predict(Xte), 1e-6, None)
        rows += evaluate.counts(TASK, name, FEATURES, yte, pred)
    return rows
