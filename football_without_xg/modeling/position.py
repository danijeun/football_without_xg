"""Task B: primary position (FW, MF, DF) from on pitch numbers, basic versus advanced."""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from football_without_xg import evaluate
from football_without_xg.config import SEED
from football_without_xg.features import basic_features, numeric_features, per90

TASK = "B. Position"


def run(train, test, basic_columns):
    """Train on 2024/25, test on 2025/26 version 25, which still has the advanced columns."""
    ytr, yte = train["Pos"].str[:2], test["Pos"].str[:2]
    rows = evaluate.classification(TASK, "Majority class", "baseline", yte, [yte.mode()[0]] * len(yte))

    sets = [
        ("basic (102 column file)", basic_features(train, test, basic_columns)),
        ("advanced (267 column file)", numeric_features(train, test)),
    ]
    for label, feats in sets:
        Xtr, Xte = per90(train, feats), per90(test, feats)
        for name, model in [
            ("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))),
            ("Gradient boosting", HistGradientBoostingClassifier(random_state=SEED)),
        ]:
            pred = model.fit(Xtr, ytr).predict(Xte)
            rows += evaluate.classification(TASK, name, label, yte, pred)
    return rows
