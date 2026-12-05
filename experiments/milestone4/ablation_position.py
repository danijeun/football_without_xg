"""Which addition lifts position classification: the engineered ratios or the recovered xG?

Logistic regression, same tuning as experiments.py. Writes results/milestone4/b_ablation.csv.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import OUT, b_design, engineered, groups, position_free_xg, primary, tune, xg_design
from football_without_xg.dataset import load, prep
from football_without_xg.evaluate import bootstrap
from football_without_xg.features import basic_features, per90


def main():
    warnings.filterwarnings("ignore")
    s25raw, v36raw = load("s2425"), load("v36")
    s25, v25, v36, s27 = prep(s25raw), prep(load("v25")), prep(v36raw), prep(load("s2627"))
    basic = basic_features(s25, v36, set(v36raw.columns))
    model, cols, oof = position_free_xg(s25, v25)
    rows = []
    for label, train, test, stacked in [
        ("2025/26 v36", s25, v36, oof),
        (
            "2026/27 v14",
            pd.concat([s25, v36], ignore_index=True),
            s27,
            np.r_[oof, model.predict(xg_design(v36, cols, positions=False))],
        ),
    ]:
        full_tr = b_design(train, basic, model, cols, stacked)
        full_te = b_design(test, basic, model, cols)
        xg_cols = ["xG_hat_per90", "xG_hat_per_shot"]
        eng_cols = list(engineered(train).columns)
        sets = {
            "basic": (per90(train, basic), per90(test, basic)),
            "basic + engineered": (full_tr.drop(columns=xg_cols), full_te.drop(columns=xg_cols)),
            "basic + recovered xG": (full_tr.drop(columns=eng_cols), full_te.drop(columns=eng_cols)),
            "basic + engineered + recovered xG": (full_tr, full_te),
        }
        for name, (Xtr, Xte) in sets.items():
            lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
            best, _, cv = tune(
                lr, {"logisticregression__C": [0.01, 0.1, 1, 10]}, Xtr, primary(train), groups(train), "f1_macro"
            )
            pred = best.predict(Xte)
            f = lambda a, b: f1_score(a, b, average="macro")  # noqa: E731
            lo, hi = bootstrap(f, primary(test), pred)
            rows.append(dict(test=label, features=name, macro_f1=f(primary(test), pred), lo=lo, hi=hi, cv=cv))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b_ablation.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
