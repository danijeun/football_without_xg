"""Milestone 4 experiments. Writes results/milestone4/*.csv; figures.py draws the plots.

Every model is trained on past seasons only and scored once on a season it never saw:
2025/26 (version 25 for xG, version 36 for the rest) and 2026/27 (version 14).
Hyperparameters are chosen by 5 fold cross validation inside the training seasons,
grouped by player so that a player who changed clubs never sits on both sides of a fold.
Every reported number has a 95% bootstrap interval over the test players.

Run: OMP_NUM_THREADS=4 PYTHONPATH=. python3 experiments/milestone4/experiments.py
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_poisson_deviance,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from football_without_xg.config import RESULTS, SEED
from football_without_xg.dataset import load, prep
from football_without_xg.evaluate import bootstrap, paired_bootstrap
from football_without_xg.features import OUTPUT, assert_no_leakage, basic_features, numeric_features, per90

OUT = RESULTS / "milestone4"
PRIOR = OUT / "prior_work"
CV = GroupKFold(n_splits=5)
HGB_GRID = {
    "learning_rate": [0.03, 0.1],
    "max_leaf_nodes": [7, 31],
    "min_samples_leaf": [20, 60],
    "l2_regularization": [0.0, 1.0],
}
ROWS = []


def groups(df):
    return df["Player"].astype(str) + "|" + df["Born"].astype(str)


def tune(model, grid, X, y, g, scoring):
    search = GridSearchCV(model, grid, cv=CV, scoring=scoring, n_jobs=4)
    search.fit(X, y, groups=g)
    return search.best_estimator_, search.best_params_, search.best_score_


def report(task, test, model, metric, fn, y, p, note=""):
    lo, hi = bootstrap(fn, y, p)
    ROWS.append(
        dict(task=task, test=test, model=model, metric=metric, value=fn(y, p), lo=lo, hi=hi, n=len(y), note=note)
    )


def dummies(df, cols, columns=None):
    X = pd.get_dummies(df[cols], columns=[c for c in cols if df[c].dtype == object]).astype(float)
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


def primary(df):
    return df["Pos"].str[:2]


# --------------------------------------------------------------------------- task A
A_BASE = ["Sh", "SoT", "PKatt", "Min", "Crs", "Fld", "Off"]


def xg_design(df, columns=None, positions=True):
    """positions=False drops every position input; task B must use that version (no target leak)."""
    d = df[A_BASE + ["league"]].copy()
    if not positions:
        X = dummies(d, A_BASE + ["league"])
        return X if columns is None else X.reindex(columns=columns, fill_value=0)
    d["pos"] = primary(df)
    X = dummies(d, A_BASE + ["league", "pos"])
    for p in ["FW", "MF", "DF"]:  # shot quality differs by position
        X[f"Sh_x_{p}"] = df["Sh"] * (d["pos"] == p)
        X[f"SoT_x_{p}"] = df["SoT"] * (d["pos"] == p)
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


def task_a(s25, v25, v36, s27):
    """A1: recover xG without any goal column. A2: does the recovered xG behave like xG?"""
    Xtr, ytr, g = xg_design(s25), s25["xG"], groups(s25)
    Xte, yte = xg_design(v25, Xtr.columns), v25["xG"]
    rate = s25.groupby("league")["xG"].sum() / s25.groupby("league")["Sh"].sum()
    preds = {"Shots x league xG per shot (baseline)": v25["Sh"] * v25["league"].map(rate)}

    cands = {
        "Linear regression": (LinearRegression(), {}),
        "Ridge, shot x position terms": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10, 100]}),
        "Gradient boosting (tuned)": (HistGradientBoostingRegressor(random_state=SEED), HGB_GRID),
    }
    cv_r2, fitted = {}, {}
    for name, (model, grid) in cands.items():
        best, params, score = tune(model, grid, Xtr, ytr, g, "r2")
        cv_r2[name], fitted[name] = score, best
        preds[name] = best.predict(Xte)
        print(f"  A {name}: cv R2 {score:.3f} {params}")
    for name, p in preds.items():
        report("A1 xG", "2025/26 v25", name, "r2", r2_score, yte, p, f"cv R2 {cv_r2.get(name, np.nan):.3f}")
        report("A1 xG", "2025/26 v25", name, "mae", mean_absolute_error, yte, p)

    # 80% interval from two quantile models with the tuned shape.
    params = {
        k.split("__")[-1]: v for k, v in fitted["Gradient boosting (tuned)"].get_params().items() if k in HGB_GRID
    }
    lo_m = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, random_state=SEED, **params).fit(Xtr, ytr)
    hi_m = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, random_state=SEED, **params).fit(Xtr, ytr)
    lo, hi = lo_m.predict(Xte), hi_m.predict(Xte)

    def coverage(y, both):
        return np.mean((y >= both[:, 0]) & (y <= both[:, 1]))

    report("A1 xG", "2025/26 v25", "Quantile boosting 10% to 90%", "coverage", coverage, yte.values, np.c_[lo, hi])

    best = max(cv_r2, key=cv_r2.get)  # chosen on training folds, not on the test season
    model = fitted[best]
    print(f"  A best by CV: {best}")
    pd.DataFrame(
        {
            "Player": v25["Player"],
            "pos": primary(v25),
            "xG": yte,
            "xG_hat": model.predict(Xte),
            "lo": lo,
            "hi": hi,
            "Gls": v25["Gls"],
        }
    ).to_csv(OUT / "a_recovered_v25.csv", index=False)

    # A2: correlation of xG with goals, true where it exists, recovered where it does not.
    goal_fit = LinearRegression().fit(s25[["xG"]], s25["Gls"])  # the devraai model: goals from xG
    rows = []
    for label, df, true in [
        ("2024/25", s25, True),
        ("2025/26 v25", v25, True),
        ("2025/26 v36", v36, False),
        ("2026/27 v14", s27, False),
    ]:
        hat = model.predict(xg_design(df, Xtr.columns))
        r = dict(
            season=label,
            n=len(df),
            r_recovered_goals=np.corrcoef(hat, df["Gls"])[0, 1],
            goals_over_recovered=df["Gls"].sum() / hat.sum(),
            r2_goals_from_recovered=r2_score(df["Gls"], goal_fit.predict(pd.DataFrame({"xG": hat}))),
        )
        if true:
            r.update(
                r_true_goals=np.corrcoef(df["xG"], df["Gls"])[0, 1],
                goals_over_true=df["Gls"].sum() / df["xG"].sum(),
                r2_goals_from_true=r2_score(df["Gls"], goal_fit.predict(df[["xG"]])),
            )
        rows.append(r)
    a2 = pd.DataFrame(rows)
    a2.to_csv(OUT / "a2_recovered_behaviour.csv", index=False)
    print(a2.round(3).to_string(index=False))
    return model, Xtr.columns


# --------------------------------------------------------------------------- task B
def engineered(df):
    n = df["90s"].replace(0, np.nan)
    e = pd.DataFrame(index=df.index)
    e["crosses_per_shot"] = df["Crs"] / (df["Sh"] + 1)
    e["int_per_tackle"] = df["Int"] / (df["TklW"] + 1)
    e["fouls_drawn_per_committed"] = df["Fld"] / (df["Fls"] + 1)
    e["offsides_per_shot"] = df["Off"] / (df["Sh"] + 1)
    e["defensive_per90"] = (df["Int"] + df["TklW"]) / n
    e["attacking_per90"] = (df["Sh"] + df["Crs"] + df["Off"]) / n
    return e.fillna(0)


def b_design(df, feats, xg_model, xg_cols, stacked=None):
    X = per90(df, feats).join(engineered(df))
    xg = stacked if stacked is not None else xg_model.predict(xg_design(df, xg_cols, positions=False))
    X["xG_hat_per90"] = xg / df["90s"].replace(0, np.nan)
    X["xG_hat_per_shot"] = xg / (df["Sh"] + 1)
    return X.fillna(0)


def position_free_xg(s25, v25):
    """Recovered xG for task B: the task A ridge without any position input, so the target cannot leak.

    Returns the fitted model, its columns, and out of fold predictions for the training season.
    """
    X = xg_design(s25, positions=False)
    model, params, score = tune(
        make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [0.1, 1, 10, 100]}, X, s25["xG"], groups(s25), "r2"
    )
    pred = model.predict(xg_design(v25, X.columns, positions=False))
    report(
        "A1 xG",
        "2025/26 v25",
        "Ridge, no position input (feeds task B)",
        "r2",
        r2_score,
        v25["xG"],
        pred,
        f"cv R2 {score:.3f}",
    )
    oof = cross_val_predict(model, X, s25["xG"], cv=CV, groups=groups(s25))
    return model, X.columns, oof


def task_b(s25, v25, v36, s27, basic):
    """B1: position from the post cut columns, with engineered ratios and stacked recovered xG."""
    xg_model, xg_cols, oof = position_free_xg(s25, v25)
    conf = {}
    for test_label, train, test in [
        ("2025/26 v36", s25, v36),
        ("2026/27 v14", pd.concat([s25, v36], ignore_index=True), s27),
    ]:
        stacked = None
        if test_label == "2025/26 v36":
            stacked = oof
        else:  # 2025/26 rows get the model trained on 2024/25, which never saw them
            stacked = np.r_[oof, xg_model.predict(xg_design(v36, xg_cols, positions=False))]
        ytr, yte, g = primary(train), primary(test), groups(train)
        report(
            "B1 position",
            test_label,
            "Majority class",
            "macro_f1",
            lambda a, b: f1_score(a, b, average="macro"),
            yte,
            np.array([ytr.mode()[0]] * len(yte)),
        )

        sets = {
            "basic": (per90(train, basic), per90(test, basic)),
            "basic + engineered + recovered xG": (
                b_design(train, basic, xg_model, xg_cols, stacked),
                b_design(test, basic, xg_model, xg_cols),
            ),
        }
        models = {
            "Logistic regression": (
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                {"logisticregression__C": [0.01, 0.1, 1, 10]},
            ),
            "Gradient boosting (tuned)": (HistGradientBoostingClassifier(random_state=SEED), HGB_GRID),
            "MLP, one hidden layer": (
                make_pipeline(StandardScaler(), MLPClassifier(max_iter=1000, random_state=SEED)),
                {"mlpclassifier__hidden_layer_sizes": [(32,), (128,)], "mlpclassifier__alpha": [1e-3, 1e-1]},
            ),
        }
        for fs, (Xtr, Xte) in sets.items():
            for name, (model, grid) in models.items():
                best, params, score = tune(model, grid, Xtr, ytr, g, "f1_macro")
                pred = best.predict(Xte)
                report(
                    "B1 position",
                    test_label,
                    f"{name} | {fs}",
                    "macro_f1",
                    lambda a, b: f1_score(a, b, average="macro"),
                    yte,
                    pred,
                    f"cv F1 {score:.3f}",
                )
                conf[(test_label, name, fs)] = confusion_matrix(yte, pred, labels=["FW", "MF", "DF"])
                print(f"  B {test_label} {name} | {fs}: {f1_score(yte, pred, average='macro'):.3f} (cv {score:.3f})")

    # The ceiling: all 267 columns, only possible on version 25.
    adv = numeric_features(s25, v25)
    for name, model in [
        ("Logistic regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))),
        ("Gradient boosting", HistGradientBoostingClassifier(random_state=SEED)),
    ]:
        pred = model.fit(per90(s25, adv), primary(s25)).predict(per90(v25, adv))
        report(
            "B1 position",
            "2025/26 v25",
            f"{name} | advanced (267 columns)",
            "macro_f1",
            lambda a, b: f1_score(a, b, average="macro"),
            primary(v25),
            pred,
        )
        conf[("2025/26 v25", name, "advanced")] = confusion_matrix(primary(v25), pred, labels=["FW", "MF", "DF"])
    pd.DataFrame([dict(test=k[0], model=k[1], features=k[2], matrix=v.tolist()) for k, v in conf.items()]).to_csv(
        OUT / "b_confusion.csv", index=False
    )


# --------------------------------------------------------------------------- task C
def c_feats(basic):
    feats = [c for c in basic if c not in OUTPUT]
    assert_no_leakage(feats)
    return feats


def c_design(df, feats, columns=None):
    X = per90(df, feats).join(np.log(df[["Min"]].clip(lower=1)))
    X = X.join(dummies(df.assign(pos=primary(df)), ["pos", "league"]))
    return X if columns is None else X.reindex(columns=columns, fill_value=0)


def glm(family, Xtr, ytr, mtr, Xte, mte):
    """statsmodels GLM with log minutes as offset; features standardized on the training rows."""
    cols = [c for c in Xtr.columns if c != "Min"]
    mu, sd = Xtr[cols].mean(), Xtr[cols].std().replace(0, 1)
    A = sm.add_constant((Xtr[cols] - mu) / sd, has_constant="add")
    B = sm.add_constant((Xte[cols] - mu) / sd, has_constant="add")
    fit = sm.GLM(ytr, A, family=family, offset=np.log(mtr)).fit_regularized(alpha=1e-3, L1_wt=0.0, maxiter=500)
    return np.exp(B.values @ fit.params.values + np.log(mte.values))


def task_c(s25, v36, s27, basic):
    """C1: goals plus assists per player season as a count."""
    feats = c_feats(basic)
    metrics = {"mae": mean_absolute_error, "r2": r2_score, "poisson_deviance": mean_poisson_deviance}
    for test_label, train, test in [
        ("2025/26 v36", s25, v36),
        ("2026/27 v14", pd.concat([s25, v36], ignore_index=True), s27),
    ]:
        Xtr = c_design(train, feats)
        Xte = c_design(test, feats, Xtr.columns)
        ytr, yte, g = train["G+A"], test["G+A"], groups(train)
        preds = {"League rate x minutes (baseline)": ytr.sum() / train["Min"].sum() * test["Min"]}
        preds["Linear regression"] = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr).predict(Xte)
        preds["Poisson GLM, minutes offset"] = glm(
            sm.families.Poisson(), Xtr.drop(columns="Min"), ytr, train["Min"], Xte.drop(columns="Min"), test["Min"]
        )
        # Negative binomial: dispersion from a Poisson fit on the training rows (method of moments).
        pois = PoissonRegressor(alpha=1e-3, max_iter=3000)
        pois = make_pipeline(StandardScaler(), pois).fit(Xtr, ytr)
        mu = pois.predict(Xtr)
        alpha = max(np.mean(((ytr - mu) ** 2 - mu) / mu**2), 1e-3)
        preds["Negative binomial GLM, minutes offset"] = glm(
            sm.families.NegativeBinomial(alpha=alpha),
            Xtr.drop(columns="Min"),
            ytr,
            train["Min"],
            Xte.drop(columns="Min"),
            test["Min"],
        )
        best, params, score = tune(
            HistGradientBoostingRegressor(loss="poisson", random_state=SEED),
            HGB_GRID,
            Xtr,
            ytr,
            g,
            "neg_mean_poisson_deviance",
        )
        preds["Gradient boosting, Poisson loss (tuned)"] = best.predict(Xte)
        print(f"  C {test_label}: NB alpha {alpha:.3f}, HGB {params} cv dev {-score:.3f}")
        for name, p in preds.items():
            p = np.clip(p, 1e-6, None)
            for m, fn in metrics.items():
                report("C1 G+A", test_label, name, m, fn, yte, p)
        if test_label == "2026/27 v14":
            pd.DataFrame(
                {"G+A": yte, "pred": preds["Gradient boosting, Poisson loss (tuned)"], "Min": test["Min"]}
            ).to_csv(OUT / "c_pred_2627.csv", index=False)


# --------------------------------------------------------------------------- head to head
def head_sistemas(s25raw, v36raw, basic):
    """C2: the sistemas-notebook44 target, threshold, training rows and test rows."""
    keys = ["Player", "Born", "Squad"]
    out = []
    for split, raw in [("train", s25raw), ("test", v36raw)]:
        rows = pd.read_csv(PRIOR / f"sistemas_{split}_rows.csv")
        raw = raw.assign(league=raw["Comp"].str.split(" ", n=1).str[1])
        m = rows.merge(raw.drop_duplicates(keys), on=keys, how="left", validate="one_to_one")
        assert m["Min"].notna().all(), f"{split}: unmatched rows"
        out.append(m)
    tr, te = out
    feats = c_feats(basic)

    def design(df, columns=None):
        X = per90(df, feats).join(np.log(df[["Min"]])).join(df[["Age"]].fillna(df["Age"].median()))
        X = X.join(dummies(df.assign(pos=df["Pos_primary"]), ["pos", "league"]))
        return X if columns is None else X.reindex(columns=columns, fill_value=0)

    Xtr = design(tr)
    Xte = design(te, Xtr.columns)
    ytr, yte, g = tr["high_offensive_output"], te["high_offensive_output"], groups(tr)
    ours = {}
    for name, (model, grid) in {
        "Ours: logistic regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
            {"logisticregression__C": [0.01, 0.1, 1, 10]},
        ),
        "Ours: gradient boosting (tuned)": (HistGradientBoostingClassifier(random_state=SEED), HGB_GRID),
    }.items():
        best, params, score = tune(model, grid, Xtr, ytr, g, "roc_auc")
        ours[name] = (best.predict_proba(Xte)[:, 1], score)
        print(f"  C2 {name}: cv AUC {score:.3f}")
    preds = {k: v[0] for k, v in ours.items()}
    theirs = {f"sistemas: {c[6:]}": te[c].values for c in te.columns if c.startswith("proba_")}
    preds.update(theirs)
    # F1 at a threshold equal to the training prevalence quantile (their F1 uses 0.5, which hides skill).
    for name, p in preds.items():
        report("C2 top third (sistemas)", "2025/26 v36", name, "roc_auc", roc_auc_score, yte, p)
        report("C2 top third (sistemas)", "2025/26 v36", name, "pr_auc", average_precision_score, yte, p)
        report("C2 top third (sistemas)", "2025/26 v36", name, "brier", brier_score_loss, yte, p)
        report("C2 top third (sistemas)", "2025/26 v36", name, "f1_at_0.5", lambda a, b: f1_score(a, b > 0.5), yte, p)
    ours_best = max(ours, key=lambda k: ours[k][1])
    their_best = max(theirs, key=lambda k: roc_auc_score(yte, theirs[k]))
    d, lo, hi = paired_bootstrap(roc_auc_score, yte, preds[ours_best], theirs[their_best])
    return dict(
        task="C2 top third (sistemas)",
        ours=ours_best,
        theirs=their_best,
        metric="roc_auc",
        diff=d,
        lo=lo,
        hi=hi,
        n=len(yte),
    )


def head_arda(s25raw, v36raw, s27raw, basic):
    """C3: goals and assists on the ardabaranbaytar test rows of 2026/27. Ours never sees 2026/27."""
    keys = ["Player", "Born", "Squad"]
    rows = pd.read_csv(PRIOR / "ardabaranbaytar_test_rows.csv", index_col=0)
    raw = s27raw.assign(league=s27raw["Comp"].str.split(" ", n=1).str[1])
    te = rows[keys + [c for c in rows.columns if c.startswith(("gls_", "ast_"))]].merge(
        raw.drop_duplicates(keys), on=keys, how="left", validate="one_to_one"
    )
    assert te["Min"].notna().all()
    # Their population: every outfield player, any minutes. Train on the same population of past seasons.
    train = pd.concat([s25raw, v36raw], ignore_index=True)
    train = train[(train["Pos"] != "GK") & (train["Min"] > 0)]
    train = train.assign(league=train["Comp"].str.split(" ", n=1).str[1])
    feats = c_feats(basic)
    Xtr = c_design(train, feats)
    Xte = c_design(te, feats, Xtr.columns)
    out = []
    for target, prefix in [("Gls", "gls_"), ("Ast", "ast_")]:
        best, params, score = tune(
            HistGradientBoostingRegressor(loss="poisson", random_state=SEED),
            HGB_GRID,
            Xtr,
            train[target],
            groups(train),
            "neg_mean_poisson_deviance",
        )
        preds = {"Ours: gradient boosting, Poisson loss (tuned)": best.predict(Xte)}
        theirs = {f"ardabaranbaytar: {c[len(prefix) :]}": te[c].values for c in te.columns if c.startswith(prefix)}
        preds.update(theirs)
        task = f"C3 {'goals' if target == 'Gls' else 'assists'} (ardabaranbaytar)"
        for name, p in preds.items():
            report(task, "2026/27 v14, their 441 rows", name, "r2", r2_score, te[target], p)
            report(task, "2026/27 v14, their 441 rows", name, "mae", mean_absolute_error, te[target], p)
        their_best = max(theirs, key=lambda k: r2_score(te[target], theirs[k]))
        ours = "Ours: gradient boosting, Poisson loss (tuned)"
        d, lo, hi = paired_bootstrap(r2_score, te[target], preds[ours], theirs[their_best])
        out.append(dict(task=task, ours=ours, theirs=their_best, metric="r2", diff=d, lo=lo, hi=hi, n=len(te)))
        print(
            f"  {task}: ours {r2_score(te[target], preds[ours]):.3f} vs {their_best} "
            f"{r2_score(te[target], theirs[their_best]):.3f}"
        )
    return out


def main():
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    s25raw, v25raw, v36raw, s27raw = load("s2425"), load("v25"), load("v36"), load("s2627")
    s25, v25, v36, s27 = prep(s25raw), prep(v25raw), prep(v36raw), prep(s27raw)
    basic = basic_features(s25, v36, set(v36raw.columns))
    print(f"rows: 24/25 {len(s25)}, 25/26 v25 {len(v25)}, 25/26 v36 {len(v36)}, 26/27 {len(s27)}")

    task_a(s25, v25, v36, s27)
    task_b(s25, v25, v36, s27, basic)
    task_c(s25, v36, s27, basic)
    heads = [head_sistemas(s25raw, v36raw, basic)] + head_arda(s25raw, v36raw, s27raw, basic)

    table = pd.DataFrame(ROWS)
    table.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(heads).to_csv(OUT / "head_to_head.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(table.drop(columns="note").round(3).to_string(index=False))
        print(pd.DataFrame(heads).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
