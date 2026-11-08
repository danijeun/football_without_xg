"""Reruns of the prior Kaggle models with each author's own split and seed."""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from football_without_xg.dataset import load

warnings.filterwarnings("ignore")

print("== devraai: LinearRegression Gls ~ Age + xG + npxG (75/25 split, seed 42)")
for name in ["v25", "v36"]:
    df = load(name)
    cols = ["Age", "xG", "npxG"]
    if not set(cols) <= set(df.columns):
        print(f"  {name}: breaks, missing {sorted(set(cols) - set(df.columns))}")
        continue
    p = df[cols + ["Gls"]].dropna()
    Xtr, Xte, ytr, yte = train_test_split(p[cols], p["Gls"], test_size=0.25, random_state=42)
    m = LinearRegression().fit(Xtr, ytr)
    print(
        f"  {name}: n={len(p)} test R2={r2_score(yte, m.predict(Xte)):.3f} coefs={dict(zip(cols, m.coef_.round(3), strict=True))}"
    )
    print(f"  {name}: corr(xG, npxG)={p.xG.corr(p.npxG):.3f}")
    m1 = LinearRegression().fit(Xtr[["xG"]], ytr)
    print(f"  {name}: xG only test R2={r2_score(yte, m1.predict(Xte[['xG']])):.3f}")

print("\n== patilaakash619: goals_per_90 with LR and RF (80/20 split, seed 42), 2024/25")
df = load("s2425")
num = df.select_dtypes(include=["float64", "int64"]).columns
df[num] = df[num].fillna(df[num].mean())
df["goals_per_90"] = df["Gls"] / df["90s"].replace(0, 1)
df["shot_conversion"] = df["Gls"] / df["Sh"].replace(0, 1) * 100
df["pass_effectiveness"] = df["Cmp%"]
print(f"  rows with 90s == 0 (denominator silently set to 1): {(load('s2425')['90s'] == 0).sum()}")
sets = {
    "author features": ["Age", "MP", "90s", "Gls", "Ast", "G+A", "shot_conversion", "pass_effectiveness"],
    "no goal columns": ["Age", "MP", "90s", "Ast", "pass_effectiveness"],
}
for label, feats in sets.items():
    Xtr, Xte, ytr, yte = train_test_split(df[feats], df["goals_per_90"], test_size=0.2, random_state=42)
    sc = StandardScaler().fit(Xtr)
    for mname, m in [("LR", LinearRegression()), ("RF", RandomForestRegressor(n_estimators=100, random_state=42))]:
        m.fit(sc.transform(Xtr), ytr)
        pred = m.predict(sc.transform(Xte))
        print(
            f"  {label:16s} {mname}: test R2={r2_score(yte, pred):.3f} RMSE={np.sqrt(mean_squared_error(yte, pred)):.3f}"
        )
        if mname == "RF" and label == "author features":
            imp = pd.Series(m.feature_importances_, feats).sort_values(ascending=False).round(3)
            print("   importances:", imp.head(4).to_dict())
            cv = cross_val_score(
                RandomForestRegressor(n_estimators=100, random_state=42), sc.transform(Xtr), ytr, cv=5, scoring="r2"
            )
            print(f"   5 fold CV R2 mean={cv.mean():.3f}")
# same task restricted to players with real minutes
mask = load("s2425")["Min"] >= 450
d2 = df[mask]
Xtr, Xte, ytr, yte = train_test_split(d2[sets["no goal columns"]], d2["goals_per_90"], test_size=0.2, random_state=42)
m = RandomForestRegressor(n_estimators=100, random_state=42).fit(Xtr, ytr)
print(f"  no goal columns, Min>=450 RF: test R2={r2_score(yte, m.predict(Xte)):.3f} (n={len(d2)})")

print("\n== meherajhossain95: drop_duplicates(subset=['Player'])")
for name in ["s2425", "v36"]:
    d = load(name)
    dup = d[d.Player.duplicated(keep=False)]
    print(
        f"  {name}: {d.Player.duplicated().sum()} rows dropped; players with 2+ rows: {dup.Player.nunique()}; same name and same birth year: {d.duplicated(['Player', 'Born']).sum()}"
    )
