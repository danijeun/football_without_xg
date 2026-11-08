"""meherajhossain95: PCA (95% variance) + cosine kNN, component counts on 2024/25 after the author's dedupe."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from football_without_xg.dataset import load

df = load("s2425").drop_duplicates(subset=["Player"], keep="first")
gk = [
    "GA",
    "GA90",
    "SoTA",
    "Saves",
    "Stp",
    "Stp%",
    "CS",
    "PKA",
    "PKsv",
    "PKm",
    "PSxG",
    "PSxG/SoT",
    "PSxG+/-",
    "/90",
    "Att (GK)",
    "Thr",
    "Launch%",
    "AvgLen",
    "Recov",
    "Opp",
]
of = [
    "Gls",
    "Ast",
    "xG",
    "npxG",
    "xAG",
    "Sh",
    "SoT",
    "Cmp",
    "Att",
    "Cmp%",
    "TotDist",
    "PrgDist",
    "xA",
    "KP",
    "PPA",
    "PrgC",
    "PrgP",
    "PrgR",
    "SCA90",
    "GCA90",
    "Tkl",
    "TklW",
    "Int",
    "Blocks",
    "Clr",
    "Err",
    "Touches",
    "Carries",
    "Mis",
    "Dis",
    "Recov",
]
for name, cols, mask in [("GK", gk, df.Pos == "GK"), ("outfield", of, df.Pos != "GK")]:
    X = df.loc[mask, cols].fillna(df.loc[mask, cols].median())
    Z = StandardScaler().fit_transform(X)
    k = int(np.argmax(np.cumsum(PCA().fit(Z).explained_variance_ratio_) >= 0.95) + 1)
    print(f"{name}: rows {mask.sum()}, features {len(cols)}, components for 95% variance {k}")
