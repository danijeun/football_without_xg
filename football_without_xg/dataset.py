"""Loading and preparing the player tables."""

import pandas as pd

from football_without_xg.config import DATA_RAW, DATASETS, MIN_MINUTES


def load(name: str) -> pd.DataFrame:
    """Load one raw file by its short name: s2425, v25 or v36."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}, expected one of {sorted(DATASETS)}")
    path = DATA_RAW / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `make data` first.")
    return pd.read_csv(path, low_memory=False)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    """Outfield players with at least MIN_MINUTES, plus a clean league column."""
    df = df[(df["Min"] >= MIN_MINUTES) & (df["Pos"] != "GK")].copy()
    df["league"] = df["Comp"].str.split(" ", n=1).str[1]
    return df
