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
    return harmonize(pd.read_csv(path, low_memory=False))


def harmonize(df: pd.DataFrame) -> pd.DataFrame:
    """Give every file the same meaning for the same column name.

    In the 267 column files, plain `Fld` comes from the shot creation table (fouls drawn that
    led to a shot, about 1 per season) and all fouls drawn are in `Fld_stats_misc` (about 14).
    The 102 column files keep only the second one, under the plain name. Use that meaning
    everywhere, and keep the old column as `Fld_sca`.
    """
    if "Fld_stats_misc" in df.columns:
        df = df.copy()
        df["Fld_sca"] = df["Fld"]
        df["Fld"] = df["Fld_stats_misc"]
    return df


def prep(df: pd.DataFrame) -> pd.DataFrame:
    """Outfield players with at least MIN_MINUTES, plus a clean league column."""
    df = df[(df["Min"] >= MIN_MINUTES) & (df["Pos"] != "GK")].copy()
    df["league"] = df["Comp"].str.split(" ", n=1).str[1]
    return df
