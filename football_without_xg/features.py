"""Feature sets and the leakage guard."""

import pandas as pd

# fmt: off
# Columns that are already rates or percentages. They are not divided by 90s.
RATES = {
    "SoT%", "Sh/90", "SoT/90", "G/Sh", "G/SoT", "Cmp%", "Tkl%", "Succ%", "Tkld%", "Won%",
    "npxG/Sh", "Dist", "+/-90", "xG+/-90", "SCA90", "GCA90", "PPM", "On-Off",
}

# Goalkeeper only columns.
GK = {
    "GA", "GA90", "SoTA", "Saves", "Save%", "CS", "CS%", "PKA", "PKsv", "PKm", "W", "D", "L",
    "PSxG", "PSxG/SoT", "PSxG+/-", "/90", "Thr", "Launch%", "AvgLen", "Opp", "Stp", "Stp%",
    "#OPA", "#OPA/90", "AvgDist", "Att (GK)",
}

# Identity and playing time columns. Not features of how a player plays.
SKIP = {
    "Rk", "Born", "Age", "MP", "Starts", "Min", "90s", "Min%", "Mn/MP", "Mn/Start", "Mn/Sub",
    "Compl", "Subs", "unSub",
}

# Output columns: goals, assists and anything computed from them, plus team results while
# the player is on the pitch. None of these may be a feature when the target is an output.
OUTPUT = {
    "Gls", "Ast", "G+A", "G-PK", "PK", "G+A-PK", "G/Sh", "G/SoT", "onG", "onGA", "+/-",
    "+/-90", "On-Off", "PPM", "OG", "W", "D", "L",
}
# fmt: on


class LeakageError(ValueError):
    """A feature set contains the target or a column computed from it."""


def assert_no_leakage(features, forbidden=OUTPUT):
    """Raise LeakageError if any feature is on the forbidden list."""
    leaked = sorted(set(features) & set(forbidden))
    if leaked:
        raise LeakageError(f"features built from the target: {leaked}")


def per90(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Counts become per 90 rates. Rates and percentages stay as they are."""
    counts = [c for c in cols if c not in RATES]
    rates = [c for c in cols if c in RATES]
    return df[counts].div(df["90s"], axis=0).join(df[rates]).fillna(0)


def numeric_features(train: pd.DataFrame, test: pd.DataFrame) -> list[str]:
    """Numeric outfield columns present in both seasons, without repeats or identity columns."""
    return [
        c
        for c in train.columns
        if c in test.columns
        and "_stats_" not in c
        and c not in SKIP
        and c not in GK
        and pd.api.types.is_numeric_dtype(train[c])
    ]


def basic_features(train: pd.DataFrame, test: pd.DataFrame, basic_columns) -> list[str]:
    """The subset of numeric features that still exists after the January 2026 cut."""
    basic_columns = set(basic_columns)
    return [c for c in numeric_features(train, test) if c in basic_columns]
