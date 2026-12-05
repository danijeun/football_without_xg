"""The same column name must mean the same statistic in every file."""

import pandas as pd

from football_without_xg.config import DATASETS
from football_without_xg.dataset import harmonize, load

from .conftest import needs_data


def test_harmonize_moves_misc_fouls_drawn():
    df = pd.DataFrame({"Fld": [1, 0], "Fld_stats_misc": [14, 9]})
    out = harmonize(df)
    assert list(out["Fld"]) == [14, 9]
    assert list(out["Fld_sca"]) == [1, 0]


def test_harmonize_leaves_reduced_files_alone():
    df = pd.DataFrame({"Fld": [14, 9]})
    assert harmonize(df).equals(df)


@needs_data
def test_fouls_drawn_rate_is_similar_in_every_file():
    """All fouls drawn run near one per 90 minutes; shot creating fouls run near 0.1."""
    for name in DATASETS:
        df = load(name)
        df = df[df["Min"] >= 450]
        rate = (df["Fld"] / df["90s"]).median()
        assert 0.6 < rate < 1.3, f"{name}: Fld per 90 median {rate:.2f}"
