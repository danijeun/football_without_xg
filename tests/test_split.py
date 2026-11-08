"""Population and per 90 rules."""

import pandas as pd

from football_without_xg.config import MIN_MINUTES
from football_without_xg.dataset import load, prep
from football_without_xg.features import per90

from .conftest import needs_data


def frame():
    return pd.DataFrame(
        {
            "Min": [100, 450, 900, 2000],
            "90s": [1.1, 5.0, 10.0, 0.0],
            "Pos": ["FW", "GK", "MF,FW", "DF"],
            "Comp": ["eng Premier League", "es La Liga", "it Serie A", "de Bundesliga"],
            "Sh": [2, 0, 20, 5],
            "SoT%": [50.0, None, 40.0, 20.0],
        }
    )


def test_prep_keeps_outfield_players_with_enough_minutes():
    out = prep(frame())
    assert (out["Min"] >= MIN_MINUTES).all()
    assert not (out["Pos"] == "GK").any()
    assert list(out["league"]) == ["Serie A", "Bundesliga"]


def test_per90_divides_counts_and_keeps_rates():
    out = per90(frame(), ["Sh", "SoT%"])
    assert out.loc[2, "Sh"] == 2.0
    assert out.loc[2, "SoT%"] == 40.0
    assert out.isna().sum().sum() == 0


@needs_data
def test_seasons_do_not_overlap():
    """The test season must be one the models never saw."""
    train, test = load("s2425"), load("v36")
    assert train["Min"].max() > 0 and test["Min"].max() > 0
    assert not train.equals(test)
    assert set(load("v36").columns) < set(load("v25").columns), "v36 should be the reduced file"
