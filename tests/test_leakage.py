"""No output column may ever be a feature of an output target."""

import pytest

from football_without_xg.dataset import load, prep
from football_without_xg.features import OUTPUT, LeakageError, assert_no_leakage, basic_features
from football_without_xg.modeling import output, xg

from .conftest import needs_data


def test_guard_rejects_goal_columns():
    with pytest.raises(LeakageError, match="G/Sh"):
        assert_no_leakage(["Sh", "SoT", "G/Sh"])


def test_guard_accepts_clean_features():
    assert_no_leakage(["Sh", "SoT", "Crs", "Fld"])


def test_xg_without_goals_set_is_clean():
    assert_no_leakage(xg.BASE)


@needs_data
def test_task_c_features_have_no_output_columns():
    train, test = prep(load("s2425")), prep(load("v25"))
    basic = basic_features(train, test, load("v36").columns)
    feats = output.features(basic, prep(load("v36")))
    assert feats, "task C ended up with no features"
    assert not set(feats) & OUTPUT
