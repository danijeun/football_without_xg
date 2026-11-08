"""Rerunning the baselines must give the committed results/metrics.csv."""

import pandas as pd
import pytest

from football_without_xg.config import RESULTS
from football_without_xg.dataset import load, prep
from football_without_xg.features import basic_features
from football_without_xg.modeling import output, position, xg

from .conftest import needs_data


@needs_data
def test_baselines_match_committed_results():
    v36_columns = set(load("v36").columns)
    train, test = prep(load("s2425")), prep(load("v25"))
    rows = xg.run(train, test, v36_columns)
    rows += position.run(train, test, v36_columns)
    rows += output.run(train, prep(load("v36")), basic_features(train, test, v36_columns))

    key = ["task", "model", "features", "metric"]
    fresh = pd.DataFrame(rows).set_index(key)["value"]
    committed = pd.read_csv(RESULTS / "metrics.csv").set_index(key)["value"]
    assert sorted(fresh.index) == sorted(committed.index)
    assert fresh.loc[committed.index].values == pytest.approx(committed.values, abs=1e-3)
