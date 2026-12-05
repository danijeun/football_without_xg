"""The bootstrap intervals used for every Milestone 4 number."""

import numpy as np
from sklearn.metrics import mean_absolute_error, roc_auc_score

from football_without_xg.evaluate import bootstrap, paired_bootstrap


def test_interval_contains_the_point_value():
    rng = np.random.default_rng(1)
    y = rng.normal(size=500)
    p = y + rng.normal(scale=0.5, size=500)
    lo, hi = bootstrap(mean_absolute_error, y, p, n=300)
    assert lo < mean_absolute_error(y, p) < hi


def test_paired_difference_of_identical_predictions_is_zero():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    p = rng.random(400)
    d, lo, hi = paired_bootstrap(roc_auc_score, y, p, p, n=200)
    assert d == lo == hi == 0


def test_paired_difference_sees_a_better_model():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 600)
    good = y + rng.normal(scale=0.5, size=600)
    bad = rng.random(600)
    d, lo, hi = paired_bootstrap(roc_auc_score, y, good, bad, n=200)
    assert lo > 0 and d > 0.3
