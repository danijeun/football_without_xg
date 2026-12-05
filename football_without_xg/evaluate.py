"""Metrics, written as rows of one long results table."""

import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error, mean_poisson_deviance, r2_score


def row(task, model, features, **metrics):
    """One results row per metric: task, model, features, metric, value."""
    return [
        {"task": task, "model": model, "features": features, "metric": k, "value": round(float(v), 4)}
        for k, v in metrics.items()
    ]


def regression(task, model, features, y_true, y_pred):
    return row(task, model, features, r2=r2_score(y_true, y_pred), mae=mean_absolute_error(y_true, y_pred))


def counts(task, model, features, y_true, y_pred):
    return row(
        task,
        model,
        features,
        mae=mean_absolute_error(y_true, y_pred),
        r2=r2_score(y_true, y_pred),
        poisson_deviance=mean_poisson_deviance(y_true, y_pred),
    )


def classification(task, model, features, y_true, y_pred):
    return row(task, model, features, macro_f1=f1_score(y_true, y_pred, average="macro"))


def bootstrap(metric, y_true, y_pred, n=1000, seed=0):
    """95% percentile interval of a metric over resamples of the test rows."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        try:
            stats.append(metric(y_true[i], y_pred[i]))
        except ValueError:  # a resample with one class only
            continue
    return np.percentile(stats, [2.5, 97.5])


def paired_bootstrap(metric, y_true, pred_a, pred_b, n=1000, seed=0):
    """Metric of a minus metric of b on the same resampled rows: point value and 95% interval."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        try:
            diffs.append(metric(y_true[i], pred_a[i]) - metric(y_true[i], pred_b[i]))
        except ValueError:
            continue
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return metric(y_true, pred_a) - metric(y_true, pred_b), lo, hi
