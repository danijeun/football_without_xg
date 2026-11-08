"""Metrics, written as rows of one long results table."""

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
