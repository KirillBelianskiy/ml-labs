import numpy as np
from numpy.typing import ArrayLike


def paired_targets(y_true, y_pred):
    actual, predicted = (np.asarray(v, dtype=float) for v in (y_true, y_pred))

    if actual.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError(
            "Expected two non-empty one-dimensional arrays of equal length"
        )

    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("Metrics require finite values")

    return actual, predicted


def mse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    actual, predicted = paired_targets(y_true, y_pred)
    return float(np.mean(np.square(actual - predicted)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    actual, predicted = paired_targets(y_true, y_pred)
    return float(np.mean(np.abs(actual - predicted)))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    actual, predicted = paired_targets(y_true, y_pred)
    if len(actual) < 2:
        return np.nan
    rss = np.square(actual - predicted).sum()
    tss = np.square(actual - actual.mean()).sum()
    return float(1 - rss / tss) if tss > 0 else float(rss == 0)


def mape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    actual, predicted = paired_targets(y_true, y_pred)
    denominator = np.maximum(np.abs(actual), np.finfo(float).eps)
    return float(np.mean(np.abs(actual - predicted) / denominator))
