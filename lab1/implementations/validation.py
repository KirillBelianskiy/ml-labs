from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

from .linear_regression import LinearRegression
from .scaling import numeric_matrix


def kfold_indices(
    n: int,
    k: int = 5,
    shuffle: bool = True,
    random_state: int = 42
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if (
        not isinstance(k, (int, np.integer))
        or not isinstance(n, (int, np.integer))
        or not 2 <= k <= n
    ):
        raise ValueError("Require 2 <= k <= n")

    order = np.arange(n)
    if shuffle:
        np.random.RandomState(random_state).shuffle(order)

    for hold in np.array_split(order, k):
        mask = np.ones(n, dtype=bool)
        mask[hold] = False

        yield np.flatnonzero(mask), np.sort(hold)


def loo_indices(n: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("Leave-one-out requires at least two samples")

    rows = np.arange(n)
    for i in rows:
        yield rows[rows != i], rows[i : i + 1]


def brute_loo(X, y):
    X, y = numeric_matrix(X), np.asarray(y, dtype=float)
    predictions = np.empty(len(X))

    for train_i, val_i in loo_indices(len(X)):
        predictions[val_i] = LinearRegression().fit(X[train_i], y[train_i]).predict(X[val_i])

    return predictions


def press_loo(X, y):
    X, y = numeric_matrix(X), np.asarray(y, dtype=float)

    if len(X) < 2:
        raise ValueError("Leave-one-out requires at least two samples")

    if y.shape != (len(X),) or not np.isfinite(y).all():
        raise ValueError("PRESS requires a finite one-dimensional y with length len(X)")

    design = np.column_stack((np.ones(len(X)), X - X.mean(0)))
    u, singular, _ = np.linalg.svd(design, full_matrices=False)
    tolerance = singular[0] * max(design.shape) * np.finfo(float).eps
    basis = u[:, singular > tolerance]
    fitted = basis @ (basis.T @ y)
    residuals = y - fitted
    leverage = np.square(basis).sum(axis=1)
    denominator = 1 - leverage
    safe = denominator > 1e-8
    predictions = np.empty(len(X))
    predictions[safe] = y[safe] - residuals[safe] / denominator[safe]
    rows = np.arange(len(X))

    for i in rows[~safe]:
        train_mask = rows != i
        model = LinearRegression().fit(X[train_mask], y[train_mask])
        predictions[i] = model.predict(X[[i]])[0]

    return predictions, int((~safe).sum())


def evaluate_cv(
    features: pd.DataFrame,
    target: pd.Series,
    development: np.ndarray,
    complete_rows: pd.Series,
    pipeline_factory: Callable[[int], Pipeline],
    seeds: tuple[int, ...],
    use_partial: bool,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, np.ndarray]:
    predictions = np.full((len(seeds), len(development)), np.nan)
    fold_rows = []

    for repeat, seed in enumerate(seeds):

        split = KFold(n_splits, shuffle=True, random_state=seed).split(development)
        for fold, (train_positions, valid_positions) in enumerate(split, 1):
            train_idx = development[train_positions]
            valid_idx = development[valid_positions]

            if not use_partial:
                train_idx = train_idx[complete_rows.iloc[train_idx].to_numpy()]

            if not (not np.intersect1d(train_idx, valid_idx).size):
                raise ValueError("The data or numerical result failed validation.")

            estimator = pipeline_factory(len(train_idx)).fit(
                features.iloc[train_idx], target.iloc[train_idx]
            )

            forecast = estimator.predict(features.iloc[valid_idx])
            predictions[repeat, valid_positions] = forecast
            full = complete_rows.iloc[valid_idx].to_numpy()
            observed = target.iloc[valid_idx].to_numpy()
            fold_rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "n": len(valid_idx),
                    "n complete": full.sum(),
                    "train MSE": mean_squared_error(
                        target.iloc[train_idx],
                        estimator.predict(features.iloc[train_idx]),
                    ),
                    "MSE complete": mean_squared_error(observed[full], forecast[full]),
                    "MSE all": mean_squared_error(observed, forecast),
                    "feature count": estimator[-1].coef_.size,
                }
            )
    if not (np.isfinite(predictions).all()):
        raise ValueError("Features or predictions contain non-finite values.")

    return pd.DataFrame(fold_rows), predictions


def summarize_oof(
    predictions: np.ndarray,
    actual: np.ndarray,
    full: np.ndarray,
    fold_metrics: pd.DataFrame,
) -> pd.Series:
    squared_error = (actual[None, :] - predictions) ** 2

    return pd.Series(
        {
            "Complete cases": squared_error[:, full].mean(),
            "Incomplete cases": squared_error[:, ~full].mean(),
            "All cases": squared_error.mean(),
            "Fold SD (complete cases)": fold_metrics["MSE complete"].std(),
        }
    )
