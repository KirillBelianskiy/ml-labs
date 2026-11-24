import numpy as np
from numpy.typing import ArrayLike


def numeric_matrix(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=float)

    if X.ndim != 2 or min(X.shape) < 1 or not np.isfinite(X).all():
        raise ValueError("Expected a non-empty feature matrix with finite values")

    return X


class ZScoreScaler:

    def fit(self, X):
        X = numeric_matrix(X)
        constant = X.min(axis=0) == X.max(axis=0)
        self.center_ = np.where(constant, X[0], X.mean(axis=0))
        std = X.std(axis=0)
        self.scale_ = np.where(constant | (std == 0), 1.0, std)

        return self

    def transform(self, X):
        X = numeric_matrix(X)
        self._check_width(X)
        return (X - self.center_) / self.scale_

    def _check_width(self, X):
        if not hasattr(self, "center_"):
            raise RuntimeError("Call fit first")

        if X.shape[1] != len(self.center_):
            raise ValueError("The number of columns differs from the fitted data")

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, X):
        X = numeric_matrix(X)
        self._check_width(X)
        return X * self.scale_ + self.center_


class MinMaxScaler(ZScoreScaler):
    def fit(self, X):
        X = numeric_matrix(X)
        self.center_ = X.min(axis=0)
        span = X.max(axis=0) - self.center_
        self.scale_ = np.where(span > 0, span, 1.0)

        return self
