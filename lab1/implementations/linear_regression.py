import numpy as np
from scipy.linalg import solve

from .metrics import mse
from .scaling import numeric_matrix


class LinearRegression:

    def __init__(
        self,
        method="analytic",
        learning_rate=None,
        max_iter=500,
        tol=1e-8,
        random_state=42,
        fit_intercept=True,
        batch_size=64,
        penalty=None,
        alpha=0.0,
        l1_ratio=0.5,
        p=1.5,
    ):
        if method not in {"analytic", "gd", "sgd"}:
            raise ValueError("Supported methods are analytic, gd, and sgd")

        if penalty not in {None, "l1", "l2", "elasticnet", "lp"}:
            raise ValueError("Unknown penalty")

        if not np.isfinite(alpha) or alpha < 0 or not 0 <= l1_ratio <= 1:
            raise ValueError("Require alpha >= 0 and 0 <= l1_ratio <= 1")

        if not np.isfinite(p) or p < 1:
            raise ValueError("Require a finite p >= 1")

        if (
            not isinstance(max_iter, (int, np.integer))
            or not isinstance(batch_size, (int, np.integer))
            or max_iter < 1
            or batch_size < 1
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError("Check max_iter, batch_size, and tol")

        if learning_rate is not None and (
            not np.isfinite(learning_rate) or learning_rate <= 0
        ):
            raise ValueError("The step size must be positive and finite")

        self.method, self.learning_rate, self.max_iter = method, learning_rate, max_iter
        self.tol, self.random_state, self.fit_intercept = tol, random_state, fit_intercept
        self.batch_size, self.p = batch_size, p
        self.l1 = alpha if penalty == "l1" or (penalty == "lp" and p == 1) else 0.0
        self.l2 = alpha if penalty == "l2" or (penalty == "lp" and p == 2) else 0.0
        self.lp = alpha if penalty == "lp" and p not in (1, 2) else 0.0
        if penalty == "elasticnet":
            self.l1, self.l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)

    def _loss(self, X, y, w):
        value = mse(y, X @ w) + self.l1 * np.abs(w).sum() + self.l2 * (w @ w)

        if self.lp:
            value += self.lp * np.power(np.abs(w), self.p).sum()

        return float(value)

    def _gradient(self, X, y, w):
        return 2 * (X.T @ (X @ w - y) / len(X) + self.l2 * w)

    def _prox(self, proposal, step):
        if self.l1:
            return np.sign(proposal) * np.maximum(np.abs(proposal) - step * self.l1, 0)

        if self.lp:
            magnitude = np.abs(proposal)
            lower, upper = np.zeros_like(magnitude), magnitude.copy()

            for _ in range(40):
                middle = (lower + upper) / 2
                left_side = middle + step * self.lp * self.p * middle ** (self.p - 1)
                root_is_higher = left_side < magnitude
                lower = np.where(root_is_higher, middle, lower)
                upper = np.where(root_is_higher, upper, middle)

            return np.sign(proposal) * (lower + upper) / 2
        return proposal

    def fit(self, X, y):
        X = numeric_matrix(X)
        y = np.asarray(y, dtype=float)
        if y.shape != (len(X),) or not np.isfinite(y).all():
            raise ValueError(
                "The target must be a finite one-dimensional array with length len(X)"
            )

        x_mean = X.mean(axis=0) if self.fit_intercept else np.zeros(X.shape[1])
        y_mean = y.mean() if self.fit_intercept else 0.0
        X, y = X - x_mean, y - y_mean
        w = np.zeros(X.shape[1])
        self.converged_ = False
        self.status_ = "Iteration limit reached"
        self.loss_history_ = [self._loss(X, y, w)]

        if self.method == "analytic":
            if self.l1 or self.lp:
                raise ValueError("Use an iterative solver for this penalty")
            if self.l2:
                gram = X.T @ X / len(X) + self.l2 * np.eye(X.shape[1])
                w = solve(gram, X.T @ y / len(X), assume_a="pos")
            else:
                w = np.linalg.lstsq(X, y, rcond=None)[0]
            self.loss_history_.append(self._loss(X, y, w))
            self.converged_, self.status_ = True, "Analytical solution"
        else:
            rng = np.random.default_rng(self.random_state)
            step = self.learning_rate
            if self.method == "gd" or step is None:
                gram = X.T @ X / len(X)
            if self.method == "gd":
                rhs = X.T @ y / len(X)
                target_energy = y @ y / len(y)

                def full_gradient(v):
                    return 2 * (gram @ v - rhs + self.l2 * v)

                def full_loss(v):
                    value = max(0.0, target_energy + v @ (gram @ v - 2 * rhs))
                    value += self.l1 * np.abs(v).sum() + self.l2 * (v @ v)
                    if self.lp:
                        value += self.lp * (np.abs(v) ** self.p).sum()
                    return value

            if step is None:
                lipschitz = 2 * (np.linalg.eigvalsh(gram)[-1] + self.l2)
                step = 1 / max(lipschitz, 1e-12)
                if self.method == "sgd":
                    step *= 0.5
            momentum_point = w.copy()
            momentum = 1.0
            for epoch in range(self.max_iter):
                if self.method == "gd":
                    candidate = self._prox(
                        momentum_point - step * full_gradient(momentum_point), step
                    )
                    accelerated = bool(self.l1 or self.lp)
                    if (
                        accelerated
                        and np.max(np.abs(candidate)) < 1e100
                        and full_loss(candidate) > self.loss_history_[-1]
                    ):
                        momentum = 1.0
                        candidate = self._prox(w - step * full_gradient(w), step)
                    new_momentum = (
                        (1 + np.sqrt(1 + 4 * momentum**2)) / 2 if accelerated else 1.0
                    )
                    momentum_point = candidate + (momentum - 1) / new_momentum * (
                        candidate - w
                    )
                    momentum = new_momentum
                else:
                    order = rng.permutation(len(X))
                    eta = step / np.sqrt(1 + epoch / 10)
                    candidate = w.copy()
                    for start in range(0, len(X), self.batch_size):
                        idx = order[start : start + self.batch_size]
                        candidate = self._prox(
                            candidate - eta * self._gradient(X[idx], y[idx], candidate),
                            eta,
                        )
                        if (
                            not np.isfinite(candidate).all()
                            or np.max(np.abs(candidate)) > 1e100
                        ):
                            break
                if (
                    not np.isfinite(candidate).all()
                    or np.max(np.abs(candidate)) > 1e100
                ):
                    self.status_ = "Diverged"
                    break
                current_loss = (
                    full_loss(candidate)
                    if self.method == "gd"
                    else self._loss(X, y, candidate)
                )
                self.loss_history_.append(current_loss)
                if current_loss > self.loss_history_[0] * 1e6 + 1:
                    self.status_ = "Diverged"
                    break
                update = np.linalg.norm(candidate - w)
                w = candidate
                if self.method == "gd" and update <= self.tol * (1 + np.linalg.norm(w)):
                    self.converged_, self.status_ = (
                        True,
                        "Coefficient change below tolerance",
                    )
                    break

        self.coef_ = w
        self.intercept_ = float(y_mean - x_mean @ w)
        self.n_iter_ = len(self.loss_history_) - 1

        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit first")

        X = numeric_matrix(X)
        if X.shape[1] != len(self.coef_):
            raise ValueError("The number of features differs from the fitted data")

        return self.intercept_ + X @ self.coef_
