"""A binary decision tree for numerical and categorical features."""

from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def _best_gini_index(ginis):
    tied = np.isclose(ginis, ginis.max(), rtol=4 * np.finfo(float).eps, atol=0)
    return np.flatnonzero(tied)[0]


def find_best_split(feature_vector, target_vector):
    """Score valid thresholds for 0/1 targets using negative weighted Gini."""
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    order = np.argsort(feature_vector, kind="stable")
    values = feature_vector[order]
    boundaries = np.flatnonzero(values[:-1] < values[1:])

    if boundaries.size == 0:
        return np.array([], dtype=float), np.array([], dtype=float), None, None

    lower = values[boundaries]
    upper = values[boundaries + 1]
    thresholds = lower * 0.5 + upper * 0.5
    thresholds = np.where(thresholds > lower, thresholds, upper)

    left_size = boundaries + 1
    right_size = values.size - left_size
    positive_counts = np.cumsum(target_vector[order] == 1)
    left_positive = positive_counts[boundaries]
    right_positive = positive_counts[-1] - left_positive
    left_impurity = left_positive * (left_size - left_positive) / left_size
    right_impurity = right_positive * (right_size - right_positive) / right_size
    ginis = -2 * (left_impurity + right_impurity) / values.size

    best = _best_gini_index(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Grow a binary tree with one feature type per column or one shared type."""

    def __init__(
            self,
            feature_types,
            max_depth=None,
            min_samples_split=None,
            min_samples_leaf=None,
    ):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_limit(value, default, sample_count):
        if value is None:
            return default
        if isinstance(value, Integral) and value >= default:
            return value
        if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
            return max(default, ceil(value * sample_count))
        raise ValueError(f"Expected an integer >= {default} or a fraction in (0, 1].")

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = int(2 * np.count_nonzero(sub_y) > sub_y.size)
        self.depth_ = max(self.depth_, depth)
        if (
                np.all(sub_y == sub_y[0])
                or (self.max_depth is not None and depth >= self.max_depth)
                or sub_y.size < max(self._min_samples_split, 2 * self._min_samples_leaf)
        ):
            return

        feature_best, gini_best, split_best, rule_best = None, -np.inf, None, None
        for feature, feature_type in enumerate(self._feature_types):

            values = sub_X[:, feature]
            if feature_type == "categorical":
                categories, codes, counts = np.unique(
                    values, return_inverse=True, return_counts=True
                )
                positive_rates = np.bincount(codes, weights=sub_y) / counts
                order = np.argsort(positive_rates, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(order.size)
                feature_vector = ranks[codes]
            else:
                feature_vector = values.astype(float, copy=False)

            thresholds, ginis, threshold, gini = find_best_split(feature_vector, sub_y)
            if threshold is None:
                continue

            if self._min_samples_leaf > 1:
                left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
                valid = (left_sizes >= self._min_samples_leaf) & (
                        sub_y.size - left_sizes >= self._min_samples_leaf
                )
                if not valid.any():
                    continue

                valid_indices = np.flatnonzero(valid)
                best = _best_gini_index(ginis[valid_indices])
                best_index = valid_indices[best]
                threshold, gini = thresholds[best_index], ginis[best_index]

            if gini > gini_best:
                feature_best, gini_best = feature, gini
                split_best = feature_vector < threshold

                if feature_type == "categorical":
                    rule_best = ("categories_split", frozenset(categories[ranks < threshold]))
                else:
                    rule_best = ("threshold", threshold)

        if feature_best is None:
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        rule_name, rule_value = rule_best
        node[rule_name] = rule_value
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        right = ~split_best
        self._fit_node(sub_X[right], sub_y[right], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] == "nonterminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                go_left = value in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        """Fit the tree and return the estimator."""
        X, y = validate_data(self, X, y, dtype=None)
        self._feature_types = (
            (self.feature_types,) * X.shape[1]
            if isinstance(self.feature_types, str)
            else tuple(self.feature_types)
        )
        if len(self._feature_types) != X.shape[1] or any(
                kind not in ("real", "categorical") for kind in self._feature_types
        ):
            raise ValueError("Specify one valid feature type for every column.")
        if self.max_depth is not None and (
                not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be None or a positive integer.")
        self._min_samples_split = self._sample_limit(self.min_samples_split, 2, len(y))
        self._min_samples_leaf = self._sample_limit(self.min_samples_leaf, 1, len(y))

        check_classification_targets(y)
        classes, encoded_y = np.unique(y, return_inverse=True)
        if classes.size > 2:
            raise ValueError("DecisionTree supports at most two classes.")

        self.depth_ = 0
        self._tree = {}
        self._fit_node(X, encoded_y, self._tree)
        self.classes_ = classes
        return self

    def predict(self, X):
        """Return the predicted class for each row."""
        check_is_fitted(self, "classes_")
        X = validate_data(self, X, reset=False, dtype=None)
        predictions = np.fromiter(
            (self._predict_node(row, self._tree) for row in X),
            dtype=np.intp,
            count=X.shape[0],
        )
        return self.classes_[predictions]
