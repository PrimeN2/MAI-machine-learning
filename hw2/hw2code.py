from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y


def _split_scores(feature_vector, target_vector, min_samples_leaf):
    feature_vector = np.asarray(feature_vector, dtype=float)
    order = np.argsort(feature_vector, kind="stable")
    values = feature_vector[order]
    n = len(values)
    left_sizes = np.flatnonzero(values[1:] != values[:-1]) + 1
    right_sizes = n - left_sizes
    allowed = (left_sizes >= min_samples_leaf) & (right_sizes >= min_samples_leaf)
    left_sizes, right_sizes = left_sizes[allowed], right_sizes[allowed]

    positive = np.cumsum(np.asarray(target_vector)[order], dtype=np.int64)
    left_positive = positive[left_sizes - 1]
    right_positive = positive[-1] - left_positive if n else left_positive
    # Q = -(|L| * H(L) + |R| * H(R)) / n, где H = 2 * p * (1 - p).
    ginis = (-2 / max(n, 1)) * (
        left_positive * ((left_sizes - left_positive) / left_sizes)
        + right_positive * ((right_sizes - right_positive) / right_sizes)
    )

    lower, upper = values[left_sizes - 1], values[left_sizes]
    thresholds = lower / 2 + upper / 2
    # Для соседних float порог может округлиться к нижнему значению.
    thresholds = np.where(thresholds > lower, thresholds, upper)
    return thresholds, ginis


def _first_maximum(scores):
    # Считаем равными значения, различающиеся только округлением float.
    tolerance = 8 * np.finfo(float).eps
    return np.flatnonzero(np.isclose(scores, scores.max(), rtol=tolerance, atol=0))[0]


def find_best_split(feature_vector, target_vector):
    """Вернуть пороги, значения Джини и наименьший из лучших порогов.

    Для бинарных меток критерий равен взвешенной нечистоте дочерних узлов
    со знаком минус. Левая ветвь получает значения строго меньше порога.
    Для константного или пустого признака лучший порог и оценка равны None.
    """
    target = np.asarray(target_vector)
    positive = target != target[0] if target.size else target
    thresholds, ginis = _split_scores(feature_vector, positive, min_samples_leaf=1)
    if not thresholds.size:
        return thresholds, ginis, None, None

    best = _first_maximum(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


def _sample_limit(value, n_samples, minimum, name):
    if value is None:
        return minimum
    if isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum:
        return value
    if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
        return max(minimum, ceil(value * n_samples))
    raise ValueError(f"{name} must be an integer >= {minimum} or a fraction in (0, 1]")


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Бинарное дерево с вещественными и категориальными признаками."""

    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n_samples = len(sub_y)
        n_positive = np.count_nonzero(sub_y)
        leaf_class = self.classes_[int(n_positive > n_samples - n_positive)]
        if (
            n_positive in (0, n_samples)
            or n_samples < self._min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            node.update({"type": "terminal", "class": leaf_class})
            return

        best_gini = -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "categorical":
                categories, codes = np.unique(column, return_inverse=True)
                counts = np.bincount(codes)
                positive = np.bincount(codes, weights=sub_y)
                order = np.argsort(positive / counts, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                values = ranks[codes]
            else:
                values = column.astype(float, copy=False)

            thresholds, ginis = _split_scores(values, sub_y, self._min_samples_leaf)
            if not ginis.size:
                continue
            best = _first_maximum(ginis)
            if ginis[best] <= best_gini:
                continue

            best_gini = ginis[best]
            threshold = thresholds[best]
            split = values < threshold
            rule = {"feature_split": feature}
            if feature_type == "categorical":
                rule["categories_split"] = frozenset(categories[ranks < threshold])
            else:
                rule["threshold"] = threshold

        if best_gini == -np.inf:
            node.update({"type": "terminal", "class": leaf_class})
            return

        left_child, right_child = {}, {}
        node.update(rule, type="nonterminal", left_child=left_child, right_child=right_child)
        self._fit_node(sub_X[split], sub_y[split], left_child, depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], right_child, depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                go_left = float(value) < node["threshold"]
            else:
                go_left = value in node["categories_split"]
            node = node["left_child" if go_left else "right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=None)
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("Specify a type for each feature")
        if any(kind not in ("real", "categorical") for kind in self.feature_types):
            raise ValueError("There is unknown feature type")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral)
            or isinstance(self.max_depth, bool)
            or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if self.classes_.size > 2:
            raise ValueError("DecisionTree supports only binary classification")
        self.n_features_in_ = X.shape[1]
        self._min_samples_leaf = _sample_limit(self.min_samples_leaf, len(y), 1, "min_samples_leaf")
        self._min_samples_split = max(
            2 * self._min_samples_leaf,
            _sample_limit(self.min_samples_split, len(y), 2, "min_samples_split"),
        )
        self._tree = {}
        self._fit_node(X, encoded_y, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of features")
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)

    def get_depth(self):
        check_is_fitted(self, "classes_")

        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))

        return depth(self._tree)
