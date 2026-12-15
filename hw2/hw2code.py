from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    order = np.argsort(feature_vector, kind="stable")
    values = feature_vector[order]
    classes = np.unique(target_vector)
    targets = (target_vector[order] == classes[-1]).astype(float)
    different = values[:-1] != values[1:]
    thresholds = (values[:-1][different] + values[1:][different]) / 2

    if thresholds.size == 0:
        return thresholds, np.array([]), None, None

    left_size = np.arange(1, len(values))[different]
    right_size = len(values) - left_size
    left_positive = np.cumsum(targets)[:-1][different]
    right_positive = targets.sum() - left_positive
    left_p = left_positive / left_size
    right_p = right_positive / right_size
    ginis = -(left_size * 2 * left_p * (1 - left_p)
              + right_size * 2 * right_p * (1 - right_p)) / len(values)
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None,
                 min_samples_leaf=None):
        if any(value not in ("real", "categorical") for value in feature_types):
            raise ValueError("There is unknown feature type")
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        node["type"] = "terminal"
        node["class"] = Counter(sub_y).most_common(1)[0][0]
        min_split = 2 if self.min_samples_split is None else self.min_samples_split
        min_leaf = 1 if self.min_samples_leaf is None else self.min_samples_leaf

        if (np.all(sub_y == sub_y[0]) or len(sub_y) < min_split
                or len(sub_y) < 2 * min_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return

        feature_best, threshold_best, gini_best, split_best = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            else:
                counts = Counter(sub_X[:, feature])
                positives = Counter(sub_X[sub_y == self.classes_[-1], feature])
                categories = sorted(counts, key=lambda value: positives[value] / counts[value])
                categories_map = {value: rank for rank, value in enumerate(categories)}
                feature_vector = np.array([categories_map[value] for value in sub_X[:, feature]])

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            left_sizes = np.searchsorted(np.sort(feature_vector), thresholds)
            allowed = (left_sizes >= min_leaf) & (len(sub_y) - left_sizes >= min_leaf)
            if not np.any(allowed):
                continue

            thresholds, ginis = thresholds[allowed], ginis[allowed]
            best = np.argmax(ginis)
            threshold, gini = thresholds[best], ginis[best]
            if gini_best is None or gini > gini_best:
                feature_best, gini_best = feature, gini
                split_best = feature_vector < threshold
                if feature_type == "real":
                    threshold_best = threshold
                else:
                    threshold_best = [value for value in categories
                                      if categories_map[value] < threshold]

        if feature_best is None:
            return

        node.clear()
        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = threshold_best
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]
        child = node["left_child"] if go_left else node["right_child"]
        return self._predict_node(x, child)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must contain the same nonzero number of samples")
        if X.shape[1] != len(self.feature_types):
            raise ValueError("Specify one feature type for every column")
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError("max_depth must be positive")
        if self.min_samples_split is not None and self.min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2")
        if self.min_samples_leaf is not None and self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be positive")
        self.classes_ = np.unique(y)
        if len(self.classes_) > 2:
            raise ValueError("Only binary classification is supported")
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of features")
        return np.array([self._predict_node(x, self._tree) for x in X])
