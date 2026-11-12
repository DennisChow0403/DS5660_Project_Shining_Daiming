"""Word-score calibration, and the detection and calibration metrics used to evaluate scoring."""
import json

import numpy as np

FEATURES = ("ll_per_char", "min_log_conf")


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def fit_logistic(x, y, sample_weight=None, l2=1e-3, iterations=100):
    """Weighted L2-regularized logistic regression by Newton's method. Returns (weights, bias)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, np.float64)
    design = np.hstack([x, np.ones((len(x), 1))])
    beta = np.zeros(design.shape[1])
    penalty = np.r_[np.full(x.shape[1], l2 * w.sum()), 0.0]  # the bias is not regularized
    for _ in range(iterations):
        p = _sigmoid(design @ beta)
        grad = design.T @ (w * (p - y)) + penalty * beta
        hess = design.T @ (design * (w * p * (1 - p))[:, None]) + np.diag(penalty) + 1e-9 * np.eye(len(beta))
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-10:
            break
    return beta[:-1], float(beta[-1])


class LogisticCalibrator:
    """P(attempt is correct) = sigmoid(weights . standardized features + bias); word score = 100 P."""

    def __init__(self, features, weights, bias, mean, std, info=None):
        self.features = tuple(features)
        self.weights = np.asarray(weights, np.float64)
        self.bias = float(bias)
        self.mean = np.asarray(mean, np.float64)
        self.std = np.asarray(std, np.float64)
        self.info = info or {}

    @classmethod
    def fit(cls, rows, correct, features=FEATURES, sample_weight=None, l2=1e-3, info=None):
        """rows: feature dicts (from `core.word_features`); correct: 1 for correct attempts."""
        x = np.array([[r[f] for f in features] for r in rows], np.float64)
        mean, std = x.mean(0), x.std(0) + 1e-9
        weights, bias = fit_logistic((x - mean) / std, correct, sample_weight, l2)
        return cls(features, weights, bias, mean, std, info)

    def prob(self, rows):
        """P(correct) for one feature dict or an array for a list of them."""
        single = isinstance(rows, dict)
        x = np.array([[r[f] for f in self.features] for r in ([rows] if single else rows)], np.float64)
        p = _sigmoid(((x - self.mean) / self.std) @ self.weights + self.bias)
        return float(p[0]) if single else p

    def score(self, features):
        return round(100.0 * self.prob(features), 1)

    def to_dict(self):
        return dict(features=list(self.features), weights=self.weights.tolist(), bias=self.bias,
                    mean=self.mean.tolist(), std=self.std.tolist(), info=self.info)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


def _ranks(x):
    """1-based ranks with ties averaged."""
    order = np.argsort(x, kind="mergesort")
    _, first, counts = np.unique(x[order], return_index=True, return_counts=True)
    ranks = np.empty(len(x))
    ranks[order] = np.repeat(first + (counts + 1) / 2, counts)
    return ranks


def auroc(is_positive, score):
    """Area under the ROC curve (Mann-Whitney); a higher score should mean positive."""
    y = np.asarray(is_positive, bool)
    s = np.asarray(score, np.float64)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((_ranks(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(is_positive, score):
    """Area under the precision-recall curve (step-wise average precision)."""
    y = np.asarray(is_positive, bool)[np.argsort(-np.asarray(score, np.float64), kind="mergesort")]
    if not y.any():
        return float("nan")
    precision = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float(precision[y].mean())


def equal_error_rate(is_positive, score):
    """Error rate where false-positive and false-negative rates are equal (thresholds on score)."""
    y = np.asarray(is_positive, bool)
    s = np.asarray(score, np.float64)
    if y.all() or not y.any():
        return float("nan")
    thresholds = np.unique(s)
    fpr = 1 - np.searchsorted(np.sort(s[~y]), thresholds, side="left") / (~y).sum()  # share of negatives >= t
    fnr = np.searchsorted(np.sort(s[y]), thresholds, side="left") / y.sum()  # share of positives < t
    i = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


def expected_calibration_error(prob, outcome, sample_weight=None, bins=10):
    """Weighted mean |observed rate - mean predicted probability| over equal-width probability bins."""
    p = np.asarray(prob, np.float64)
    y = np.asarray(outcome, np.float64)
    w = np.ones(len(p)) if sample_weight is None else np.asarray(sample_weight, np.float64)
    which = np.clip((p * bins).astype(int), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        m = which == b
        if w[m].sum() > 0:
            error += w[m].sum() * abs(np.average(y[m], weights=w[m]) - np.average(p[m], weights=w[m]))
    return float(error / w.sum())


def brier_score(prob, outcome, sample_weight=None):
    p = np.asarray(prob, np.float64)
    return float(np.average((p - np.asarray(outcome, np.float64)) ** 2, weights=sample_weight))


def precision_recall_f1(is_positive, flagged):
    y = np.asarray(is_positive, bool)
    f = np.asarray(flagged, bool)
    tp = (y & f).sum()
    precision = tp / f.sum() if f.any() else float("nan")
    recall = tp / y.sum() if y.any() else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return dict(precision=float(precision), recall=float(recall), f1=float(f1))
