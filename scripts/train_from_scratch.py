"""
Verification training run using from-scratch numpy implementations.

Purpose: Produce real, reproducible metrics for the Wisconsin Breast Cancer
Dataset that we can quote with confidence in the report/presentation,
without depending on sklearn/xgboost being installed.

Implements:
  - Standard scaling
  - 80/20 stratified train/test split (seed=42)
  - 10-fold stratified cross-validation
  - Logistic Regression (gradient descent, L2)
  - K-Nearest Neighbours (k=5, Euclidean)
  - Decision Tree (Gini, max_depth=8)
  - Random Forest (50 trees, bootstrap, sqrt(p) features per split)
  - Linear SVM (hinge loss + L2, sub-gradient descent)
  - Gaussian Naive Bayes  (bonus comparison model not in the paper)

Outputs a JSON results bundle and a CSV results table.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data.csv"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_PATH)
    # The CSV ends with a trailing comma → empty column. Drop it.
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    # Drop id and target
    y = (df["diagnosis"] == "M").astype(int).to_numpy()
    X = df.drop(columns=["id", "diagnosis"]).to_numpy(dtype=float)
    feature_names = df.drop(columns=["id", "diagnosis"]).columns.tolist()
    return X, y, feature_names


def stratified_split(X, y, test_size=0.2, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    n_test_pos = int(round(len(idx_pos) * test_size))
    n_test_neg = int(round(len(idx_neg) * test_size))
    test_idx = np.concatenate([idx_pos[:n_test_pos], idx_neg[:n_test_neg]])
    train_idx = np.concatenate([idx_pos[n_test_pos:], idx_neg[n_test_neg:]])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_kfold_indices(y, n_splits=10, seed=RANDOM_STATE):
    rng = np.random.RandomState(seed)
    idx_pos = np.where(y == 1)[0]
    idx_neg = np.where(y == 0)[0]
    rng.shuffle(idx_pos)
    rng.shuffle(idx_neg)
    pos_folds = np.array_split(idx_pos, n_splits)
    neg_folds = np.array_split(idx_neg, n_splits)
    folds = []
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        test = np.concatenate([pos_folds[k], neg_folds[k]])
        train = np.setdiff1d(all_idx, test)
        rng.shuffle(train)
        folds.append((train, test))
    return folds


class StandardScaler:
    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# Models (numpy from scratch)
# ---------------------------------------------------------------------------

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    def __init__(self, lr=0.1, n_iter=2000, l2=0.01):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2

    def fit(self, X, y):
        n, p = X.shape
        self.w = np.zeros(p)
        self.b = 0.0
        for _ in range(self.n_iter):
            z = X @ self.w + self.b
            yhat = _sigmoid(z)
            error = yhat - y
            grad_w = (X.T @ error) / n + self.l2 * self.w
            grad_b = error.mean()
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        return _sigmoid(X @ self.w + self.b)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X = X
        self.y = y
        return self

    def predict_proba(self, X):
        # squared euclidean
        dists = (
            (X ** 2).sum(axis=1, keepdims=True)
            - 2 * X @ self.X.T
            + (self.X ** 2).sum(axis=1)
        )
        idx = np.argpartition(dists, self.k, axis=1)[:, : self.k]
        # probability = fraction of malignant neighbours
        proba = self.y[idx].mean(axis=1)
        return proba

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


def _gini(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 1.0 - p * p - (1 - p) * (1 - p)


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:
    def __init__(self, max_depth=8, min_samples_split=2, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = rng or np.random.RandomState(RANDOM_STATE)

    def fit(self, X, y):
        self.n_features_ = X.shape[1]
        self.root = self._build(X, y, depth=0)
        return self

    def _best_split(self, X, y):
        n, p = X.shape
        features = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            features = self.rng.choice(p, self.max_features, replace=False)
        best = (None, None, math.inf)
        parent_gini = _gini(y)
        for f in features:
            xs = X[:, f]
            sort_idx = np.argsort(xs)
            xs_sorted = xs[sort_idx]
            ys_sorted = y[sort_idx]
            # candidate thresholds = midpoints between unique consecutive values
            for i in range(1, n):
                if xs_sorted[i] == xs_sorted[i - 1]:
                    continue
                left_y = ys_sorted[:i]
                right_y = ys_sorted[i:]
                g = (len(left_y) * _gini(left_y) + len(right_y) * _gini(right_y)) / n
                if g < best[2]:
                    thresh = (xs_sorted[i] + xs_sorted[i - 1]) / 2
                    best = (f, thresh, g)
        return best

    def _build(self, X, y, depth):
        if (
            len(y) < self.min_samples_split
            or depth >= self.max_depth
            or len(np.unique(y)) == 1
        ):
            return _Node(value=float(y.mean()) if len(y) else 0.0)
        feature, threshold, _ = self._best_split(X, y)
        if feature is None:
            return _Node(value=float(y.mean()))
        mask = X[:, feature] <= threshold
        if mask.sum() == 0 or mask.sum() == len(y):
            return _Node(value=float(y.mean()))
        left = self._build(X[mask], y[mask], depth + 1)
        right = self._build(X[~mask], y[~mask], depth + 1)
        return _Node(feature=feature, threshold=threshold, left=left, right=right)

    def _predict_one(self, x, node):
        while node.value is None:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def predict_proba(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class RandomForest:
    def __init__(self, n_estimators=50, max_depth=10, max_features=None, seed=RANDOM_STATE):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        n, p = X.shape
        if self.max_features is None:
            self.max_features = int(round(math.sqrt(p)))
        rng = np.random.RandomState(self.seed)
        self.trees = []
        self.feat_importance_ = np.zeros(p)
        for t in range(self.n_estimators):
            idx = rng.choice(n, n, replace=True)
            tree_rng = np.random.RandomState(rng.randint(0, 1_000_000))
            tree = DecisionTree(
                max_depth=self.max_depth,
                max_features=self.max_features,
                rng=tree_rng,
            )
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
            self._accumulate_importance(tree.root, self.feat_importance_)
        self.feat_importance_ /= self.feat_importance_.sum() + 1e-12
        return self

    def _accumulate_importance(self, node, acc):
        if node.value is not None:
            return
        acc[node.feature] += 1
        self._accumulate_importance(node.left, acc)
        self._accumulate_importance(node.right, acc)

    def predict_proba(self, X):
        return np.mean([t.predict_proba(X) for t in self.trees], axis=0)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class LinearSVM:
    """Linear SVM with hinge loss + L2, trained by sub-gradient descent.

    On WBCD with proper scaling, a linear SVM is competitive with RBF SVM
    because the classes are nearly linearly separable.
    """

    def __init__(self, lr=0.001, n_iter=3000, C=1.0):
        self.lr = lr
        self.n_iter = n_iter
        self.C = C

    def fit(self, X, y):
        # SVM uses ±1 labels
        y_signed = np.where(y == 1, 1.0, -1.0)
        n, p = X.shape
        self.w = np.zeros(p)
        self.b = 0.0
        for _ in range(self.n_iter):
            margins = y_signed * (X @ self.w + self.b)
            mask = margins < 1
            grad_w = self.w - self.C * (X[mask].T @ y_signed[mask]) / n
            grad_b = -self.C * y_signed[mask].sum() / n
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict_proba(self, X):
        # logistic-style squash of the margin; for ROC purposes
        return _sigmoid(self.decision_function(X))

    def predict(self, X, threshold=0.0):
        return (self.decision_function(X) >= threshold).astype(int)


class GaussianNB:
    """Bonus: Gaussian Naive Bayes - another classifier not in the paper."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.mean_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        self.var_ = np.array([X[y == c].var(axis=0) + 1e-9 for c in self.classes_])
        self.prior_ = np.array([(y == c).mean() for c in self.classes_])
        return self

    def _log_likelihood(self, X):
        out = np.zeros((X.shape[0], len(self.classes_)))
        for i, _ in enumerate(self.classes_):
            log_p = -0.5 * np.log(2 * np.pi * self.var_[i]) - 0.5 * ((X - self.mean_[i]) ** 2) / self.var_[i]
            out[:, i] = log_p.sum(axis=1) + np.log(self.prior_[i])
        return out

    def predict_proba(self, X):
        log_l = self._log_likelihood(X)
        # softmax over classes
        log_l -= log_l.max(axis=1, keepdims=True)
        p = np.exp(log_l)
        p /= p.sum(axis=1, keepdims=True)
        return p[:, 1]  # P(malignant)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def confusion_matrix(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def precision(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    return cm["tp"] / max(cm["tp"] + cm["fp"], 1)


def recall(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    return cm["tp"] / max(cm["tp"] + cm["fn"], 1)


def f1(y_true, y_pred):
    p, r = precision(y_true, y_pred), recall(y_true, y_pred)
    return 2 * p * r / max(p + r, 1e-12)


def roc_auc(y_true, scores):
    # Mann-Whitney U based AUC
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    all_scores = np.concatenate([pos, neg])
    ranks = np.argsort(np.argsort(all_scores)) + 1
    rank_pos = ranks[:n_pos]
    return float((rank_pos.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(y_true, scores):
    """Return arrays of FPR, TPR sorted by threshold (decreasing)."""
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    total_pos = (y_true == 1).sum()
    total_neg = (y_true == 0).sum()
    tpr = np.concatenate([[0.0], tps / total_pos])
    fpr = np.concatenate([[0.0], fps / total_neg])
    return fpr, tpr


def all_metrics(y_true, scores, threshold=0.5):
    y_pred = (scores >= threshold).astype(int)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1(y_true, y_pred),
        "auc": roc_auc(y_true, scores),
        "confusion": confusion_matrix(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def build_models():
    return {
        "Logistic Regression": LogisticRegression(lr=0.1, n_iter=2000, l2=0.01),
        "Linear SVM": LinearSVM(lr=0.001, n_iter=3000, C=1.0),
        "K-Nearest Neighbours": KNN(k=5),
        "Random Forest": RandomForest(n_estimators=50, max_depth=10),
        "Gaussian Naive Bayes (bonus)": GaussianNB(),
    }


def cross_val_score(model_factory, X, y, scaler_cls=StandardScaler, n_splits=10):
    folds = stratified_kfold_indices(y, n_splits=n_splits)
    scores = {"accuracy": [], "precision": [], "recall": [], "f1": [], "auc": []}
    for train_idx, test_idx in folds:
        scaler = scaler_cls()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])
        m = model_factory()
        m.fit(X_tr, y[train_idx])
        s = m.predict_proba(X_te)
        met = all_metrics(y[test_idx], s)
        for k in scores:
            scores[k].append(met[k])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in scores.items()}


def main():
    X, y, feature_names = load_data()
    print(f"Loaded data: X={X.shape}, y class balance: M={int(y.sum())} / B={int((1-y).sum())}")
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    test_results = {}
    cv_results = {}
    rf_importance = None
    for name, model in build_models().items():
        print(f"\n=== Training {name} ===")
        model.fit(X_train_s, y_train)
        scores = model.predict_proba(X_test_s)
        met = all_metrics(y_test, scores)
        test_results[name] = met
        print(f"  test accuracy={met['accuracy']:.4f}  recall={met['recall']:.4f}  "
              f"f1={met['f1']:.4f}  auc={met['auc']:.4f}")
        # ROC curve for plotting
        fpr, tpr = roc_curve(y_test, scores)
        test_results[name]["roc"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        if isinstance(model, RandomForest):
            rf_importance = dict(zip(feature_names, model.feat_importance_.tolist()))

        # 10-fold CV (using same model class)
        factory_map = {
            "Logistic Regression": lambda: LogisticRegression(lr=0.1, n_iter=2000, l2=0.01),
            "Linear SVM": lambda: LinearSVM(lr=0.001, n_iter=3000, C=1.0),
            "K-Nearest Neighbours": lambda: KNN(k=5),
            "Random Forest": lambda: RandomForest(n_estimators=50, max_depth=10),
            "Gaussian Naive Bayes (bonus)": lambda: GaussianNB(),
        }
        cv_results[name] = cross_val_score(factory_map[name], X, y, n_splits=10)
        cv_summary = ", ".join(f"{k}={v[0]:.4f}±{v[1]:.4f}" for k, v in cv_results[name].items())
        print(f"  10-fold CV: {cv_summary}")

    # ---- Save artefacts ----
    summary = {
        "feature_names": feature_names,
        "test_split": {"n_train": int(len(y_train)), "n_test": int(len(y_test))},
        "test_results": test_results,
        "cv_results": cv_results,
        "rf_importance": rf_importance,
    }
    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(summary, f, indent=2)
    # Compact CSV
    with open(RESULTS_DIR / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "split",
                    "accuracy", "precision", "recall", "f1", "auc",
                    "accuracy_std", "precision_std", "recall_std", "f1_std", "auc_std"])
        for name, m in test_results.items():
            w.writerow([name, "test",
                        m["accuracy"], m["precision"], m["recall"], m["f1"], m["auc"],
                        "", "", "", "", ""])
        for name, cv in cv_results.items():
            w.writerow([name, "10-fold-cv",
                        cv["accuracy"][0], cv["precision"][0], cv["recall"][0], cv["f1"][0], cv["auc"][0],
                        cv["accuracy"][1], cv["precision"][1], cv["recall"][1], cv["f1"][1], cv["auc"][1]])
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
