"""
Classification evaluation metrics.

Teaching goal: every metric is implemented FROM SCRATCH with NumPy first
(so the math is transparent and testable), then cross-checked against
scikit-learn in tests/test_classification_metrics.py. The service layer
uses the manual implementations by default and can fall back to sklearn.

Covers: confusion matrix, accuracy, precision, recall, F1 (binary +
multiclass, with macro/micro/weighted averaging), ROC-AUC (binary), and a
from-scratch K-Fold splitter for cross-validation.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Confusion matrix
# --------------------------------------------------------------------------
def confusion_matrix_manual(y_true, y_pred, labels=None):
    """
    Build a confusion matrix by hand.

    Rows = true class, columns = predicted class, cm[i][j] = number of
    samples with true label labels[i] predicted as labels[j].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if labels is None:
        labels = sorted(set(y_true.tolist()) | set(y_pred.tolist()))

    label_to_idx = {label: i for i, label in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)

    for t, p in zip(y_true, y_pred):
        # Predictions outside the known label set are ignored defensively
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t]][label_to_idx[p]] += 1

    return cm, labels


# --------------------------------------------------------------------------
# Accuracy
# --------------------------------------------------------------------------
def accuracy_manual(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(y_true == y_pred))


# --------------------------------------------------------------------------
# Precision / Recall / F1 (per-class + averaged)
# --------------------------------------------------------------------------
def _per_class_prf(cm: np.ndarray):
    """Given a confusion matrix, return per-class precision, recall, f1, support."""
    n = cm.shape[0]
    precisions = np.zeros(n)
    recalls = np.zeros(n)
    f1s = np.zeros(n)
    support = cm.sum(axis=1)

    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precisions[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recalls[i] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        denom = precisions[i] + recalls[i]
        f1s[i] = (2 * precisions[i] * recalls[i] / denom) if denom > 0 else 0.0

    return precisions, recalls, f1s, support


def precision_recall_f1_manual(y_true, y_pred, labels=None, average: str = "macro"):
    """
    average: "macro" | "micro" | "weighted" | "none"

    - macro: unweighted mean across classes
    - weighted: mean weighted by class support (handles class imbalance)
    - micro: in standard single-label multiclass classification, micro
      precision == micro recall == micro F1 == accuracy, because every
      misclassification is simultaneously one FP for the predicted class
      and one FN for the true class. We compute it that way directly.
    - none: return the raw per-class arrays
    """
    cm, labels = confusion_matrix_manual(y_true, y_pred, labels)
    precisions, recalls, f1s, support = _per_class_prf(cm)

    if average == "none":
        return precisions.tolist(), recalls.tolist(), f1s.tolist(), support.tolist()

    if average == "macro":
        return float(precisions.mean()), float(recalls.mean()), float(f1s.mean())

    if average == "weighted":
        total = support.sum()
        weights = support / total if total > 0 else np.zeros_like(support, dtype=float)
        p = float((precisions * weights).sum())
        r = float((recalls * weights).sum())
        f = float((f1s * weights).sum())
        return p, r, f

    if average == "micro":
        acc = accuracy_manual(y_true, y_pred)
        return acc, acc, acc

    raise ValueError(f"Unknown average mode: {average}")


# --------------------------------------------------------------------------
# ROC-AUC (binary) - rank-based trapezoidal integration
# --------------------------------------------------------------------------
def roc_curve_manual(y_true, y_score):
    """
    Compute the ROC curve (fpr, tpr, thresholds) from scratch for binary
    classification. y_true must be 0/1, y_score is the predicted
    probability/score for the positive class (1).
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    # Sort by descending score; sweep the decision threshold down through
    # every observed score, tracking cumulative true/false positives.
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    scores_sorted = y_score[order]

    P = y_true_sorted.sum()
    N = len(y_true_sorted) - P
    if P == 0 or N == 0:
        raise ValueError("ROC-AUC requires both positive and negative samples in y_true")

    tps = np.cumsum(y_true_sorted)
    fps = np.cumsum(1 - y_true_sorted)

    # Collapse to one point per distinct threshold (keep the last point for ties)
    distinct_idx = np.where(np.diff(scores_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(scores_sorted) - 1]

    tpr = tps[threshold_idx] / P
    fpr = fps[threshold_idx] / N
    thresholds = scores_sorted[threshold_idx]

    # Prepend the (0, 0) origin point
    tpr = np.r_[0.0, tpr]
    fpr = np.r_[0.0, fpr]
    thresholds = np.r_[np.inf, thresholds]

    return fpr, tpr, thresholds


def roc_auc_manual(y_true, y_score) -> float:
    """Area under the ROC curve via the trapezoidal rule."""
    fpr, tpr, _ = roc_curve_manual(y_true, y_score)
    return float(np.trapz(tpr, fpr))


# --------------------------------------------------------------------------
# From-scratch K-Fold splitter (used for cross-validation)
# --------------------------------------------------------------------------
class ManualKFold:
    """
    A from-scratch K-Fold cross-validator, mirroring sklearn's KFold
    interface (`.split(X)` -> yields (train_idx, test_idx)) but implemented
    with plain NumPy so the splitting logic is visible and testable.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X):
        n_samples = len(X)
        indices = np.arange(n_samples)

        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(indices)

        fold_sizes = np.full(self.n_splits, n_samples // self.n_splits, dtype=int)
        fold_sizes[: n_samples % self.n_splits] += 1

        current = 0
        for fold_size in fold_sizes:
            start, stop = current, current + fold_size
            test_idx = indices[start:stop]
            train_idx = np.concatenate([indices[:start], indices[stop:]])
            yield train_idx, test_idx
            current = stop


def cross_validate_classifier(estimator, X, y, cv: int = 5, scoring: str = "accuracy",
                               random_state: int = 42) -> dict:
    """
    Run K-Fold cross-validation for a scikit-learn-compatible classifier
    using our manual KFold splitter and manual scoring functions.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    kfold = ManualKFold(n_splits=cv, shuffle=True, random_state=random_state)

    fold_scores = []
    for train_idx, test_idx in kfold.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)

        if scoring == "accuracy":
            fold_scores.append(accuracy_manual(y_test, y_pred))
        elif scoring in ("precision", "recall", "f1"):
            p, r, f = precision_recall_f1_manual(y_test, y_pred, average="macro")
            fold_scores.append({"precision": p, "recall": r, "f1": f}[scoring])
        else:
            raise ValueError(f"Unsupported scoring: {scoring}")

    fold_scores = np.array(fold_scores, dtype=float)
    return {
        "scoring": scoring,
        "cv_folds": cv,
        "fold_scores": fold_scores.tolist(),
        "mean_score": float(fold_scores.mean()),
        "std_score": float(fold_scores.std()),
    }


def full_classification_report(y_true, y_pred, y_prob=None, labels=None) -> dict:
    """Bundle every classification metric into one response-ready dict."""
    cm, resolved_labels = confusion_matrix_manual(y_true, y_pred, labels)
    precisions, recalls, f1s, support = _per_class_prf(cm)
    acc = accuracy_manual(y_true, y_pred)
    macro_p, macro_r, macro_f1 = precision_recall_f1_manual(y_true, y_pred, labels, "macro")
    weighted_p, weighted_r, weighted_f1 = precision_recall_f1_manual(y_true, y_pred, labels, "weighted")

    report = {
        "labels": resolved_labels,
        "confusion_matrix": cm.tolist(),
        "accuracy": acc,
        "per_class": {
            str(label): {
                "precision": float(precisions[i]),
                "recall": float(recalls[i]),
                "f1": float(f1s[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(resolved_labels)
        },
        "macro_avg": {"precision": macro_p, "recall": macro_r, "f1": macro_f1},
        "weighted_avg": {"precision": weighted_p, "recall": weighted_r, "f1": weighted_f1},
    }

    # ROC-AUC only applies cleanly to binary classification with scores
    if y_prob is not None and len(resolved_labels) == 2:
        try:
            # Positive class = the larger label by convention (e.g. 1 in {0,1})
            pos_label = max(resolved_labels)
            y_true_bin = [1 if t == pos_label else 0 for t in y_true]
            report["roc_auc"] = roc_auc_manual(y_true_bin, y_prob)
        except ValueError:
            report["roc_auc"] = None

    return report
