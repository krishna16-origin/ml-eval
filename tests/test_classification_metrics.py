import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score,
)

from app.core.metrics.classification_metrics import (
    confusion_matrix_manual,
    accuracy_manual,
    precision_recall_f1_manual,
    roc_auc_manual,
    ManualKFold,
    full_classification_report,
)


@pytest.fixture
def binary_data():
    rng = np.random.RandomState(0)
    y_true = rng.randint(0, 2, size=200)
    y_pred = y_true.copy()
    flip_idx = rng.choice(200, size=40, replace=False)
    y_pred[flip_idx] = 1 - y_pred[flip_idx]
    y_prob = np.clip(y_pred + rng.normal(0, 0.3, size=200), 0, 1)
    return y_true.tolist(), y_pred.tolist(), y_prob.tolist()


@pytest.fixture
def multiclass_data():
    rng = np.random.RandomState(1)
    y_true = rng.randint(0, 4, size=300)
    y_pred = y_true.copy()
    flip_idx = rng.choice(300, size=90, replace=False)
    y_pred[flip_idx] = rng.randint(0, 4, size=90)
    return y_true.tolist(), y_pred.tolist()


def test_confusion_matrix_matches_sklearn(multiclass_data):
    y_true, y_pred = multiclass_data
    labels = sorted(set(y_true) | set(y_pred))
    cm_manual, resolved_labels = confusion_matrix_manual(y_true, y_pred, labels)
    cm_sklearn = confusion_matrix(y_true, y_pred, labels=labels)
    assert resolved_labels == labels
    assert np.array_equal(cm_manual, cm_sklearn)


def test_accuracy_matches_sklearn(binary_data):
    y_true, y_pred, _ = binary_data
    assert accuracy_manual(y_true, y_pred) == pytest.approx(accuracy_score(y_true, y_pred))


@pytest.mark.parametrize("average", ["macro", "weighted"])
def test_precision_recall_f1_match_sklearn_binary(binary_data, average):
    y_true, y_pred, _ = binary_data
    p_manual, r_manual, f1_manual = precision_recall_f1_manual(y_true, y_pred, average=average)
    p_sklearn = precision_score(y_true, y_pred, average=average)
    r_sklearn = recall_score(y_true, y_pred, average=average)
    f1_sklearn = f1_score(y_true, y_pred, average=average)
    assert p_manual == pytest.approx(p_sklearn, abs=1e-9)
    assert r_manual == pytest.approx(r_sklearn, abs=1e-9)
    assert f1_manual == pytest.approx(f1_sklearn, abs=1e-9)


@pytest.mark.parametrize("average", ["macro", "weighted"])
def test_precision_recall_f1_match_sklearn_multiclass(multiclass_data, average):
    y_true, y_pred = multiclass_data
    p_manual, r_manual, f1_manual = precision_recall_f1_manual(y_true, y_pred, average=average)
    p_sklearn = precision_score(y_true, y_pred, average=average)
    r_sklearn = recall_score(y_true, y_pred, average=average)
    f1_sklearn = f1_score(y_true, y_pred, average=average)
    assert p_manual == pytest.approx(p_sklearn, abs=1e-9)
    assert r_manual == pytest.approx(r_sklearn, abs=1e-9)
    assert f1_manual == pytest.approx(f1_sklearn, abs=1e-9)


def test_micro_average_equals_accuracy(multiclass_data):
    y_true, y_pred = multiclass_data
    p, r, f1 = precision_recall_f1_manual(y_true, y_pred, average="micro")
    acc = accuracy_manual(y_true, y_pred)
    assert p == pytest.approx(acc)
    assert r == pytest.approx(acc)
    assert f1 == pytest.approx(acc)
    # and matches sklearn's micro average too
    assert p == pytest.approx(precision_score(y_true, y_pred, average="micro"), abs=1e-9)


def test_roc_auc_matches_sklearn(binary_data):
    y_true, _, y_prob = binary_data
    auc_manual = roc_auc_manual(y_true, y_prob)
    auc_sklearn = roc_auc_score(y_true, y_prob)
    assert auc_manual == pytest.approx(auc_sklearn, abs=1e-9)


def test_manual_kfold_covers_all_indices_without_overlap():
    X = np.arange(53).reshape(-1, 1)  # deliberately not divisible by n_splits
    kfold = ManualKFold(n_splits=5, shuffle=True, random_state=0)

    seen_test_indices = []
    for train_idx, test_idx in kfold.split(X):
        assert len(set(train_idx) & set(test_idx)) == 0
        seen_test_indices.extend(test_idx.tolist())

    assert sorted(seen_test_indices) == list(range(len(X)))


def test_full_classification_report_shape(binary_data):
    y_true, y_pred, y_prob = binary_data
    report = full_classification_report(y_true, y_pred, y_prob=y_prob)
    assert "accuracy" in report
    assert "confusion_matrix" in report
    assert "roc_auc" in report
    assert set(report["per_class"].keys()) == {"0", "1"}
