import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.core.metrics.regression_metrics import (
    mae_manual, mse_manual, rmse_manual, r2_manual,
    residual_analysis, full_regression_report,
)


@pytest.fixture
def regression_data():
    rng = np.random.RandomState(42)
    y_true = rng.uniform(0, 100, size=150)
    y_pred = y_true + rng.normal(0, 5, size=150)
    return y_true.tolist(), y_pred.tolist()


def test_mae_matches_sklearn(regression_data):
    y_true, y_pred = regression_data
    assert mae_manual(y_true, y_pred) == pytest.approx(mean_absolute_error(y_true, y_pred))


def test_mse_matches_sklearn(regression_data):
    y_true, y_pred = regression_data
    assert mse_manual(y_true, y_pred) == pytest.approx(mean_squared_error(y_true, y_pred))


def test_rmse_matches_sklearn(regression_data):
    y_true, y_pred = regression_data
    expected = mean_squared_error(y_true, y_pred) ** 0.5
    assert rmse_manual(y_true, y_pred) == pytest.approx(expected)


def test_r2_matches_sklearn(regression_data):
    y_true, y_pred = regression_data
    assert r2_manual(y_true, y_pred) == pytest.approx(r2_score(y_true, y_pred))


def test_r2_perfect_predictions_is_one():
    y_true = [1.0, 2.0, 3.0, 4.0]
    assert r2_manual(y_true, y_true) == pytest.approx(1.0)


def test_residual_analysis_matches_manual_arithmetic(regression_data):
    y_true, y_pred = regression_data
    result = residual_analysis(y_true, y_pred)
    expected_residuals = np.asarray(y_true) - np.asarray(y_pred)
    assert np.allclose(result["residuals"], expected_residuals)
    assert result["mean_residual"] == pytest.approx(float(expected_residuals.mean()))
    assert result["std_residual"] == pytest.approx(float(expected_residuals.std()))


def test_full_regression_report_shape(regression_data):
    y_true, y_pred = regression_data
    report = full_regression_report(y_true, y_pred)
    for key in ("mae", "mse", "rmse", "r2", "residual_analysis", "n_samples"):
        assert key in report
    assert report["n_samples"] == len(y_true)
