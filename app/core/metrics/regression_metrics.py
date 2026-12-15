"""
Regression evaluation metrics, implemented from scratch with NumPy.

Covers: MAE, MSE, RMSE, R-squared, and a residual analysis bundle
(residuals array + summary stats) used to drive the frontend's residual
plot later.
"""
from __future__ import annotations

import numpy as np


def mae_manual(y_true, y_pred) -> float:
    """Mean Absolute Error: average magnitude of errors, same units as y."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mse_manual(y_true, y_pred) -> float:
    """Mean Squared Error: penalizes large errors more than small ones."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse_manual(y_true, y_pred) -> float:
    """Root Mean Squared Error: MSE back in the original units of y."""
    return float(np.sqrt(mse_manual(y_true, y_pred)))


def r2_manual(y_true, y_pred) -> float:
    """
    R^2 (coefficient of determination): fraction of variance in y_true
    explained by the predictions.
        R^2 = 1 - (SS_res / SS_tot)
    where SS_res = sum((y_true - y_pred)^2)   [residual sum of squares]
          SS_tot = sum((y_true - mean(y_true))^2)  [total sum of squares]
    R^2 = 1 means perfect predictions; R^2 = 0 means no better than
    predicting the mean; it can go negative for a model worse than that.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1 - ss_res / ss_tot)


def residual_analysis(y_true, y_pred) -> dict:
    """Residuals (y_true - y_pred) plus summary stats for diagnostics/plots."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred

    return {
        "residuals": residuals.tolist(),
        "mean_residual": float(residuals.mean()),
        "std_residual": float(residuals.std()),
        "min_residual": float(residuals.min()),
        "max_residual": float(residuals.max()),
        "median_residual": float(np.median(residuals)),
    }


def full_regression_report(y_true, y_pred) -> dict:
    """Bundle every regression metric into one response-ready dict."""
    return {
        "mae": mae_manual(y_true, y_pred),
        "mse": mse_manual(y_true, y_pred),
        "rmse": rmse_manual(y_true, y_pred),
        "r2": r2_manual(y_true, y_pred),
        "residual_analysis": residual_analysis(y_true, y_pred),
        "n_samples": int(len(np.asarray(y_true))),
    }
