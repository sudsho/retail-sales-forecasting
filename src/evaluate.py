"""Forecast metrics + rolling-origin cross validation."""
import numpy as np


def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return float('nan')
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rolling_origin_cv(series, horizon, n_folds, predict_fn):
    """Rolling-origin (expanding window) cross validation.

    series: pandas Series of observed values
    horizon: forecast horizon in steps
    n_folds: number of folds
    predict_fn: callable(train_series, horizon) -> array-like of length horizon

    Returns dict of metric -> list of per-fold values.
    """
    n = len(series)
    if n_folds < 1:
        raise ValueError('n_folds must be >= 1')
    if n < horizon * 4:
        raise ValueError('series too short (n={}, horizon={})'.format(n, horizon))
    # leave at least 50% of the series for the smallest training window
    min_train = max(int(n * 0.5), horizon * 3)
    if min_train >= n - horizon:
        min_train = n - horizon - 1
    starts = np.linspace(min_train, n - horizon, n_folds).astype(int)
    out = {'mape': [], 'rmse': [], 'mae': []}
    for cut in starts:
        train = series.iloc[:cut]
        test = series.iloc[cut:cut + horizon]
        pred = predict_fn(train, horizon)
        out['mape'].append(mape(test.values, pred))
        out['rmse'].append(rmse(test.values, pred))
        out['mae'].append(mae(test.values, pred))
    return out
