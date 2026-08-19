"""Dependency-light fallback forecaster: linear trend + additive seasonal.

This is the offline fallback used when neither Prophet nor statsmodels SARIMA
is installed. It decomposes a weekly series into

    y(t) = a*t + b  (linear trend, least squares)
         + s(t mod period)  (zero-mean seasonal profile)
         + residual

and forecasts by extending the trend and repeating the seasonal profile. It
needs only numpy (always available), so the primary demo runs fully offline on
CPU with no compilation and no downloads.

It is deliberately simple: a seasonal-naive-with-trend baseline, not a
replacement for Prophet/SARIMA. On the bundled Walmart slice it is competitive
because the series is trend + yearly seasonality + holiday spikes.
"""
import numpy as np
import pandas as pd


def _seasonal_profile(resid, period):
    """Average residual per position-in-cycle, made zero-mean."""
    seasonal = np.zeros(period)
    counts = np.zeros(period)
    for i, r in enumerate(resid):
        seasonal[i % period] += r
        counts[i % period] += 1
    seasonal = np.where(counts > 0, seasonal / np.maximum(counts, 1.0), 0.0)
    return seasonal - seasonal.mean()


def forecast(s, horizon=12, period=52):
    """Forecast `horizon` steps ahead.

    Parameters
    ----------
    s : pandas.Series or array-like of observed values (chronological order)
    horizon : int, number of steps to forecast
    period : int, seasonal period in steps (52 for weekly/yearly)

    Returns
    -------
    numpy.ndarray of length `horizon` (the point forecast).
    """
    y = np.asarray(pd.Series(s).dropna(), dtype=float)
    n = len(y)
    if n < 2:
        # degenerate: repeat the last value (or 0 for empty)
        last = y[-1] if n else 0.0
        return np.repeat(last, horizon)

    period = max(1, min(period, n))
    t = np.arange(n, dtype=float)
    slope, intercept = np.polyfit(t, y, 1)
    trend = slope * t + intercept
    seasonal = _seasonal_profile(y - trend, period)

    ft = np.arange(n, n + horizon, dtype=float)
    ftrend = slope * ft + intercept
    fseason = seasonal[(ft.astype(int)) % period]
    return ftrend + fseason


def fit_predict(s, horizon=12, period=52):
    """SARIMA-compatible wrapper.

    Returns (yhat_array, forecast_df) where forecast_df has a `yhat` column
    indexed by the projected future dates when `s` has a DatetimeIndex.
    """
    yhat = forecast(s, horizon=horizon, period=period)
    idx = None
    if isinstance(s, pd.Series) and isinstance(s.index, pd.DatetimeIndex) and len(s) > 1:
        freq = s.index.freq or pd.infer_freq(s.index) or 'W-FRI'
        idx = pd.date_range(s.index[-1], periods=horizon + 1, freq=freq)[1:]
    out = pd.DataFrame({'yhat': yhat}, index=idx)
    return yhat, out
