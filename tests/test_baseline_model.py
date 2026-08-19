import numpy as np
import pandas as pd

from src.baseline_model import forecast, fit_predict


def test_forecast_length():
    s = pd.Series(np.arange(60, dtype=float),
                  index=pd.date_range('2018-01-05', periods=60, freq='W-FRI'))
    out = forecast(s, horizon=8, period=52)
    assert len(out) == 8
    assert np.all(np.isfinite(out))


def test_forecast_tracks_linear_trend():
    # pure linear series -> forecast should continue the line closely
    n = 80
    s = pd.Series(100.0 + 3.0 * np.arange(n),
                  index=pd.date_range('2018-01-05', periods=n, freq='W-FRI'))
    out = forecast(s, horizon=4, period=52)
    expected = 100.0 + 3.0 * np.arange(n, n + 4)
    assert np.allclose(out, expected, rtol=1e-6)


def test_forecast_recovers_seasonality():
    # trend + strong seasonal signal -> next-cycle forecast should be seasonal
    t = np.arange(104)
    y = 500.0 + 2.0 * t + 50.0 * np.sin(2 * np.pi * t / 52.0)
    s = pd.Series(y, index=pd.date_range('2017-01-06', periods=104, freq='W-FRI'))
    out = forecast(s, horizon=52, period=52)
    # forecast should not collapse to a flat line
    assert out.std() > 10.0


def test_fit_predict_returns_indexed_frame():
    s = pd.Series(np.arange(60, dtype=float),
                  index=pd.date_range('2018-01-05', periods=60, freq='W-FRI'))
    yhat, df = fit_predict(s, horizon=6)
    assert len(yhat) == 6
    assert list(df.columns) == ['yhat']
    assert len(df) == 6
    assert isinstance(df.index, pd.DatetimeIndex)


def test_forecast_short_series_degenerate():
    s = pd.Series([42.0])
    out = forecast(s, horizon=3)
    assert len(out) == 3
    assert np.allclose(out, 42.0)
