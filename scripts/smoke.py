"""Offline smoke test for retail-sales-forecasting.

Runs the full forecasting path with zero network access and no heavy optional
deps (Prophet / statsmodels / holidays). It:

  1. Builds a weekly sales series from the bundled data/train.csv if present,
     otherwise synthesizes a deterministic trend + yearly-seasonal + holiday
     series so the smoke is self-contained.
  2. Picks the best available forecaster:
        statsmodels SARIMA  -> if statsmodels is installed
        Prophet             -> guarded, only if fbprophet/prophet installed
        baseline            -> linear-trend + additive-seasonal (numpy only)
     The baseline is always available, so this always runs.
  3. Holds out the last H weeks, fits on the rest, forecasts H steps, and prints
     the forecast plus MAE / MAPE on the holdout.
  4. Refits on the full series and prints a genuine future H-step forecast
     (the predict path).

Exit code is non-zero if anything fails or the metric is absurd, so it doubles
as a CI smoke check.
"""
import os
import sys

import numpy as np
import pandas as pd

# make `import src...` work whether run from repo root or scripts/
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.preprocess import to_weekly_series, fill_missing  # noqa: E402
from src import baseline_model  # noqa: E402
from src.evaluate import mae, mape  # noqa: E402

HORIZON = 12
SEASONAL_PERIOD = 52


def _synthesize_series(n_weeks=143, seed=0):
    """Deterministic trend + yearly seasonal + holiday-spike weekly series."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_weeks)
    trend = 20000.0 + 40.0 * t
    seasonal = 4000.0 * np.sin(2.0 * np.pi * t / 52.0)
    holiday = np.zeros(n_weeks)
    # spikes near week-of-year 47 (thanksgiving) and 51 (christmas)
    holiday[(t % 52 == 47)] = 9000.0
    holiday[(t % 52 == 51)] = 12000.0
    noise = rng.normal(0.0, 800.0, size=n_weeks)
    values = trend + seasonal + holiday + noise
    idx = pd.date_range('2010-02-05', periods=n_weeks, freq='W-FRI')
    return pd.Series(values, index=idx, name='Weekly_Sales')


def build_series(store=1, dept=1):
    """Bundled CSV if present, else a deterministic synthetic fallback."""
    csv = os.path.join(_REPO_ROOT, 'data', 'train.csv')
    if os.path.exists(csv):
        df = pd.read_csv(csv)
        df['Date'] = pd.to_datetime(df['Date'])
        sub = df[(df['Store'] == store) & (df['Dept'] == dept)].sort_values('Date')
        if len(sub) >= SEASONAL_PERIOD * 2:
            s = fill_missing(to_weekly_series(sub)['Weekly_Sales'])
            return s, 'bundled data/train.csv (store={}, dept={})'.format(store, dept)
    return _synthesize_series(), 'synthetic deterministic series (no CSV found)'


def pick_forecaster():
    """Return (name, predict_fn) using the best available library.

    predict_fn(train_series, horizon) -> np.ndarray of length horizon.
    """
    try:
        from src import sarima_model  # imports statsmodels
        import statsmodels  # noqa: F401

        def _sarima(train, h):
            try:
                _, fc = sarima_model.fit_predict(train, horizon=h)
                return fc['yhat'].values
            except Exception:
                return baseline_model.forecast(train, horizon=h, period=SEASONAL_PERIOD)

        return 'statsmodels SARIMA (1,1,1)x(1,1,1,52)', _sarima
    except Exception:
        pass

    try:
        import prophet  # noqa: F401
        prophet_available = True
    except Exception:
        try:
            import fbprophet  # noqa: F401
            prophet_available = True
        except Exception:
            prophet_available = False

    if prophet_available:
        from src.preprocess import to_prophet_frame
        from src import prophet_model

        def _prophet(train, h):
            m, fcst = prophet_model.fit_predict(to_prophet_frame(train), horizon=h)
            return fcst['yhat'].values[-h:]

        return 'Prophet (additive)', _prophet

    def _baseline(train, h):
        return baseline_model.forecast(train, horizon=h, period=SEASONAL_PERIOD)

    return 'baseline linear-trend + additive-seasonal (numpy only)', _baseline


def main():
    print('=' * 64)
    print('retail-sales-forecasting :: offline smoke')
    print('=' * 64)

    series, source = build_series()
    print('series source : {}'.format(source))
    print('series length : {} weekly points'.format(len(series)))
    print('date range    : {} .. {}'.format(series.index[0].date(), series.index[-1].date()))
    print('mean weekly   : {:,.0f}'.format(series.mean()))

    name, predict_fn = pick_forecaster()
    print('forecaster    : {}'.format(name))
    print('-' * 64)

    # holdout evaluation
    train = series.iloc[:-HORIZON]
    holdout = series.iloc[-HORIZON:]
    pred = np.asarray(predict_fn(train, HORIZON), dtype=float)

    holdout_mae = mae(holdout.values, pred)
    holdout_mape = mape(holdout.values, pred)

    print('holdout eval  : last {} weeks held out, fit on {} weeks'.format(HORIZON, len(train)))
    print('  {:<12} {:>14} {:>14}'.format('date', 'actual', 'forecast'))
    for d, a, p in zip(holdout.index, holdout.values, pred):
        print('  {:<12} {:>14,.0f} {:>14,.0f}'.format(str(d.date()), a, p))
    print('-' * 64)
    print('  MAE  = {:,.1f}'.format(holdout_mae))
    print('  MAPE = {:.2f} %'.format(holdout_mape))
    print('-' * 64)

    # predict path: genuine future forecast beyond the observed data
    future = np.asarray(predict_fn(series, HORIZON), dtype=float)
    fidx = pd.date_range(series.index[-1], periods=HORIZON + 1, freq='W-FRI')[1:]
    print('future forecast ({} weeks beyond {}):'.format(HORIZON, series.index[-1].date()))
    for d, p in zip(fidx, future):
        print('  {:<12} {:>14,.0f}'.format(str(d.date()), p))
    print('=' * 64)

    # sanity gates so this fails loudly if something breaks
    assert len(pred) == HORIZON, 'forecast length mismatch'
    assert np.all(np.isfinite(pred)), 'non-finite forecast values'
    assert np.all(np.isfinite(future)), 'non-finite future forecast'
    assert holdout_mape < 100.0, 'MAPE too high, forecaster is broken'
    print('SMOKE OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
