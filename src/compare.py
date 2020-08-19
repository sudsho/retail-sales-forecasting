"""Compare Prophet vs SARIMA on the same store/dept using rolling-origin CV."""
import argparse

import numpy as np
import pandas as pd

from src.load_data import load_walmart
from src.preprocess import filter_store_dept, to_weekly_series, fill_missing, to_prophet_frame
from src.holidays_us import all_holidays
from src.evaluate import rolling_origin_cv
from src import prophet_model
from src import sarima_model


def prophet_predict_fn(holidays):
    def _fn(train_series, horizon):
        df = to_prophet_frame(train_series)
        m, fcst = prophet_model.fit_predict(df, horizon=horizon, holidays=holidays)
        return fcst['yhat'].values[-horizon:]
    return _fn


def sarima_predict_fn(order=(1,1,1), seasonal_order=(1,1,1,52)):
    def _fn(train_series, horizon):
        try:
            res, fcst = sarima_model.fit_predict(train_series, horizon=horizon, order=order, seasonal_order=seasonal_order)
            return fcst['yhat'].values
        except Exception:
            # if sarima fails (e.g. short series), fall back to mean
            return np.repeat(train_series.mean(), horizon)
    return _fn


def compare(store=1, dept=1, horizon=12, n_folds=4, data_path='data/train.csv'):
    df = load_walmart(data_path)
    sub = filter_store_dept(df, store, dept)
    s = fill_missing(to_weekly_series(sub)['Weekly_Sales'])

    years = list(range(s.index[0].year, s.index[-1].year + 3))
    hols = all_holidays(years)

    rows = []
    p = rolling_origin_cv(s, horizon, n_folds, prophet_predict_fn(hols))
    rows.append({'model': 'prophet',
                 'mape_mean': float(np.mean(p['mape'])),
                 'rmse_mean': float(np.mean(p['rmse'])),
                 'mae_mean': float(np.mean(p['mae']))})
    sa = rolling_origin_cv(s, horizon, n_folds, sarima_predict_fn())
    rows.append({'model': 'sarima',
                 'mape_mean': float(np.mean(sa['mape'])),
                 'rmse_mean': float(np.mean(sa['rmse'])),
                 'mae_mean': float(np.mean(sa['mae']))})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--store', type=int, default=1)
    parser.add_argument('--dept', type=int, default=1)
    parser.add_argument('--horizon', type=int, default=12)
    parser.add_argument('--folds', type=int, default=4)
    args = parser.parse_args()
    res = compare(args.store, args.dept, args.horizon, args.folds)
    print(res.to_string(index=False))
