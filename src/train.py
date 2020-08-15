"""Training entry point. Picks model based on config and fits + saves a forecast."""
import argparse
import os

import joblib
import pandas as pd

from src import config as cfg_loader
from src.load_data import load_walmart
from src.preprocess import filter_store_dept, to_weekly_series, fill_missing, to_prophet_frame
from src.holidays_us import all_holidays
from src import prophet_model
from src import sarima_model


def run(config_path='configs/default.yaml', out_dir='models'):
    cfg = cfg_loader.load(config_path)
    df = load_walmart(cfg['data']['path'])
    sub = filter_store_dept(df, cfg['data']['store'], cfg['data']['dept'])
    s = fill_missing(to_weekly_series(sub)['Weekly_Sales'])

    horizon = cfg['model']['horizon']
    os.makedirs(out_dir, exist_ok=True)

    if cfg['model']['type'] == 'prophet':
        years = list(range(s.index[0].year, s.index[-1].year + 3))
        hols = all_holidays(years)
        prop_df = to_prophet_frame(s)
        m, fcst = prophet_model.fit_predict(
            prop_df,
            horizon=horizon,
            seasonality_mode=cfg['model']['seasonality_mode'],
            holidays=hols,
        )
        fcst.to_csv(os.path.join(out_dir, 'prophet_forecast.csv'), index=False)
        joblib.dump(m, os.path.join(out_dir, 'prophet.pkl'))
    elif cfg['model']['type'] == 'sarima':
        order = tuple(cfg['sarima']['order'])
        s_order = tuple(cfg['sarima']['seasonal_order'])
        res, fcst = sarima_model.fit_predict(s, horizon=horizon, order=order, seasonal_order=s_order)
        fcst.to_csv(os.path.join(out_dir, 'sarima_forecast.csv'))
        joblib.dump(res, os.path.join(out_dir, 'sarima.pkl'))
    else:
        raise ValueError('unknown model type %s' % cfg['model']['type'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--out', default='models')
    args = parser.parse_args()
    run(args.config, args.out)
