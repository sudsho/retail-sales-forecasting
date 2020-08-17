"""Predict using a saved model artifact."""
import argparse
import os
import joblib
import pandas as pd


def predict_prophet(model_path, periods=12):
    m = joblib.load(model_path)
    future = m.make_future_dataframe(periods=periods, freq='W-FRI')
    fcst = m.predict(future)
    return fcst[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods)


def predict_sarima(model_path, periods=12):
    res = joblib.load(model_path)
    fc = res.get_forecast(steps=periods)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.2)
    out = pd.DataFrame({
        'yhat': mean.values,
        'yhat_lower': ci.iloc[:, 0].values,
        'yhat_upper': ci.iloc[:, 1].values,
    }, index=mean.index)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--type', choices=['prophet', 'sarima'], required=True)
    parser.add_argument('--periods', type=int, default=12)
    args = parser.parse_args()
    if args.type == 'prophet':
        out = predict_prophet(args.model, args.periods)
    else:
        out = predict_sarima(args.model, args.periods)
    print(out)
