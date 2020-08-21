"""SARIMA wrapper using statsmodels."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

# statsmodels emits a lot of convergence warnings for retail series; silence the worst.
warnings.filterwarnings('ignore', message='Maximum Likelihood optimization failed')
warnings.filterwarnings('ignore', message='Non-stationary starting autoregressive parameters')
warnings.filterwarnings('ignore', message='Non-invertible starting MA parameters')


def fit_predict(s, horizon=12, order=(1,1,1), seasonal_order=(1,1,1,52)):
    """s is a pandas Series indexed by date.

    Returns (model_results, forecast_df) where forecast_df has columns
    yhat, yhat_lower, yhat_upper.
    """
    y = s.dropna().astype(float)
    model = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    fc = res.get_forecast(steps=horizon)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.2)  # 80% CI
    out = pd.DataFrame({
        'yhat': mean.values,
        'yhat_lower': ci.iloc[:, 0].values,
        'yhat_upper': ci.iloc[:, 1].values,
    }, index=mean.index)
    return res, out
