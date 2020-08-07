"""Prophet model wrapper.

NOTE: pystan/fbprophet install is a pain. On windows i had to use conda:
    conda install -c conda-forge fbprophet=0.7.1
On linux/mac pip should work but takes a few minutes to compile pystan.
"""
from fbprophet import Prophet


def build_model(seasonality_mode='additive', holidays=None):
    m = Prophet(
        seasonality_mode=seasonality_mode,
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        holidays=holidays,
    )
    return m


def fit_predict(df, horizon=12, seasonality_mode='additive', holidays=None):
    """df has columns ds, y. Returns forecast frame."""
    m = build_model(seasonality_mode=seasonality_mode, holidays=holidays)
    m.fit(df)
    future = m.make_future_dataframe(periods=horizon, freq='W-FRI')
    fcst = m.predict(future)
    return m, fcst
