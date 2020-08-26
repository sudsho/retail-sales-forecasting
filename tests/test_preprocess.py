import pandas as pd
import numpy as np

from src.preprocess import filter_store_dept, to_weekly_series, fill_missing, to_prophet_frame


def _toy_df():
    return pd.DataFrame({
        'Store': [1, 1, 1, 2, 2],
        'Dept': [1, 1, 7, 1, 7],
        'Date': pd.to_datetime(['2010-02-05', '2010-02-12', '2010-02-05', '2010-02-05', '2010-02-12']),
        'Weekly_Sales': [10.0, 20.0, 5.0, 99.0, 88.0],
        'IsHoliday': [False, True, False, False, True],
    })


def test_filter_store_dept():
    df = _toy_df()
    sub = filter_store_dept(df, 1, 1)
    assert len(sub) == 2
    assert (sub['Store'] == 1).all()
    assert (sub['Dept'] == 1).all()


def test_to_weekly_series_friday_freq():
    df = _toy_df()
    sub = filter_store_dept(df, 1, 1)
    s = to_weekly_series(sub)
    assert str(s.index.freqstr).startswith('W-FRI')


def test_fill_missing_ffill():
    s = pd.Series([1.0, np.nan, np.nan, 4.0],
                  index=pd.date_range('2020-01-03', periods=4, freq='W-FRI'))
    out = fill_missing(s, method='ffill')
    assert not out.isna().any()
    assert out.iloc[1] == 1.0  # forward-fill


def test_fill_missing_interp():
    s = pd.Series([1.0, np.nan, 3.0],
                  index=pd.date_range('2020-01-03', periods=3, freq='W-FRI'))
    out = fill_missing(s, method='interp')
    assert out.iloc[1] == 2.0


def test_to_prophet_frame_columns():
    s = pd.Series([1.0, 2.0],
                  index=pd.date_range('2020-01-03', periods=2, freq='W-FRI'))
    out = to_prophet_frame(s)
    assert list(out.columns) == ['ds', 'y']
