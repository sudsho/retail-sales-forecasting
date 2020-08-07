import pandas as pd
import numpy as np


def filter_store_dept(df, store, dept):
    sub = df[(df['Store'] == store) & (df['Dept'] == dept)].copy()
    sub = sub.sort_values('Date')
    return sub


def to_weekly_series(df):
    """Return a (date, value) frame indexed by Date, weekly freq."""
    s = df[['Date', 'Weekly_Sales']].set_index('Date')
    s = s.asfreq('W-FRI')  # walmart dates are Fridays
    return s


def fill_missing(s, method='ffill'):
    """Fill any gaps in a weekly series."""
    if method == 'ffill':
        return s.fillna(method='ffill').fillna(method='bfill')
    if method == 'interp':
        return s.interpolate(method='linear').fillna(method='bfill')
    raise ValueError('unknown method: %s' % method)


def to_prophet_frame(s):
    """Prophet expects a frame with columns ds, y."""
    out = s.reset_index()
    out.columns = ['ds', 'y']
    return out
