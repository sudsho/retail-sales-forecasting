import os
import pandas as pd

from src.load_data import load_walmart


def test_load_walmart_columns():
    df = load_walmart('data/train.csv')
    assert 'Store' in df.columns
    assert 'Dept' in df.columns
    assert 'Date' in df.columns
    assert 'Weekly_Sales' in df.columns
    assert 'IsHoliday' in df.columns


def test_load_walmart_dates_parsed():
    df = load_walmart('data/train.csv')
    assert pd.api.types.is_datetime64_any_dtype(df['Date'])


def test_load_walmart_nonempty():
    df = load_walmart('data/train.csv')
    assert len(df) > 0
