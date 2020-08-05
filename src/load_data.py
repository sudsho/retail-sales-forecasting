import os
import pandas as pd


DEFAULT_PATH = os.path.join('data', 'train.csv')


def load_walmart(path=DEFAULT_PATH):
    """Load the Walmart-style weekly sales CSV.

    Columns: Store, Dept, Date, Weekly_Sales, IsHoliday
    """
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'])
    return df
