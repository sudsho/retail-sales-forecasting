"""US holidays for prophet, plus the four walmart-specific markdown weeks.

The `holidays` package is optional. It is only needed for the Prophet path
(federal-holiday regressors). The offline baseline forecaster does not use it,
so we guard the import and fail loudly only if someone actually asks for the
federal holidays without the package installed.
"""
import pandas as pd

try:
    import holidays
    HAS_HOLIDAYS = True
except ImportError:  # pragma: no cover - optional dependency
    holidays = None
    HAS_HOLIDAYS = False


def us_federal_holidays(years):
    """Return a DataFrame in prophet's expected format for US federal holidays."""
    if not HAS_HOLIDAYS:
        raise ImportError(
            "the 'holidays' package is required for federal-holiday regressors; "
            "install it with `pip install holidays` (not needed for the offline smoke)"
        )
    h = holidays.UnitedStates(years=years)
    rows = []
    for d, name in sorted(h.items()):
        rows.append({'holiday': name, 'ds': pd.Timestamp(d), 'lower_window': 0, 'upper_window': 1})
    return pd.DataFrame(rows)


WALMART_KEY_WEEKS = pd.DataFrame({
    'holiday': ['SuperBowl']*3 + ['LaborDay']*3 + ['Thanksgiving']*3 + ['Christmas']*3,
    'ds': pd.to_datetime([
        '2010-02-12', '2011-02-11', '2012-02-10',
        '2010-09-10', '2011-09-09', '2012-09-07',
        '2010-11-26', '2011-11-25', '2012-11-23',
        '2010-12-31', '2011-12-30', '2012-12-28',
    ]),
    'lower_window': 0,
    'upper_window': 1,
})


def all_holidays(years):
    fed = us_federal_holidays(years)
    return pd.concat([fed, WALMART_KEY_WEEKS], ignore_index=True)
