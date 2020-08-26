import pandas as pd

from src.holidays_us import us_federal_holidays, all_holidays, WALMART_KEY_WEEKS


def test_federal_has_independence_day():
    h = us_federal_holidays([2011])
    names = h['holiday'].str.lower()
    assert names.str.contains('independence').any()


def test_walmart_key_weeks_count():
    # 4 holiday types x 3 years = 12 rows
    assert len(WALMART_KEY_WEEKS) == 12


def test_all_holidays_combines():
    fed = us_federal_holidays([2011])
    full = all_holidays([2011])
    assert len(full) >= len(fed)
