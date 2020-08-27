import math
import numpy as np
import pandas as pd
import pytest

from src.evaluate import mape, rmse, mae, rolling_origin_cv


def test_mape_basic():
    y = [100, 200, 300]
    p = [110, 190, 330]
    # |10/100|+|10/200|+|30/300| = 0.10+0.05+0.10 = 0.25, mean = 0.25/3, *100
    assert math.isclose(mape(y, p), 100.0 * 0.25 / 3.0, rel_tol=1e-6)


def test_mape_handles_zero_actual():
    y = [0, 100, 0]
    p = [10, 110, 5]
    # only the second pair contributes
    assert math.isclose(mape(y, p), 10.0, rel_tol=1e-6)


def test_mape_all_zero():
    assert math.isnan(mape([0, 0], [1, 1]))


def test_rmse_zero_when_perfect():
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0


def test_mae_simple():
    assert mae([1, 2, 3], [2, 2, 4]) == pytest.approx(2.0 / 3.0)


def test_rolling_origin_cv_short_series_raises():
    s = pd.Series(range(10), index=pd.date_range('2020-01-03', periods=10, freq='W-FRI'))
    with pytest.raises(ValueError):
        rolling_origin_cv(s, horizon=12, n_folds=3, predict_fn=lambda t, h: [0]*h)


def test_rolling_origin_cv_runs():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(100, 5, size=104), index=pd.date_range('2018-01-05', periods=104, freq='W-FRI'))

    def naive(train, h):
        return np.repeat(train.iloc[-1], h)

    out = rolling_origin_cv(s, horizon=4, n_folds=3, predict_fn=naive)
    assert set(out.keys()) == {'mape', 'rmse', 'mae'}
    assert len(out['mape']) == 3
