import numpy as np
import pandas as pd

from src.backtest import mape, rolling_backtest
from src.models import MODELS, seasonal_naive


def _seasonal(n=120):
    idx = pd.date_range("2010-01-01", periods=n, freq="MS")
    t = np.arange(n)
    return pd.Series(100 + t + 10 * np.sin(2 * np.pi * t / 12), index=idx, name="toy")


def test_seasonal_naive_repeats_last_year():
    s = _seasonal()
    assert np.allclose(seasonal_naive(s, 12), s.iloc[-12:].values)


def test_all_models_return_horizon_and_positive_values():
    s = _seasonal()
    for fn in MODELS.values():
        out = fn(s, 12)
        assert len(out) == 12 and (out > 0).all()


def test_backtest_beats_naive_on_trending_series():
    bt = rolling_backtest(_seasonal(), MODELS, n_origins=2)
    m = bt.groupby("model").mape.mean()
    assert m["Holt-Winters (ETS)"] < m["Seasonal naive"]


def test_mape():
    assert mape(np.array([100.0]), np.array([90.0])) == 10.0
