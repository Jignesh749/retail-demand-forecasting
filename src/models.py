"""Forecasting models. Each takes a training series and horizon h and returns h forecasts."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


def seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
    return np.array([train.iloc[-12 + (i % 12)] for i in range(h)])


def holt_winters(train: pd.Series, h: int) -> np.ndarray:
    m = ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12, damped_trend=True).fit()
    return m.forecast(h).values


def sarima(train: pd.Series, h: int) -> np.ndarray:
    m = SARIMAX(np.log(train), order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    return np.exp(m.forecast(h).values)


def _features(s: pd.Series) -> pd.DataFrame:
    """Lags of at least 12 months, so a single model can forecast 12 months ahead directly."""
    logs = np.log(s)
    X = pd.DataFrame(index=s.index)
    for lag in (12, 13, 14, 24):
        X[f"lag{lag}"] = logs.shift(lag)
    X["roll12_mean"] = logs.shift(12).rolling(12).mean()
    X["yoy_growth_lag12"] = logs.shift(12) - logs.shift(24)
    X["month"] = s.index.month
    return X


def xgboost_lags(train: pd.Series, h: int) -> np.ndarray:
    future_idx = pd.date_range(train.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS")
    full = pd.concat([train, pd.Series(np.nan, index=future_idx)])
    X = _features(full)
    # target: log-ratio vs. same month last year (removes trend + seasonality)
    y = np.log(full) - np.log(full.shift(12))
    mask = X.notna().all(axis=1) & y.notna()
    model = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.9, random_state=0)
    model.fit(X[mask], y[mask])
    growth = model.predict(X.loc[future_idx])
    return np.exp(np.log(full.shift(12).loc[future_idx].values) + growth)


MODELS = {
    "Seasonal naive": seasonal_naive,
    "Holt-Winters (ETS)": holt_winters,
    "SARIMA(1,1,1)(0,1,1)12": sarima,
    "XGBoost (lag features)": xgboost_lags,
}
