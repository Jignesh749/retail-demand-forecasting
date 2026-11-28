"""Rolling-origin evaluation: refit at several cut-off dates and forecast the next 12 months."""
import numpy as np
import pandas as pd


def mape(actual, pred):
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def mase(actual, pred, train, m=12):
    scale = np.mean(np.abs(train.values[m:] - train.values[:-m]))
    return float(np.mean(np.abs(actual - pred)) / scale)


def rolling_backtest(series: pd.Series, models: dict, n_origins: int = 4, h: int = 12) -> pd.DataFrame:
    rows = []
    for k in range(n_origins, 0, -1):
        cut = len(series) - k * h
        train, test = series.iloc[:cut], series.iloc[cut:cut + h]
        for name, fn in models.items():
            pred = fn(train, len(test))
            rows.append({"series": series.name, "origin": train.index[-1].strftime("%Y-%m"), "model": name,
                         "mape": mape(test.values, pred), "mase": mase(test.values, pred, train)})
    return pd.DataFrame(rows)
