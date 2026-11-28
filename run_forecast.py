"""Backtest all models on both series, then forecast the next 12 months.

Usage:  python run_forecast.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.backtest import rolling_backtest
from src.data import SOURCES, load_series
from src.models import MODELS

REPORTS = Path(__file__).resolve().parent / "reports"


def main():
    REPORTS.mkdir(exist_ok=True)
    all_bt, summary = [], {}
    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    for ax, name in zip(axes, SOURCES):
        s = load_series(name)
        bt = rolling_backtest(s, MODELS)
        all_bt.append(bt)
        table = bt.groupby("model")[["mape", "mase"]].mean().round(2).sort_values("mape")
        summary[name] = table.to_dict(orient="index")
        print(f"\n{name} ({s.index[0]:%Y-%m} to {s.index[-1]:%Y-%m}, 4 rolling 12-month backtests)\n{table}")

        best = table.index[0]
        fc = MODELS[best](s, 12)
        idx = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(), periods=12, freq="MS")
        ax.plot(s.iloc[-72:], label="Actual")
        ax.plot(idx, fc, "--", label=f"Forecast: {best}")
        ax.set_title(f"{name}: next 12 months (best model by backtest MAPE)")
        ax.legend()
        pd.DataFrame({"month": idx.strftime("%Y-%m"), "forecast": fc.round(2)}).to_csv(REPORTS / f"forecast_{name}.csv", index=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "forecasts.png", dpi=110)
    pd.concat(all_bt).round(3).to_csv(REPORTS / "backtest_detail.csv", index=False)
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
