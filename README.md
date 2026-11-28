# Retail Demand Forecasting: Statistical vs. Machine-Learning Models

Forecasts monthly retail demand 12 months ahead and compares four methods with **rolling-origin backtesting**, the way planners would actually use them. Built for inventory, merchandising and supply-chain planning questions.

![Forecasts](reports/forecasts.png)

## Data (real, public)

| Series | What it is | Period |
|---|---|---|
| `us_retail` | U.S. Census total monthly retail sales ($M) | Jan 1992 – May 2016 |
| `pharmacy` | Australian anti-diabetic drug sales (pharmacy scripts, $M), with strong seasonality and growth | Jul 1991 – Jun 2008 |

Both download automatically.

## Models

| Model | Idea |
|---|---|
| Seasonal naive | Next year = same month last year (the baseline every model must beat) |
| Holt-Winters (ETS) | Damped additive trend + multiplicative seasonality |
| SARIMA(1,1,1)(0,1,1)₁₂ | Classic "airline" model on log sales |
| XGBoost (lag features) | Gradient boosting on year-over-year growth, using only lags ≥ 12 months so it can forecast 12 months ahead directly with no leakage |

## Evaluation

Each model is refit at **4 cut-off dates** (one per year) and forecasts the next 12 months. The table shows average error across all 48 forecast months:
- **MAPE**: average % error
- **MASE**: error relative to a seasonal-naive forecast (below 1 is better than naive)

| Model | U.S. retail MAPE | U.S. retail MASE | Pharmacy MAPE | Pharmacy MASE |
|---|---|---|---|---|
| **SARIMA** | **1.23%** | **0.34** | **6.58%** | **1.24** |
| Holt-Winters | 1.37% | 0.37 | 6.71% | 1.28 |
| XGBoost (lags) | 3.95% | 1.05 | 8.71% | 1.63 |
| Seasonal naive | 3.29% | 0.91 | 12.52% | 2.43 |

## Takeaways

- **Classical models win on single aggregate series.** SARIMA cut forecast error by **63%** versus the naive baseline on U.S. retail (1.2% vs 3.3% MAPE) and by about **47%** on pharmacy sales.
- **XGBoost lost to the simple baseline on U.S. retail.** With one series and about 300 data points there isn't enough data for trees to learn trend and seasonality. ML forecasting shines with **many related series** (thousands of store × SKU combinations) and external drivers like price, promotions and holidays, which is the natural next step.
- Always benchmark against seasonal naive: a model that can't beat "same as last year" shouldn't go into a planning process.

## App

```bash
streamlit run app.py
```

Pick a series, model and horizon to see the forecast chart and table.

## Run it yourself

```bash
pip install -r requirements.txt
python run_forecast.py   # backtests + 12-month forecasts -> reports/
pytest -q
```

## Tech stack

Python · pandas · statsmodels (ETS, SARIMA) · XGBoost · Matplotlib · Streamlit · pytest

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
