"""Forecast explorer.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from src.data import SOURCES, load_series
from src.models import MODELS

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📦", layout="wide")
st.title("📦 Retail Demand Forecasting")
name = st.sidebar.selectbox("Series", list(SOURCES))
model = st.sidebar.selectbox("Model", list(MODELS))
h = st.sidebar.slider("Months ahead", 3, 24, 12)

s = load_series(name)
fc = MODELS[model](s, h)
idx = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(), periods=h, freq="MS")
chart = pd.DataFrame({"actual": s.iloc[-60:]}).join(pd.DataFrame({"forecast": fc}, index=idx), how="outer")
st.line_chart(chart)
st.dataframe(pd.DataFrame({"month": idx.strftime("%Y-%m"), "forecast": fc.round(1)}), hide_index=True)
