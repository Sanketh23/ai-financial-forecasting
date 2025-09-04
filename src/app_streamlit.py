import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from data import load_series
from utils import train_test_split_series, metrics
from statsmodels.tsa.arima.model import ARIMA

st.set_page_config(page_title="AI Financial Forecasting", layout="wide")
st.title("AI-Powered Financial Time Series Forecasting")

uploaded = st.file_uploader("Upload a CSV with a numeric column (e.g., Close)", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
    # pick first numeric
    col = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][0]
    series = df[col]
else:
    st.info("No CSV uploaded — using synthetic series.")
    series = load_series()

st.line_chart(series)

# Simple ARIMA demo
p = st.number_input("ARIMA p", 0, 5, 2)
d = st.number_input("ARIMA d", 0, 2, 1)
q = st.number_input("ARIMA q", 0, 5, 2)

if st.button("Train ARIMA"):
    y = series.values
    n_test = max(int(0.2*len(y)), 20)
    model = ARIMA(y[:-n_test], order=(p,d,q)).fit()
    fc = model.forecast(steps=n_test)
    m = metrics(y[-n_test:], fc)
    st.write("Metrics:", m)
    st.line_chart(pd.DataFrame({"actual": y[-n_test:], "forecast": fc}))
