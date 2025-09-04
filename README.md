# AI-Powered Financial Time Series Forecasting

Forecast equities or macro series with ARIMA and LSTM. Upload your CSV or fetch via yfinance (optional).

## Features
- Clean interface for univariate forecasting
- Baselines: ARIMA/Auto-ARIMA (statsmodels)
- Deep learning: LSTM (TensorFlow/Keras)
- Rolling-origin evaluation and walk-forward validation utilities
- Streamlit dashboard for quick experiments

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/arima_forecast.py --train
python src/lstm_forecast.py --train
streamlit run src/app_streamlit.py
```

## Repo Structure
```
src/
  data.py            # CSV loader + synthetic series
  utils.py           # scaling, train/test split, metrics
  arima_forecast.py  # ARIMA training CLI
  lstm_forecast.py   # LSTM training CLI
  app_streamlit.py   # Streamlit dashboard
data/
  series.csv (optional)
```
