import argparse, joblib
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from data import load_series
from utils import train_test_split_series, metrics

MODEL_PATH = "data/arima.joblib"

def train(order=(2,1,2)):
    y = load_series()
    y_tr, y_te = train_test_split_series(y.values, test_size=0.2)
    model = ARIMA(y_tr, order=order).fit()
    # Forecast
    fc = model.forecast(steps=len(y_te))
    m = metrics(y_te, fc)
    print("ARIMA metrics:", m)
    joblib.dump({"order": order, "params": model.params}, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--d", type=int, default=1)
    ap.add_argument("--q", type=int, default=2)
    args = ap.parse_args()
    if args.train:
        train(order=(args.p, args.d, args.q))
