import argparse, joblib
import numpy as np
from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam

from data import load_series
from utils import train_test_split_series, metrics

MODEL_PATH = "data/lstm.keras"

def make_xy(series, window=30):
    X, y = [], []
    for i in range(window, len(series)):
        X.append(series[i-window:i])
        y.append(series[i])
    X = np.array(X)[..., None]
    y = np.array(y)
    return X, y

def train(window=30, epochs=5):
    y = load_series().values.astype("float32")
    y_tr, y_te = train_test_split_series(y, test_size=0.2)
    Xtr, Ytr = make_xy(y_tr, window)
    Xte, Yte = make_xy(y[-(len(y_te)+window):], window)

    model = Sequential([
        LSTM(64, input_shape=(window,1)),
        Dense(1)
    ])
    model.compile(optimizer=Adam(1e-3), loss="mse")
    model.fit(Xtr, Ytr, epochs=epochs, batch_size=32, verbose=1)
    pred = model.predict(Xte, verbose=0).ravel()
    m = metrics(Yte, pred)
    print("LSTM metrics:", m)
    model.save(MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    if args.train:
        train(window=args.window, epochs=args.epochs)
