from __future__ import annotations
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train_test_split_series(x, test_size=0.2):
    n = len(x)
    k = int(n*(1-test_size))
    return x[:k], x[k:]

def metrics(y_true, y_pred):
    rmse = mean_squared_error(y_true, y_pred, squared=False)
    mae = mean_absolute_error(y_true, y_pred)
    mape = float(np.mean(np.abs((y_true - y_pred)/(y_true+1e-9)))*100.0)
    return {"rmse": float(rmse), "mae": float(mae), "mape": mape}
