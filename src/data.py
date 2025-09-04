from __future__ import annotations
import pandas as pd
import numpy as np
from pathlib import Path

def load_series(path: str | Path = "data/series.csv", n: int = 1500, seed: int = 7) -> pd.Series:
    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
        # Try common column names
        for col in ["value","close","Close","price","Price"]:
            if col in df.columns:
                return pd.Series(df[col].values, name="value")
        # fallback first numeric
        for c in df.columns:
            if pd.api.types.is_numeric_dtype(df[c]):
                return pd.Series(df[c].values, name="value")
        raise ValueError("No numeric column found in CSV.")
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 0.0015 * t
    season = 0.1*np.sin(2*np.pi*t/50) + 0.05*np.sin(2*np.pi*t/200)
    noise = rng.normal(0, 0.05, n)
    series = trend + season + noise
    return pd.Series(series, name="value")
