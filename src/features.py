import numpy as np
import pandas as pd

FEATURE_COLS = ["log_return", "volatility_5d", "volatility_20d", "volume_zscore", "hl_spread"]

def build_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    data = df.copy()
    
    # Strictly backward-looking features
    data["log_return"] = np.log(data["Close"] / data["Close"].shift(1))
    data["volatility_5d"] = data["log_return"].rolling(window=5).std()
    data["volatility_20d"] = data["log_return"].rolling(window=20).std()
    
    vol_mean = data["Volume"].rolling(window=20).mean()
    vol_std = data["Volume"].rolling(window=20).std()
    data["volume_zscore"] = (data["Volume"] - vol_mean) / (vol_std + 1e-8)
    
    data["hl_spread"] = (data["High"] - data["Low"]) / data["Close"]
    
    if is_training:
        # Target: Next-day realized volatility proxy (absolute next-day return)
        data["target_next_vol"] = data["log_return"].abs().shift(-1)
        data = data.dropna()
    else:
        # For live inference, drop warm-up NaNs but keep the latest row
        data = data.dropna(subset=FEATURE_COLS)
        
    return data
