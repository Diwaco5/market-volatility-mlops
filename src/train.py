import json
import os
from datetime import datetime, timezone
import joblib
import numpy as np
from google.cloud import storage
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from src.data_loader import fetch_market_data
from src.features import FEATURE_COLS, build_features

BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "your-mlops-model-bucket")
TICKERS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA"]

def train_and_upload():
    frames = []
    for ticker in TICKERS:
        raw = fetch_market_data(ticker, period="5y")
        feat = build_features(raw, is_training=True)
        frames.append(feat)
        
    full_df = np.concatenate([f[FEATURE_COLS + ["target_next_vol"]].values for f in frames])
    X, y = full_df[:, :-1], full_df[:, -1]

    # Walk-forward validation
    tscv = TimeSeriesSplit(n_splits=5)
    rmses = []
    for train_idx, val_idx in tscv.split(X):
        model = HistGradientBoostingRegressor(max_depth=4, random_state=42)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        rmses.append(root_mean_squared_error(y[val_idx], preds))

    # Final fit on all available data
    reg_model = HistGradientBoostingRegressor(max_depth=4, random_state=42).fit(X, y)
    iso_model = IsolationForest(contamination=0.03, random_state=42).fit(X)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump({"regressor": reg_model, "anomaly": iso_model}, "artifacts/model.joblib")
    
    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "cv_rmse": round(float(np.mean(rmses)), 6),
        "tickers": TICKERS,
        "features": FEATURE_COLS
    }
    with open("artifacts/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Upload to GCS
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    bucket.blob("latest/model.joblib").upload_from_filename("artifacts/model.joblib")
    bucket.blob("latest/metadata.json").upload_from_filename("artifacts/metadata.json")
    print(f"Uploaded model successfully. CV RMSE: {metadata['cv_rmse']}")

if __name__ == "__main__":
    train_and_upload()
