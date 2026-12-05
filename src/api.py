import json
import os
from contextlib import asynccontextmanager
import joblib
from fastapi import FastAPI, HTTPException
from google.cloud import storage
from pydantic import BaseModel, Field

from src.data_loader import fetch_market_data
from src.features import FEATURE_COLS, build_features

BUCKET_NAME = os.getenv("GCS_BUCKET_NAME", "your-mlops-model-bucket")
artifacts = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    os.makedirs("/tmp/artifacts", exist_ok=True)
    
    bucket.blob("latest/model.joblib").download_to_filename("/tmp/artifacts/model.joblib")
    bucket.blob("latest/metadata.json").download_to_filename("/tmp/artifacts/metadata.json")
    
    artifacts["models"] = joblib.load("/tmp/artifacts/model.joblib")
    with open("/tmp/artifacts/metadata.json") as f:
        artifacts["metadata"] = json.load(f)
    yield
    artifacts.clear()

app = FastAPI(title="Market Volatility & Anomaly API", lifespan=lifespan)

class PredictionRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=10, examples=["AAPL"])

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_metadata": artifacts.get("metadata")}

@app.post("/predict")
def predict(req: PredictionRequest):
    ticker = req.ticker.upper().strip()
    try:
        raw_df = fetch_market_data(ticker, period="60d")
        feat_df = build_features(raw_df, is_training=False)
        latest_row = feat_df[FEATURE_COLS].iloc[[-1]].values
        
        vol_pred = float(artifacts["models"]["regressor"].predict(latest_row)[0])
        is_anomaly = bool(artifacts["models"]["anomaly"].predict(latest_row)[0] == -1)
        
        return {
            "ticker": ticker,
            "as_of_date": str(feat_df.index[-1].date()),
            "predicted_next_day_volatility": round(vol_pred, 5),
            "is_market_anomaly": is_anomaly
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Inference pipeline error")
