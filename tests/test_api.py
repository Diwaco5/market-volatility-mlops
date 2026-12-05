from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
import joblib

from src.api import app

def _create_dummy_artifacts(model_path, meta_path):
    X = np.random.rand(30, 5)
    y = np.random.rand(30)
    reg = HistGradientBoostingRegressor(max_depth=2).fit(X, y)
    iso = IsolationForest(random_state=42).fit(X)
    joblib.dump({"regressor": reg, "anomaly": iso}, model_path)
    meta_path.write_text('{"trained_at_utc": "2026-12-04T00:00:00Z", "cv_rmse": 0.012}')

@patch("src.api.storage.Client")
@patch("src.api.fetch_market_data")
def test_health_and_predict(mock_fetch, mock_gcs, tmp_path):
    model_file = tmp_path / "model.joblib"
    meta_file = tmp_path / "metadata.json"
    _create_dummy_artifacts(model_file, meta_file)

    def fake_download(filename):
        src = model_file if filename.endswith(".joblib") else meta_file
        with open(src, "rb") as f_in, open(filename, "wb") as f_out:
            f_out.write(f_in.read())

    mock_blob = MagicMock()
    mock_blob.download_to_filename.side_effect = fake_download
    mock_gcs.return_value.bucket.return_value.blob.return_value = mock_blob

    dates = pd.date_range("2026-10-01", periods=35, freq="B")
    prices = np.linspace(150, 160, 35)
    mock_fetch.return_value = pd.DataFrame({
        "Open": prices, "High": prices + 1, "Low": prices - 1,
        "Close": prices, "Volume": np.full(35, 1000000)
    }, index=dates)

    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "healthy"

        pred_res = client.post("/predict", json={"ticker": "AAPL"})
        assert pred_res.status_code == 200
        body = pred_res.json()
        assert body["ticker"] == "AAPL"
        assert "predicted_next_day_volatility" in body
        assert isinstance(body["is_market_anomaly"], bool)
