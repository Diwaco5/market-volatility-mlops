import json
from unittest.mock import MagicMock, patch
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import app
from src.features import FEATURE_COLS


class DummyRegressor:
    def predict(self, X):
        return np.array([0.01842])


class DummyAnomalyDetector:
    def __init__(self, output=-1):
        self.output = output

    def predict(self, X):
        return np.array([self.output])


@pytest.fixture
def mock_gcs_artifacts(tmp_path):
    """Creates local mock model artifacts and intercepts GCS downloads during lifespan startup."""
    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "metadata.json"

    joblib.dump(
        {
            "regressor": DummyRegressor(),
            "anomaly": DummyAnomalyDetector(output=-1),
        },
        model_path,
    )
    meta_path.write_text(
        json.dumps({"trained_at": "2026-12-06T22:00:00Z", "model_version": "v1.0"})
    )

    def fake_download(blob_name):
        mock_blob = MagicMock()

        def _copy_to(dest):
            src = model_path if "model.joblib" in blob_name else meta_path
            with open(src, "rb") as f_in, open(dest, "wb") as f_out:
                f_out.write(f_in.read())

        mock_blob.download_to_filename.side_effect = _copy_to
        return mock_blob

    with patch("src.api.storage.Client") as mock_storage_client:
        mock_bucket = MagicMock()
        mock_bucket.blob.side_effect = fake_download
        mock_storage_client.return_value.bucket.return_value = mock_bucket

        with TestClient(app) as client:
            yield client


@pytest.fixture
def sample_feature_df():
    """Returns a minimal valid DataFrame containing FEATURE_COLS with a DatetimeIndex."""
    dates = pd.date_range("2026-12-01", periods=5, freq="B")
    data = {col: np.linspace(0.01, 0.05, len(dates)) for col in FEATURE_COLS}
    return pd.DataFrame(data, index=dates)


def test_health_check_returns_loaded_metadata(mock_gcs_artifacts):
    response = mock_gcs_artifacts.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "healthy"
    assert payload["model_metadata"]["model_version"] == "v1.0"


def test_predict_success_normalizes_ticker(mock_gcs_artifacts, sample_feature_df):
    with (
        patch("src.api.fetch_market_data") as mock_fetch,
        patch("src.api.build_features", return_value=sample_feature_df),
    ):
        mock_fetch.return_value = pd.DataFrame({"Close": [150.0] * 60})

        response = mock_gcs_artifacts.post("/predict", json={"ticker": "  aapl "})

        assert response.status_code == 200
        mock_fetch.assert_called_once_with("AAPL", period="60d")
        assert response.json() == {
            "ticker": "AAPL",
            "as_of_date": "2026-12-07",
            "predicted_next_day_volatility": 0.01842,
            "is_market_anomaly": True,
        }


def test_predict_validation_error_on_empty_or_long_ticker(mock_gcs_artifacts):
    empty_resp = mock_gcs_artifacts.post("/predict", json={"ticker": ""})
    assert empty_resp.status_code == 422

    long_resp = mock_gcs_artifacts.post("/predict", json={"ticker": "TOOLONGTICKER"})
    assert long_resp.status_code == 422


def test_predict_handles_invalid_ticker_value_error(mock_gcs_artifacts):
    with patch(
        "src.api.fetch_market_data",
        side_effect=ValueError("No market data found for ticker INVALID"),
    ):
        response = mock_gcs_artifacts.post("/predict", json={"ticker": "INVALID"})
        assert response.status_code == 400
        assert "No market data found" in response.json()["detail"]


def test_predict_handles_unexpected_inference_error(mock_gcs_artifacts):
    with patch(
        "src.api.fetch_market_data",
        side_effect=RuntimeError("Upstream Yahoo Finance timeout"),
    ):
        response = mock_gcs_artifacts.post("/predict", json={"ticker": "SPY"})
        assert response.status_code == 500
        assert response.json()["detail"] == "Inference pipeline error"
