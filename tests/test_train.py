import json
from unittest.mock import MagicMock, patch
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import fetch_market_data
from src.features import FEATURE_COLS, TARGET_COL
from src.train import train_and_upload

def _make_mock_ohlcv(rows: int = 80) -> pd.DataFrame:
    """Generates synthetic OHLCV market data matching yfinance output."""
    dates = pd.date_range("2026-08-01", periods=rows, freq="B")
    rng = np.random.default_rng(42)
    close = 150.0 + np.cumsum(rng.normal(0, 1.5, size=rows))
    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, size=rows),
        },
        index=dates,
    )

def test_fetch_market_data_valid_ticker():
    mock_df = _make_mock_ohlcv(60)
    with patch("src.data_loader.yf.Ticker") as mock_ticker_cls:
        mock_ticker_cls.return_value.history.return_value = mock_df

        result = fetch_market_data("AAPL", period="60d")

        assert isinstance(result, pd.DataFrame)
        assert not result.empty
        assert {"Open", "High", "Low", "Close", "Volume"}.issubset(result.columns)
        mock_ticker_cls.assert_called_once_with("AAPL")

def test_fetch_market_data_raises_on_empty_history():
    with patch("src.data_loader.yf.Ticker") as mock_ticker_cls:
        mock_ticker_cls.return_value.history.return_value = pd.DataFrame()

        with pytest.raises(ValueError):
            fetch_market_data("INVALID_TICKER", period="60d")

def test_train_and_upload_serializes_models_and_uploads_to_gcs(tmp_path, monkeypatch):
    """Verifies end-to-end training, local joblib/metadata creation, and GCS uploads."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GCS_BUCKET_NAME", "test-volatility-bucket")

    mock_df = _make_mock_ohlcv(120)
    uploaded_blobs = {}

    def fake_blob(blob_name):
        blob_mock = MagicMock()

        def _capture_upload(local_path):
            with open(local_path, "rb") as f:
                uploaded_blobs[blob_name] = f.read()

        blob_mock.upload_from_filename.side_effect = _capture_upload
        return blob_mock

    with (
        patch("src.train.fetch_market_data", return_value=mock_df),
        patch("src.train.storage.Client") as mock_storage_client,
    ):
        mock_bucket = MagicMock()
        mock_bucket.blob.side_effect = fake_blob
        mock_storage_client.return_value.bucket.return_value = mock_bucket

        train_and_upload()

    # Verify latest/model.joblib and latest/metadata.json were uploaded to GCS
    assert "latest/model.joblib" in uploaded_blobs
    assert "latest/metadata.json" in uploaded_blobs

    # Deserialize uploaded model artifact and confirm both models predict cleanly
    saved_model_file = tmp_path / "downloaded_model.joblib"
    saved_model_file.write_bytes(uploaded_blobs["latest/model.joblib"])
    loaded_models = joblib.load(saved_model_file)

    assert "regressor" in loaded_models
    assert "anomaly" in loaded_models

    sample_X = np.zeros((1, len(FEATURE_COLS)))
    vol_pred = loaded_models["regressor"].predict(sample_X)
    anomaly_pred = loaded_models["anomaly"].predict(sample_X)

    assert vol_pred.shape == (1,)
    assert anomaly_pred[0] in (-1, 1)

    # Verify metadata JSON is valid and non-empty
    metadata = json.loads(uploaded_blobs["latest/metadata.json"].decode("utf-8"))
    assert isinstance(metadata, dict)
    assert len(metadata) > 0
