# Market Volatility & Anomaly Detection MLOps Pipeline

An end-to-end MLOps pipeline for forecasting next-day market volatility and identifying anomalies using live equity data (`yfinance`), GitHub Actions CI/CD, Google Cloud Storage (GCS), and FastAPI on Google Cloud Run.

**Live Interactive API (Swagger UI):** [https://volatility-api-b7pjmbi7za-uc.a.run.app/docs](https://volatility-api-b7pjmbi7za-uc.a.run.app/docs)

---

## System Architecture

* **Scheduled Retraining (Mon–Fri 22:00 UTC):** Uses keyless Google Cloud Workload Identity Federation (OIDC) to fetch live data via `yfinance`, train a regressor and Isolation Forest anomaly detector, and push versioned artifacts to GCS.
* **Test & Deploy Pipeline:** Runs automated `pytest` suites on pushes to `main`, builds containers via Cloud Build, and deploys the FastAPI service to Cloud Run.

---

## Key Highlights

* **Keyless Cloud Auth:** Uses OIDC instead of hardcoded JSON service account keys.
* **Dual-Model Inference:** Combines supervised volatility regression with unsupervised anomaly detection.
* **Automated Rollouts:** Scheduled training updates GCS and refreshes Cloud Run environment variables to serve new model weights without downtime.
* **Automated Quality Gates:** Validates feature engineering and API contracts via `pytest` before deployment.

---

## Project Structure

```text
market-volatility-mlops/
├── .github/workflows/
│   ├── deploy_api.yml        # CI/CD: pytest -> Docker build -> Cloud Run deploy
│   └── train_pipeline.yml    # CT: Scheduled retraining -> GCS upload -> Cloud Run rollout
├── src/
│   ├── api.py                # FastAPI application with lifespan GCS artifact loading
│   ├── data_loader.py        # Market data ingestion & validation via yfinance
│   ├── features.py           # Zero-leakage rolling volatility & return feature engineering
│   └── train.py              # Model training, evaluation metadata, and GCS upload
├── tests/
│   └── test_features.py      # Unit tests for feature transformations and schema integrity
├── Dockerfile                # Production Python 3.11 container for Cloud Run
├── pytest.ini                # Test runner configuration
└── requirements.txt          # Pinned runtime dependencies
```

---

## Live API Usage

* **Health Check:** `curl -s https://volatility-api-b7pjmbi7za-uc.a.run.app/health`
* **Prediction:** 
  ```bash
  curl -X POST "https://volatility-api-b7pjmbi7za-uc.a.run.app/predict" \
    -H "Content-Type: application/json" \
    -d '{"ticker": "AAPL"}'
  ```

---

## Local Development

```bash
pip install -r requirements.txt pytest httpx
pytest
export GCS_BUCKET_NAME="chinasa-volatility-models"
uvicorn src.api:app --reload --port 8080
```
