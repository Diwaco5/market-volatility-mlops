import numpy as np
import pandas as pd
from src.features import build_features, FEATURE_COLS

def test_no_future_data_leakage():
    dates = pd.date_range("2025-01-01", periods=50, freq="B")
    rng = np.random.default_rng(42)
    prices = 100 + np.cumsum(rng.normal(0, 1, size=50))
    
    df = pd.DataFrame({
        "Open": prices,
        "High": prices + 1,
        "Low": prices - 1,
        "Close": prices,
        "Volume": rng.integers(1000, 5000, size=50)
    }, index=dates)

    # Compute features on full dataset vs truncated dataset
    full_feats = build_features(df, is_training=False)
    truncated_feats = build_features(df.iloc[:35], is_training=False)

    # Features at row 34 must be identical regardless of future rows (35..49)
    pd.testing.assert_series_equal(
        full_feats.loc[dates[34], FEATURE_COLS],
        truncated_feats.loc[dates[34], FEATURE_COLS]
    )
