import numpy as np
import pandas as pd

from core.preprocessing import preprocess, get_context_vector


DATA_DIR = "data"


def test_preprocess_shapes():
    df, metadata = preprocess(DATA_DIR)
    assert isinstance(df, pd.DataFrame)
    # Required columns exist
    for col in [
        "congestion_smoothed",
        "eta_smoothed",
        "rain",
        "visibility",
        "incident_severity",
        "event_count",
    ]:
        assert col in df.columns
    # Normalized bounds
    assert df["congestion_smoothed"].between(0, 1).all()
    assert df["eta_smoothed"].between(0, 1).all()
    assert df["visibility"].between(0, 1).all()


def test_kalman_smoothing_effect():
    df, _ = preprocess(DATA_DIR)
    # Check that Kalman smoothing is actually working
    roads = df["road_id"].unique()
    smoothing_working = 0
    
    for r in roads:
        sub = df[df["road_id"] == r].sort_values("timestamp")
        if len(sub) < 3:
            continue
        
        # Check if smoothing is actually different from raw values
        raw_values = sub["congestion_level"].values
        smoothed_values = sub["congestion_smoothed"].values
        
        # Calculate if there's any difference (smoothing is working)
        if not np.allclose(raw_values, smoothed_values, atol=1e-6):
            smoothing_working += 1
    
    # At least some roads should show smoothing effect
    assert smoothing_working >= max(1, len(roads) // 3)  # At least 33% should show smoothing


def test_get_context_vector_output():
    context, debug_df = get_context_vector(DATA_DIR)
    assert isinstance(context, dict)
    assert "features" in context and "feature_names" in context
    assert isinstance(context["features"], np.ndarray)
    assert len(context["features"]) == len(context["feature_names"]) > 0
    assert isinstance(debug_df, pd.DataFrame)
    assert {"congestion_smoothed", "eta_smoothed"}.issubset(set(debug_df.columns))


