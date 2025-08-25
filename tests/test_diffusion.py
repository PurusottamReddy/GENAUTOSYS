import numpy as np
import pytest
import pandas as pd

from core.preprocessing import get_context_vector
from core.diffusion import sample_congestion


DATA_DIR = "data"


def test_diffusion_shapes():
    context, _ = get_context_vector(DATA_DIR)
    samples, summary = sample_congestion(context, n_samples=3, horizon_steps=2, data_dir=DATA_DIR)
    
    assert isinstance(samples, list)
    assert len(samples) == 3
    for sample in samples:
        assert isinstance(sample, pd.DataFrame)
        assert {"step", "road_id", "zone", "congestion"}.issubset(set(sample.columns))
    
    assert isinstance(summary, dict)
    assert "mean" in summary
    assert "q10" in summary
    assert "q90" in summary
    assert "risk_zones" in summary


