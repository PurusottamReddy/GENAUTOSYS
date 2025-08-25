import numpy as np
import pandas as pd

from core.rga import build_toy_graph, generate_routes
from core.csa import score as csa_score
from core.tna import score as tna_score


def test_csa_tna_score_ranges():
    G = build_toy_graph()
    # Test with A to Z instead of A to J
    routes = generate_routes("A", "Z", G, k=3, data_dir="data")
    
    # Mock context and risk data
    context = {
        "rain": 0.5,
        "visibility": 0.8,
        "incident_severity": 0.3
    }
    # Create DataFrame with 'zone' column as expected by CSA
    risk_zones_df = pd.DataFrame({
        "zone": ["R_A_H", "R_H_I"]
    })
    risk_summary = {
        "risk_zones": risk_zones_df
    }
    
    csa_scores = csa_score(routes, context, risk_summary, data_dir="data")
    tna_scores = tna_score(routes, context, data_dir="data")
    
    for d in (csa_scores, tna_scores):
        assert isinstance(d, dict)
        assert len(d) == len(routes)
        for score in d.values():
            assert 0.0 <= score <= 1.0


