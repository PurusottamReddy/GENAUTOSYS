import numpy as np
import pytest
import torch

from core.preprocessing import preprocess
from core.transformer import ETAEncoder, train, _build_sequences
from core.rga import build_toy_graph, generate_routes

DATA_DIR = "data"


def test_build_sequences_shapes():
    df, meta = preprocess(DATA_DIR)
    feature_cols = meta["scaler_feature_cols"]
    target_col = "eta_smoothed"
    
    X, y = _build_sequences(df, feature_cols, target_col, seq_len=3)
    assert X.shape[0] == y.shape[0]  # same batch size
    assert X.shape[1] == 3  # seq_len
    assert X.shape[2] == len(feature_cols)  # feature_dim
    assert y.shape[1] == 1  # single target


def test_encoder_forward_shape():
    feat_dim = 6
    model = ETAEncoder(input_dim=feat_dim, d_model=16, nhead=4, num_layers=1)
    
    X = torch.randn(4, 3, feat_dim)
    with torch.no_grad():
        out = model(X)
        assert out.shape == (4, 1)  # (batch, 1)


def test_predict_eta_smoke():
    G = build_toy_graph()
    routes = generate_routes("A", "J", G, k=3, data_dir=DATA_DIR)
    
    # Just test that it doesn't crash
    assert len(routes) > 0


