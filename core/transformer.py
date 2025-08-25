from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .preprocessing import preprocess


RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def _build_sequences(df, feature_cols: List[str], target_col: str, seq_len: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    for road_id, grp in df.sort_values("timestamp").groupby("road_id"):
        if len(grp) <= seq_len:
            continue
        feat = grp[feature_cols].to_numpy(dtype=np.float32)
        tgt = grp[target_col].to_numpy(dtype=np.float32)
        for t in range(seq_len, len(grp)):
            X_list.append(feat[t - seq_len:t])
            y_list.append([tgt[t]])
    if not X_list:
        # Fallback single sample of zeros to avoid empty dataset
        X = np.zeros((1, seq_len, len(feature_cols)), dtype=np.float32)
        y = np.zeros((1, 1), dtype=np.float32)
    else:
        X = np.stack(X_list, axis=0)
        y = np.stack(y_list, axis=0)
    return torch.from_numpy(X), torch.from_numpy(y)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (seq_len, batch, d_model)
        seq_len = x.size(0)
        return x + self.pe[:seq_len]


class ETAEncoder(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 32, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 64, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=False)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.positional = PositionalEncoding(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)  # (batch, seq_len, d_model)
        x = x.transpose(0, 1)   # (seq_len, batch, d_model)
        x = self.positional(x)
        x = self.encoder(x)     # (seq_len, batch, d_model)
        x_last = x[-1]          # (batch, d_model)
        out = self.head(x_last) # (batch, 1)
        return out


@dataclass
class TrainArtifacts:
    model: ETAEncoder
    feature_cols: List[str]
    target_col: str


def train(data_dir: str, seq_len: int = 3, epochs: int = 8, lr: float = 1e-3, d_model: int = 32, nhead: int = 4, num_layers: int = 2) -> TrainArtifacts:
    df, metadata = preprocess(data_dir)
    feature_cols = metadata["scaler_feature_cols"]
    target_col = "eta_smoothed"

    X, y = _build_sequences(df, feature_cols, target_col, seq_len=seq_len)

    device = torch.device("cpu")
    model = ETAEncoder(input_dim=len(feature_cols), d_model=d_model, nhead=nhead, num_layers=num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        preds = model(X.to(device))
        loss = loss_fn(preds, y.to(device))
        loss.backward()
        optimizer.step()
        
        if epoch % 2 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

    # Save lightweight checkpoint
    ckpt_path = os.path.join(os.path.dirname(__file__), "transformer_ckpt.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "feature_cols": feature_cols,
        "target_col": target_col,
        "seq_len": seq_len,
        "d_model": d_model,
        "nhead": nhead,
        "num_layers": num_layers,
    }, ckpt_path)

    return TrainArtifacts(model=model, feature_cols=feature_cols, target_col=target_col)


def _road_id_from_nodes(u: str, v: str) -> str:
    return f"R_{u}_{v}"


def _collect_recent_sequences(df, roads: List[str], feature_cols: List[str], seq_len: int) -> Dict[str, torch.Tensor]:
    sequences: Dict[str, torch.Tensor] = {}
    for r in roads:
        sub = df[df["road_id"] == r].sort_values("timestamp")
        if len(sub) >= seq_len:
            seq = sub[feature_cols].to_numpy(dtype=np.float32)[-seq_len:]
        else:
            pad = np.tile(sub[feature_cols].to_numpy(dtype=np.float32)[-1:], (seq_len, 1)) if len(sub) > 0 else np.zeros((seq_len, len(feature_cols)), dtype=np.float32)
            seq = pad
        sequences[r] = torch.from_numpy(seq).unsqueeze(0)  # (1, seq_len, feat)
    return sequences


def predict_eta(context: Dict, routes, data_dir: str = "GENAUTOSYS/data") -> Dict[str, float]:
    # Try to load checkpoint, else train quickly
    ckpt_path = os.path.join(os.path.dirname(__file__), "transformer_ckpt.pt")
    artifacts: TrainArtifacts
    df, metadata = preprocess(data_dir)
    
    if os.path.exists(ckpt_path):
        feature_cols = metadata["scaler_feature_cols"]
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model = ETAEncoder(input_dim=len(feature_cols), d_model=ckpt.get("d_model", 32), nhead=ckpt.get("nhead", 4), num_layers=ckpt.get("num_layers", 2))
        model.load_state_dict(ckpt["state_dict"])
        artifacts = TrainArtifacts(model=model.eval(), feature_cols=feature_cols, target_col="eta_smoothed")
    else:
        print("No checkpoint found, training new model...")
        artifacts = train(data_dir=data_dir, epochs=6)
        df, metadata = preprocess(data_dir)

    model = artifacts.model
    feature_cols = artifacts.feature_cols

    # Build list of road_ids from routes
    needed_roads: List[str] = []
    for r in routes:
        if isinstance(r, dict):
            path = r.get("nodes", [])
        else:
            _, path = r
        for u, v in zip(path[:-1], path[1:]):
            needed_roads.append(_road_id_from_nodes(u, v))
    needed_roads = list(dict.fromkeys(needed_roads))

    # Load fresh df for sequences
    df, metadata = preprocess(data_dir)
    road_to_eta: Dict[str, float] = {}
    
    seq_len = 3
    road_to_seq = _collect_recent_sequences(df, needed_roads, feature_cols, seq_len)
    
    with torch.no_grad():
        for road_id, seq in road_to_seq.items():
            pred = model(seq).squeeze().item()
            sub = df[df["road_id"] == road_id]
            scale_minutes = float(sub["eta_minutes"].tail(1).mean()) if len(sub) > 0 else 3.0
            road_to_eta[road_id] = max(0.5, pred * max(1.0, scale_minutes * 1.2))

    # Aggregate ETA per route by summing edge predictions
    route_to_eta: Dict[str, float] = {}
    for r in routes:
        if isinstance(r, dict):
            route_id = r.get("route_id", "R?")
            path = r.get("nodes", [])
        else:
            route_id, path = r
        total = 0.0
        for u, v in zip(path[:-1], path[1:]):
            rid = _road_id_from_nodes(u, v)
            total += road_to_eta.get(rid, 3.0)
        route_to_eta[route_id] = float(total)

    return route_to_eta


