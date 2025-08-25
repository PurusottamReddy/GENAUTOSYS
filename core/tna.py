from __future__ import annotations

from typing import Dict, List, Any
import numpy as np

from .preprocessing import preprocess


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def _mock_signal_maps(data_dir: str = "GENAUTOSYS/data"):
    """
    Create mock per-road signal density and junction delay features aligned to the latest snapshot.
    Deterministic: based on road_id hash.
    """
    df, _ = preprocess(data_dir)
    latest_ts = df["timestamp"].max()
    recent = df[df["timestamp"] == latest_ts][["road_id"]].copy()
    signal_density: Dict[str, float] = {}
    junction_delay: Dict[str, float] = {}
    for rid in recent["road_id"].tolist():
        h = abs(hash(rid)) % 1000
        signal_density[rid] = (h % 7) / 6.0  # 0..1
        junction_delay[rid] = ((h // 7) % 9) / 8.0  # 0..1
    return signal_density, junction_delay


def score(routes: List[dict], context: Dict[str, Any], data_dir: str = "GENAUTOSYS/data") -> Dict[str, float]:
    """
    Traffic Negotiator Agent scoring in [0,1]. Higher is better (lower delays).
    Penalizes: high signal density and junction delays. If urgency=emergency, reduce penalties.
    """
    signal_density, junction_delay = _mock_signal_maps(data_dir)

    urgency = (context.get("user_input", {}) or {}).get("urgency", "medium")
    # Emergency reduces penalties by 30%
    penalty_scale = 0.7 if urgency == "emergency" else 1.0

    w_signal = 0.5
    w_junction = 0.5

    route_to_score: Dict[str, float] = {}
    for r in routes:
        route_id = r.get("route_id", "R?")
        edges: List[str] = r.get("edges", [])
        if not edges:
            route_to_score[route_id] = 0.5
            continue

        s_vals = [signal_density.get(e, 0.3) for e in edges]
        j_vals = [junction_delay.get(e, 0.3) for e in edges]
        pen = penalty_scale * (w_signal * float(np.mean(s_vals)) + w_junction * float(np.mean(j_vals)))
        route_to_score[route_id] = float(np.clip(1.0 - pen, 0.0, 1.0))

    return route_to_score


