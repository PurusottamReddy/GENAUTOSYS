from __future__ import annotations

from typing import Dict, List, Any

import numpy as np

from .preprocessing import preprocess


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def _latest_snapshot_maps(data_dir: str = "GENAUTOSYS/data"):
    df, _ = preprocess(data_dir)
    latest_ts = df["timestamp"].max()
    recent = df[df["timestamp"] == latest_ts].copy()

    road_to_zone = {r: z for r, z in zip(recent["road_id"], recent["zone"])}
    road_to_rain = {r: float(v) for r, v in zip(recent["road_id"], recent["rain"])}
    road_to_vis = {r: float(v) for r, v in zip(recent["road_id"], recent["visibility"])}
    road_to_inc = {r: float(v) for r, v in zip(recent["road_id"], recent["incident_severity"])}

    return road_to_zone, road_to_rain, road_to_vis, road_to_inc


def score(routes: List[dict], context: Dict[str, Any], risk_summary: Dict[str, Any], data_dir: str = "GENAUTOSYS/data") -> Dict[str, float]:
    """
    Comfort & Safety Agent scoring in [0,1]. Higher is safer/more comfortable.

    Penalizes: rain, incidents, low visibility, and zones flagged as risky by diffusion summary.
    """
    road_to_zone, road_to_rain, road_to_vis, road_to_inc = _latest_snapshot_maps(data_dir)

    risk_zones_df = risk_summary.get("risk_zones")
    risky_zones = set()
    if risk_zones_df is not None and len(risk_zones_df) > 0:
        risky_zones = set(risk_zones_df["zone"].unique().tolist())

    route_to_score: Dict[str, float] = {}

    # Component weights (sum to 1)+++
    w_rain = 0.3
    w_inc = 0.4
    w_lowvis = 0.2
    w_risk = 0.1

    for r in routes:
        route_id = r.get("route_id", "R?")
        edges: List[str] = r.get("edges", [])
        if not edges:
            route_to_score[route_id] = 0.5
            continue

        rains, inv_vis, incs, risks = [], [], [], []
        for rid in edges:
            z = road_to_zone.get(rid)
            rains.append(road_to_rain.get(rid, 0.0))
            inv_vis.append(1.0 - road_to_vis.get(rid, 1.0))
            incs.append(road_to_inc.get(rid, 0.0))
            risks.append(1.0 if (z in risky_zones) else 0.0)

        rain_pen = float(np.mean(rains)) if rains else 0.0
        lowvis_pen = float(np.mean(inv_vis)) if inv_vis else 0.0
        inc_pen = float(np.mean(incs)) if incs else 0.0
        risk_pen = float(np.mean(risks)) if risks else 0.0

        penalty = w_rain * rain_pen + w_inc * inc_pen + w_lowvis * lowvis_pen + w_risk * risk_pen
        score_val = float(np.clip(1.0 - penalty, 0.0, 1.0))
        route_to_score[route_id] = score_val

    return route_to_score


