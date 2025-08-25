import os
import json
from typing import Dict, List

import numpy as np
import pandas as pd

from core.preprocessing import get_context_vector, preprocess
from core.rga import load_or_build_graph, generate_routes
from core.transformer import predict_eta
from core.diffusion import sample_congestion
from core import csa, tna
from core.scoring import rank
from core.ppo_optimizer import train_step


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def _fuel_cost_per_route(routes: List[dict], data_dir: str) -> Dict[str, float]:
    df, _ = preprocess(data_dir)
    latest = df[df["timestamp"] == df["timestamp"].max()][["road_id", "congestion_smoothed"]]
    road_to_cong = dict(zip(latest["road_id"], latest["congestion_smoothed"]))
    fuel: Dict[str, float] = {}
    for r in routes:
        rid = r["route_id"]
        edges = r.get("edges", [])
        base_dist = float(r.get("base_distance", 0.0))
        if not edges:
            fuel[rid] = base_dist
            continue
        mean_cong = float(np.mean([road_to_cong.get(e, 0.3) for e in edges]))
        fuel[rid] = base_dist * (1.0 + mean_cong)
    return fuel


def _build_history_for_ppo(breakdown: Dict[str, Dict[str, float]]) -> List[Dict]:
    items: List[Dict] = []
    for rid, bd in breakdown.items():
        eta_norm = float(bd.get("ETA_norm", 0.5))
        csa_comp = float(bd.get("CSA_component", 0.5))
        tna_comp = float(bd.get("TNA_component", 0.5))
        fuel_norm = float(bd.get("Fuel_norm", 0.5))
        items.append({
            "route_id": rid,
            "eta_norm": eta_norm,
            "csa": 1.0 - csa_comp,
            "tna": 1.0 - tna_comp,
            "fuel_norm": fuel_norm,
        })
    return items


def main():
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, "data")

    # 1) Load context
    context, debug_df = get_context_vector(data_dir)
    user = context.get("user_input", {})
    start = user.get("start", "A")
    dest = user.get("destination", "Z")  # Updated to use expanded network

    # 2) Graph and RGA
    G = load_or_build_graph()
    routes = generate_routes(start, dest, G, k=3, data_dir=data_dir)  # Reduced to 3 routes for efficiency

    # 3) Transformer ETA predictions
    eta = predict_eta(context, routes, data_dir=data_dir)

    # 4) Diffusion samples -> risk
    samples, summary = sample_congestion(context, n_samples=10, horizon_steps=3, data_dir=data_dir)

    # 5) CSA/TNA
    csa_scores = csa.score(routes, context, summary, data_dir=data_dir)
    tna_scores = tna.score(routes, context, data_dir=data_dir)

    # 6) Fuel proxy per route
    fuel = _fuel_cost_per_route(routes, data_dir)

    # 7) Scoring and ranking (initial)
    ranked, breakdown = rank(routes, eta, csa_scores, tna_scores, fuel)

    # 8) PPO step to update weights based on current candidates
    history = _build_history_for_ppo(breakdown)
    new_weights = train_step(history=history, total_timesteps=600)

    # Re-rank with new weights
    ranked2, breakdown2 = rank(routes, eta, csa_scores, tna_scores, fuel, weights=new_weights)
    R_opt = ranked2[0]

    # 9) Print results
    print("GENAUTOSYS - Optimal Route (after PPO):")
    print(json.dumps({
        "route_id": R_opt["route_id"],
        "nodes": R_opt.get("nodes", []),
        "base_distance": R_opt.get("base_distance"),
        "cost": breakdown2[R_opt["route_id"]]["total"],
        "weights": new_weights,
    }, indent=2))

    # Candidate table
    rows = []
    for r in ranked2:
        rid = r["route_id"]
        route_nodes = r.get("nodes", [])
        route_str = "-".join(route_nodes) if route_nodes else ""
        rows.append({
            "route_id": rid,
            "route": route_str,
            "ETA": round(eta.get(rid, 0.0), 3),
            "CSA": round(csa_scores.get(rid, 0.0), 3),
            "TNA": round(tna_scores.get(rid, 0.0), 3),
            "Fuel": round(fuel.get(rid, 0.0), 3),
            "Cost": round(breakdown2[rid]["total"], 4),
        })
    table = pd.DataFrame(rows)
    print("\nCandidate routes (sorted by Cost, lower is better):")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()


