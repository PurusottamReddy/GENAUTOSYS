from __future__ import annotations

from typing import Dict, List, Tuple, Any
import numpy as np
from .ppo_optimizer import _load_weights, load_weights_for_trip


def _min_max(values: List[float]) -> Tuple[float, float]:
    vmin = float(min(values)) if values else 0.0
    vmax = float(max(values)) if values else 1.0
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1.0
    return vmin, vmax


def _normalize_dict(d: Dict[str, float]) -> Dict[str, float]:
    vmin, vmax = _min_max(list(d.values()))
    normalized = {k: (v - vmin) / (vmax - vmin) for k, v in d.items()}
    
    # If all values are the same (normalized to 0), add small variation
    if abs(vmax - vmin) < 1e-12:
        # Add small random variation to prevent all zeros
        import random
        random.seed(42)  # For reproducibility
        for k in normalized:
            normalized[k] = random.uniform(0.1, 0.9)
    
    return normalized


def rank(
    routes: List[dict],
    eta: Dict[str, float],
    csa_scores: Dict[str, float],
    tna_scores: Dict[str, float],
    fuel_cost: Dict[str, float],
    weights: Dict[str, float] | None = None,
    trip_key: str | None = None,
) -> Tuple[List[dict], Dict[str, Dict[str, float]]]:
    """
    Multi-objective scoring. Returns ranked routes (best first) with cost breakdowns per route.

    C(Ri) = w1*ETA_norm + w2*(1-CSA) + w3*(1-TNA) + w4*Fuel_norm
    """
    if weights is None:
        # Load per-trip weights when available
        if trip_key:
            weights = load_weights_for_trip(trip_key)
        else:
            weights = _load_weights()

    # Normalize ETA and Fuel; CSA/TNA already in [0,1]
    eta_n = _normalize_dict(eta)
    fuel_n = _normalize_dict(fuel_cost)

    breakdown: Dict[str, Dict[str, float]] = {}
    costs: Dict[str, float] = {}

    for r in routes:
        rid = r.get("route_id", "R?")
        e = eta_n.get(rid, 0.0)
        csa = np.clip(csa_scores.get(rid, 0.5), 0.0, 1.0)
        tna = np.clip(tna_scores.get(rid, 0.5), 0.0, 1.0)
        f = fuel_n.get(rid, 0.0)

        term_eta = weights["w1"] * e
        term_csa = weights["w2"] * (1.0 - csa)
        term_tna = weights["w3"] * (1.0 - tna)
        term_fuel = weights["w4"] * f
        total = float(term_eta + term_csa + term_tna + term_fuel)

        breakdown[rid] = {
            "ETA_norm": float(e),
            "CSA_component": float(1.0 - csa),
            "TNA_component": float(1.0 - tna),
            "Fuel_norm": float(f),
            "total": total,
        }
        costs[rid] = total

    # Sort copies of routes by ascending cost
    ranked = sorted(routes, key=lambda r: costs.get(r.get("route_id", "R?"), 1e9))
    return ranked, breakdown


def multi_objective_cost(route_features: Dict[str, float]) -> float:
    """Convenience cost function that always loads the latest weights from disk."""
    weights = _load_weights()
    eta_norm = float(route_features.get("eta_norm", 0.0))
    csa = float(route_features.get("csa", 0.5))
    tna = float(route_features.get("tna", 0.5))
    fuel_norm = float(route_features.get("fuel_norm", 0.0))
    cost = (
        weights["w1"] * eta_norm
        + weights["w2"] * (1.0 - csa)
        + weights["w3"] * (1.0 - tna)
        + weights["w4"] * fuel_norm
    )
    return float(cost)


