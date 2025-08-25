import numpy as np

from core.scoring import rank
from core.rga import build_toy_graph, generate_routes


def test_scoring_monotonicity():
    routes = [
        {"route_id": "R1"},
        {"route_id": "R2"},
    ]
    # R2 worse ETA and lower CSA -> higher cost expected
    eta = {"R1": 10.0, "R2": 12.0}
    csa = {"R1": 0.8, "R2": 0.6}
    tna = {"R1": 0.7, "R2": 0.7}
    fuel = {"R1": 5.0, "R2": 5.0}
    ranked, breakdown = rank(routes, eta, csa, tna, fuel)
    assert ranked[0]["route_id"] == "R1"
    assert breakdown["R2"]["total"] >= breakdown["R1"]["total"]


def test_scoring_with_real_routes():
    G = build_toy_graph()
    routes = generate_routes("A", "Z", G, k=3, data_dir="data")
    
    # Mock scores
    eta = {r["route_id"]: 10.0 for r in routes}
    csa = {r["route_id"]: 0.8 for r in routes}
    tna = {r["route_id"]: 0.7 for r in routes}
    fuel = {r["route_id"]: 5.0 for r in routes}
    
    ranked, breakdown = rank(routes, eta, csa, tna, fuel)
    assert len(ranked) == len(routes)
    assert len(breakdown) == len(routes)


