import numpy as np

from core.ppo_optimizer import _project_to_simplex, smart_feedback_weight_update, _load_weights


def test_project_to_simplex_properties():
    v = np.array([0.5, -1.0, 3.0, 2.0], dtype=np.float32)
    w = _project_to_simplex(v)
    assert w.shape == (4,)
    assert np.all(w >= -1e-6)
    assert abs(w.sum() - 1.0) < 1e-6


def test_smart_feedback_weight_update():
    # Test the new smart feedback weight update system
    feedback = [{"comfort_rating": 2, "eta_ok": False, "fuel_rating": 4, "traffic_smoothness": 3}]
    weights = smart_feedback_weight_update("test_trip", feedback)
    assert set(weights.keys()) == {"w1", "w2", "w3", "w4"}

