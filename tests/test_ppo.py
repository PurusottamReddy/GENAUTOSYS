import numpy as np

from core.ppo_optimizer import _project_to_simplex, train_step, _history_to_samples, _load_weights


def test_project_to_simplex_properties():
    v = np.array([0.5, -1.0, 3.0, 2.0], dtype=np.float32)
    w = _project_to_simplex(v)
    assert w.shape == (4,)
    assert np.all(w >= -1e-6)
    assert abs(w.sum() - 1.0) < 1e-6


def test_train_step_fallback_when_no_sb3():
    # In constrained envs, SB3 may be unavailable; ensure fallback returns weights
    weights = train_step(history=[{"eta_norm": 0.3, "csa": 0.8, "tna": 0.7, "fuel_norm": 0.4}], total_timesteps=200)
    assert set(weights.keys()) == {"w1", "w2", "w3", "w4"}

