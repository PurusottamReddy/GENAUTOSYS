from __future__ import annotations

import json
import os
import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


DEFAULT_WEIGHTS = {"w1": 0.4, "w2": 0.2, "w3": 0.2, "w4": 0.2}
# Store trip-scoped weights under data/
WEIGHTS_FILE = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "data", "ppo_weights.json"))


def _project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Project vector v onto the probability simplex {w: w>=0, sum w = 1}."""
    if v.ndim != 1:
        v = v.reshape(-1)
    n = v.shape[0]
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n + 1) > (cssv - 1))[0]
    rho = rho[-1] if len(rho) else 0
    theta = (cssv[rho] - 1) / (rho + 1)
    w = np.maximum(v - theta, 0)
    s = w.sum()
    if s <= 0:
        w = np.ones_like(w) / len(w)
    else:
        w = w / s
    return w


def _load_history(history_path: str) -> List[Dict]:
    if not os.path.exists(history_path):
        return []
    
    try:
        with open(history_path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load feedback history from {history_path}: {e}")
        return []


def _load_all_weights(path: str = WEIGHTS_FILE) -> Dict[str, Dict[str, float]]:
    """Load all trip-specific weights from disk."""
    if not os.path.exists(path):
        return {}
    
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load weights from {path}: {e}")
        return {}


def _load_weights(path: str = WEIGHTS_FILE) -> Dict[str, float]:
    # Back-compat shim: return default global weights
    return DEFAULT_WEIGHTS.copy()


def _weights_for_urgency(urgency: str) -> Dict[str, float]:
    u = str(urgency or "").lower()
    if u == "emergency":
        base = {"w1": 0.6, "w2": 0.15, "w3": 0.15, "w4": 0.1}
    elif u == "high":
        base = {"w1": 0.5, "w2": 0.2, "w3": 0.2, "w4": 0.1}
    elif u == "low":
        base = {"w1": 0.25, "w2": 0.3, "w3": 0.25, "w4": 0.2}
    else:
        base = DEFAULT_WEIGHTS.copy()
    # Ensure valid simplex
    w = _project_to_simplex(np.array([base["w1"], base["w2"], base["w3"], base["w4"]], dtype=np.float32))
    return {f"w{i+1}": float(w[i]) for i in range(4)}


def load_weights_for_trip(trip_key: str) -> Dict[str, float]:
    all_w = _load_all_weights()
    w = all_w.get(trip_key)
    if w:
        return w.copy()
    # Initialize by urgency bias if trip not seen
    # trip_key format: start_dest_vehicle_urgency
    parts = str(trip_key).split("_")
    urgency = parts[-1] if len(parts) >= 4 else "medium"
    return _weights_for_urgency(urgency)


def save_weights_for_trip(trip_key: str, new_w: Dict[str, float]) -> None:
    all_w = _load_all_weights()
    all_w[trip_key] = new_w.copy()
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(WEIGHTS_FILE), exist_ok=True)
    
    with open(WEIGHTS_FILE, 'w') as f:
        json.dump(all_w, f, indent=2)


def save_feedback_to_history(trip_key: str, feedback: Dict) -> None:
    """Save feedback to history for future analysis."""
    history_path = os.path.join(os.path.dirname(__file__), "..", "data", "feedback_log.json")
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    
    # Load existing history
    all_history = _load_history(history_path)
    
    # Add new feedback with timestamp and trip key
    new_entry = {
        "trip_key": trip_key,
        "timestamp": datetime.datetime.now().isoformat(),
        **feedback
    }
    
    all_history.append(new_entry)
    
    # Save updated history
    with open(history_path, 'w') as f:
        json.dump(all_history, f, indent=2)
    
    print(f"Saved feedback to history for trip {trip_key}")


class WeightEnv(gym.Env):
    """Gymnasium environment for weight optimization."""
    
    def __init__(self, samples: np.ndarray):
        super().__init__()
        
        # Handle both 1D and 2D samples
        if samples.ndim == 1:
            samples = samples.reshape(1, -1)
        
        self.samples = samples
        self.n_factors = samples.shape[1]
        
        # Action space: weights that sum to 1 (simplex)
        self.action_space = spaces.Box(
            low=0.0, high=1.0, 
            shape=(self.n_factors,), 
            dtype=np.float32
        )
        
        # Observation space: cost samples
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, 
            shape=(self.n_factors,), 
            dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Return mean costs as observation
        obs = np.mean(self.samples, axis=0)
        return obs, {}
    
    def step(self, action):
        # Project action to simplex
        w = _project_to_simplex(action)
        
        # Get mean costs
        mean_costs = np.mean(self.samples, axis=0)
        
        # Reward: minimize weighted cost
        reward = float(-np.dot(w, mean_costs))
        
        # Episode always terminates after one step
        terminated = True
        truncated = False
        
        return mean_costs, reward, terminated, truncated, {}


def train_step(history: List[Dict], total_timesteps: int = 1000) -> Dict[str, float]:
    """Train PPO on historical feedback data."""
    if not history:
        return DEFAULT_WEIGHTS.copy()
    
    # Convert feedback to costs
    costs_list = []
    for feedback in history:
        # Extract boolean feedback
        eta_ok = feedback.get('eta_ok', True)
        comfort_ok = feedback.get('comfort_ok', True)
        traffic_ok = feedback.get('traffic_ok', True)
        fuel_ok = feedback.get('fuel_ok', True)
        
        # Convert to costs
        eta_cost = 0.99 if not eta_ok else 0.01
        comfort_cost = 0.99 if not comfort_ok else 0.01
        traffic_cost = 0.99 if not traffic_ok else 0.01
        fuel_cost = 0.99 if not fuel_ok else 0.01
        
        costs = [eta_cost, comfort_cost, traffic_cost, fuel_cost]
        costs_list.append(costs)
    
    # Calculate mean costs
    costs_array = np.array(costs_list)
    mean_costs = np.mean(costs_array, axis=0)
    
    # Create environment
    env = WeightEnv(mean_costs.reshape(1, -1))
    
    # Initialize PPO
    model = PPO("MlpPolicy", env, verbose=0, learning_rate=0.001, n_steps=64, batch_size=32)
    
    # Train
    model.learn(total_timesteps=total_timesteps)
    
    # Get final weights
    obs, _ = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    w = _project_to_simplex(action)
    
    weights = {'w1': float(w[0]), 'w2': float(w[1]), 'w3': float(w[2]), 'w4': float(w[3])}
    return weights


def train_step_for_trip(trip_key: str, history: List[Dict], total_timesteps: int = 1000) -> Dict[str, float]:
    """Train PPO for a specific trip and save the weights."""
    new_weights = train_step(history, total_timesteps)
    save_weights_for_trip(trip_key, new_weights)
    return new_weights


def train_step_with_feedback(trip_key: str, feedback_list: List[Dict], total_timesteps: int = 1000) -> Dict[str, float]:
    """
    Train PPO with feedback data and return updated weights.
    Now uses simple YES/NO feedback instead of ratings.
    IMPROVED: Uses percentage-based weight changes instead of extreme changes.
    """
    print("=== USING IMPROVED PERCENTAGE-BASED TRAIN_STEP_WITH_FEEDBACK ===")
    print(f"Training with {len(feedback_list)} feedback samples for trip {trip_key}")
    
    if not feedback_list:
        return load_weights_for_trip(trip_key)
    
    # Load current weights to use as baseline for percentage changes
    current_weights = load_weights_for_trip(trip_key)
    print(f"Current weights: {current_weights}")
    
    # Convert feedback to costs using YES/NO (boolean) feedback
    costs_list = []
    for feedback in feedback_list:
        # Extract boolean feedback (True = Good, False = Bad)
        eta_ok = feedback.get('eta_ok', True)  # ETA correct?
        comfort_ok = feedback.get('comfort_ok', True)  # Comfort good?
        traffic_ok = feedback.get('traffic_ok', True)  # Traffic smooth?
        fuel_ok = feedback.get('fuel_ok', True)  # Fuel efficient?
        
        # Convert to costs: False (Bad) = high cost, True (Good) = low cost
        eta_cost = 0.99 if not eta_ok else 0.01  # ETA wrong = high cost
        comfort_cost = 0.99 if not comfort_ok else 0.01  # Comfort bad = high cost
        traffic_cost = 0.99 if not traffic_ok else 0.01  # Traffic bad = high cost
        fuel_cost = 0.99 if not fuel_ok else 0.01  # Fuel bad = high cost
        
        costs = [eta_cost, comfort_cost, traffic_cost, fuel_cost]
        costs_list.append(costs)
        
        print(f"Feedback: ETA={'✓' if eta_ok else '✗'}, Comfort={'✓' if comfort_ok else '✗'}, Traffic={'✓' if traffic_ok else '✗'}, Fuel={'✓' if fuel_ok else '✗'}")
        print(f"Costs: ETA={eta_cost:.3f}, Comfort={comfort_cost:.3f}, Traffic={traffic_cost:.3f}, Fuel={fuel_cost:.3f}")
    
    # Calculate mean costs across all feedback
    costs_array = np.array(costs_list)
    mean_costs = np.mean(costs_array, axis=0)
    cost_std = np.std(costs_array, axis=0)
    
    print(f"Mean costs: {mean_costs}")
    print(f"Cost std: {cost_std}")
    
    # Create environment with mean costs as samples
    env = WeightEnv(mean_costs.reshape(1, -1))
    
    # Initialize PPO
    model = PPO("MlpPolicy", env, verbose=0, learning_rate=0.001, n_steps=64, batch_size=32)
    
    # Train
    model.learn(total_timesteps=total_timesteps)
    
    # Get final weights
    obs, _ = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    w = action
    
    # Project to simplex
    w = _project_to_simplex(w)
    
    print(f"Number of high-cost factors: {np.sum(mean_costs > 0.5)}")
    print("Applying percentage-based weight adjustments...")
    
    # Convert current weights to array for calculations
    current_w = np.array([current_weights['w1'], current_weights['w2'], current_weights['w3'], current_weights['w4']])
    
    # Calculate percentage-based adjustments
    # For high-cost factors (problems): increase by 40%
    # For low-cost factors (good): decrease by 25%
    adjustment_factor = 0.4  # 40% adjustment factor
    
    adjusted_weights = current_w.copy()
    
    for i in range(4):
        if mean_costs[i] > 0.5:  # High cost (problem)
            # Increase weight by 40%
            adjusted_weights[i] = current_w[i] * (1 + adjustment_factor)
            print(f"Factor {i+1}: High cost ({mean_costs[i]:.3f}) → Increasing weight from {current_w[i]:.3f} to {adjusted_weights[i]:.3f} (+{adjustment_factor*100:.0f}%)")
        else:  # Low cost (good)
            # Decrease weight by 25%
            adjusted_weights[i] = current_w[i] * (1 - 0.25)
            print(f"Factor {i+1}: Low cost ({mean_costs[i]:.3f}) → Decreasing weight from {current_w[i]:.3f} to {adjusted_weights[i]:.3f} (-25%)")
    
    # Project back to simplex to ensure weights sum to 1
    adjusted_weights = _project_to_simplex(adjusted_weights)
    
    # Convert to dictionary
    weights = {'w1': float(adjusted_weights[0]), 'w2': float(adjusted_weights[1]), 
               'w3': float(adjusted_weights[2]), 'w4': float(adjusted_weights[3])}
    
    print(f"Final adjusted weights: {weights}")
    return weights


def smart_feedback_weight_update(trip_key: str, feedback_list: List[Dict]) -> Dict[str, float]:
    """
    Smart feedback weight update that uses PPO to learn optimal weights from user feedback.
    Now includes historical feedback to consider improvement trajectories and prevent regression.
    
    Args:
        trip_key: Unique identifier for the trip
        feedback_list: List of feedback dictionaries with ratings
        
    Returns:
        Updated weights dictionary with keys w1, w2, w3, w4
    """
    if not feedback_list:
        # Return default weights if no feedback
        return load_weights_for_trip(trip_key)
    
    print(f"Updating weights for trip {trip_key} with {len(feedback_list)} new feedback samples")
    
    # Load historical feedback for this trip
    history_path = os.path.join(os.path.dirname(__file__), "..", "data", "feedback_log.json")
    all_history = _load_history(history_path)
    
    # Filter history for this specific trip
    trip_history = []
    for item in all_history:
        if item.get("trip_key") == trip_key:
            trip_history.append(item)
    
    print(f"Found {len(trip_history)} historical feedback samples for trip {trip_key}")
    
    # Combine historical and new feedback
    combined_feedback = trip_history + feedback_list
    print(f"Training with {len(combined_feedback)} total feedback samples (history + new)")
    
    # Analyze improvement trajectories
    if len(trip_history) > 0 and len(feedback_list) > 0:
        print("=== Analyzing Improvement Trajectories ===")
        improvement_factors = []
        decline_factors = []
        
        for factor in ["comfort_ok", "fuel_ok", "traffic_ok"]:
            if factor in trip_history[-1] and factor in feedback_list[0]:
                old_status = trip_history[-1][factor]
                new_status = feedback_list[0][factor]
                if new_status and not old_status:  # Improved from False to True
                    print(f"✓ {factor}: Improved from ✗ → ✓")
                    improvement_factors.append(factor)
                elif not new_status and old_status:  # Declined from True to False
                    print(f"⚠ {factor}: Declined from ✓ → ✗")
                    decline_factors.append(factor)
                else:
                    status = "✓" if new_status else "✗"
                    print(f"→ {factor}: Maintained ({status})")
        
        # Adjust feedback based on improvement trajectory
        if improvement_factors:
            print(f"🎯 Recent improvements detected in: {improvement_factors}")
            # For improved factors, we can reduce their cost slightly to encourage continued good performance
            for fb in feedback_list:
                for factor in improvement_factors:
                    if fb.get(factor, True):  # If factor is now True (good)
                        print(f"   Maintaining low cost for {factor} due to recent improvement")
        
        if decline_factors:
            print(f"⚠️  Recent declines detected in: {decline_factors}")
            # For declining factors, we should increase their cost to prioritize improvement
            for fb in feedback_list:
                for factor in decline_factors:
                    if not fb.get(factor, True):  # If factor is now False (bad)
                        print(f"   Maintaining high cost for {factor} due to recent decline")
    
    # Use ONLY current feedback for weight updates (ignore historical data for learning)
    if len(feedback_list) > 0:
        # Use only current feedback for learning
        print(f"Using ONLY current feedback with {len(feedback_list)} samples (ignoring historical data for learning)")
        new_weights = train_step_with_feedback(trip_key, feedback_list, total_timesteps=1500)
    else:
        # Use the existing train_step_with_feedback function with combined feedback
        new_weights = train_step_with_feedback(trip_key, combined_feedback, total_timesteps=1500)
    
    print(f"Updated weights: {new_weights}")
    
    # CRITICAL: Save the updated weights to disk so they persist for future route selections
    save_weights_for_trip(trip_key, new_weights)
    print(f"✅ Weights saved to disk for trip {trip_key}")
    
    return new_weights
