import json
from dataclasses import dataclass
from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


@dataclass
class Context:
    features: np.ndarray
    feature_names: List[str]
    metadata: Dict[str, Any]


def _load_csv_json(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    traffic = pd.read_csv(f"{data_dir}/traffic_data.csv")
    weather = pd.read_csv(f"{data_dir}/weather_data.csv")
    incidents = pd.read_json(f"{data_dir}/incident_data.json")
    events = pd.read_json(f"{data_dir}/event_data.json")
    with open(f"{data_dir}/user_input.json", "r", encoding="utf-8") as f:
        user_input = json.load(f)

    # Parse times
    for df in [traffic, weather]:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    for df in [incidents, events]:
        df["time"] = pd.to_datetime(df["time"])

    return traffic, weather, incidents, events, user_input


def _kalman_1d(values: np.ndarray, R: float = 0.01, Q: float = 0.001) -> np.ndarray:
    # Simple scalar Kalman filter for smoothing
    n = len(values)
    x_est = np.zeros(n)
    P = 1.0
    x_est[0] = values[0]
    for k in range(1, n):
        # Predict
        x_pred = x_est[k - 1]
        P = P + Q
        # Update
        K = P / (P + R)
        x_est[k] = x_pred + K * (values[k] - x_pred)
        P = (1 - K) * P
    return x_est


def preprocess(data_dir: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    traffic, weather, incidents, events, user_input = _load_csv_json(data_dir)

    # Merge traffic with weather by approximate zone mapping
    # Simple mapping: road_id prefix maps to zones
    def map_zone(road_id: str) -> str:
        if road_id.startswith("R_A") or road_id.startswith("R_H"):
            return "north"
        if road_id.startswith("R_B") or road_id.startswith("R_C") or road_id.startswith("R_D"):
            return "central"
        return "south"

    traffic["zone"] = traffic["road_id"].apply(map_zone)
    merged = pd.merge(
        traffic,
        weather,
        left_on=["timestamp", "zone"],
        right_on=["timestamp", "zone"],
        how="left",
    )

    # Aggregate incidents by road and nearest minute bucket
    incidents["timestamp"] = incidents["time"].dt.floor("10min")
    inc_agg = (
        incidents.groupby(["timestamp", "road_id"])['severity']
        .mean()
        .reset_index()
        .rename(columns={"severity": "incident_severity"})
    )
    merged["timestamp_floor"] = merged["timestamp"].dt.floor("10min")
    merged = pd.merge(
        merged,
        inc_agg,
        left_on=["timestamp_floor", "road_id"],
        right_on=["timestamp", "road_id"],
        how="left",
    )
    merged.drop(columns=["timestamp_y"], inplace=True)
    merged.rename(columns={"timestamp_x": "timestamp"}, inplace=True)
    merged["incident_severity"].fillna(0.0, inplace=True)

    # Event intensity by zone/time bucket
    events["timestamp"] = events["time"].dt.floor("10min")
    evt_agg = (
        events.groupby(["timestamp", "zone"]).size().reset_index(name="event_count")
    )
    merged = pd.merge(
        merged,
        evt_agg,
        left_on=["timestamp_floor", "zone"],
        right_on=["timestamp", "zone"],
        how="left",
    )
    merged.drop(columns=["timestamp_y"], inplace=True)
    merged.rename(columns={"timestamp_x": "timestamp"}, inplace=True)
    merged["event_count"].fillna(0, inplace=True)

    # Smooth noisy columns
    merged = merged.sort_values(["road_id", "timestamp"]).reset_index(drop=True)
    merged["congestion_smoothed"] = (
        merged.groupby("road_id")["congestion_level"].transform(lambda x: _kalman_1d(x.to_numpy()))
    )
    merged["eta_smoothed"] = (
        merged.groupby("road_id")["eta_minutes"].transform(lambda x: _kalman_1d(x.to_numpy()))
    )

    # Normalize selected features
    feature_cols = [
        "congestion_smoothed",
        "eta_smoothed",
        "rain",
        "visibility",
        "incident_severity",
        "event_count",
    ]
    scaler = MinMaxScaler()
    merged[feature_cols] = scaler.fit_transform(merged[feature_cols])

    metadata = {
        "user_input": user_input,
        "scaler_feature_cols": feature_cols,
    }

    return merged, metadata


def get_context_vector(data_dir: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    df, metadata = preprocess(data_dir)
    # Build context as recent snapshot aggregates per zone
    latest_ts = df["timestamp"].max()
    recent = df[df["timestamp"] == latest_ts]

    agg = recent.groupby("zone")[metadata["scaler_feature_cols"]].mean().reset_index()
    feature_names = [
        f"{zone}_{col}" for zone in agg["zone"].tolist() for col in metadata["scaler_feature_cols"]
    ]
    features = agg.drop(columns=["zone"]).to_numpy().flatten().astype(np.float32)

    # Fuel estimate proxy by congestion and event_count (normalized already)
    fuel_proxy = float(
        recent["congestion_smoothed"].mean() * 0.7 + recent["event_count"].mean() * 0.3
    )

    context = {
        "features": features,
        "feature_names": feature_names,
        "latest_timestamp": str(latest_ts),
        "fuel_proxy": fuel_proxy,
        "user_input": metadata["user_input"],
    }

    # Return context dict and a recent snapshot for debugging
    debug_df = recent[[
        "timestamp",
        "road_id",
        "zone",
        "congestion_level",
        "eta_minutes",
        "congestion_smoothed",
        "eta_smoothed",
        "rain",
        "visibility",
        "incident_severity",
        "event_count",
    ]].copy()

    return context, debug_df


