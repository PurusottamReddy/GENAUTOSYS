from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from .preprocessing import preprocess


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def _compute_base_congestion_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    latest_ts = df["timestamp"].max()
    recent = df[df["timestamp"] == latest_ts][["road_id", "zone", "congestion_smoothed"]].copy()
    # Already normalized [0,1]
    return recent.reset_index(drop=True)


def _sample_noise(num_roads: int, num_steps: int, zone_bias: float = 0.05, road_vol: float = 0.08) -> np.ndarray:
    # Simple Gaussian noise with small zone bias term applied later
    noise = np.random.normal(loc=0.0, scale=road_vol, size=(num_steps, num_roads))
    return noise.astype(np.float32)


def sample_congestion(context: Dict, n_samples: int = 10, horizon_steps: int = 3, data_dir: str = "GENAUTOSYS/data") -> Tuple[List[pd.DataFrame], Dict[str, pd.DataFrame]]:
    """
    Monte Carlo sampler producing future congestion scenarios based on the latest normalized smoothed
    congestion per road. Adds Gaussian noise and simple zone-level bias.

    Returns:
      - samples: list of DataFrames (step x roads) with columns: road_id, step, congestion
      - summary: dict with keys {"mean", "q10", "q90", "risk_zones"}
    """
    df, _ = preprocess(data_dir)
    base = _compute_base_congestion_snapshot(df)
    road_ids = base["road_id"].tolist()
    zones = base["zone"].tolist()
    base_vals = base["congestion_smoothed"].to_numpy(dtype=np.float32)

    num_roads = len(road_ids)
    samples: List[pd.DataFrame] = []

    # Zone-level biases based on context features if available
    zone_unique = sorted(set(zones))
    zone_to_bias = {z: 0.0 for z in zone_unique}
    # Use context features matching pattern "{zone}_congestion_smoothed" if present
    if "feature_names" in context and "features" in context:
        fnames = context["feature_names"]
        feats = context["features"]
        for z in zone_unique:
            # average over any features of that zone as small bias
            idxs = [i for i, n in enumerate(fnames) if n.startswith(f"{z}_")]
            if idxs:
                zone_to_bias[z] = float(np.clip(np.mean(feats[idxs]) - 0.5, -0.1, 0.1))

    for s in range(n_samples):
        noise = _sample_noise(num_roads=num_roads, num_steps=horizon_steps)
        steps: List[pd.DataFrame] = []
        last = base_vals.copy()
        for t in range(horizon_steps):
            step_vals = last + noise[t]
            # Apply zone bias
            for i, z in enumerate(zones):
                step_vals[i] = np.clip(step_vals[i] + zone_to_bias.get(z, 0.0), 0.0, 1.0)
            df_step = pd.DataFrame({
                "step": t,
                "road_id": road_ids,
                "zone": zones,
                "congestion": step_vals,
            })
            steps.append(df_step)
            last = step_vals
        sample_df = pd.concat(steps, ignore_index=True)
        samples.append(sample_df)

    # Summary statistics
    concat = pd.concat(samples, keys=range(n_samples), names=["sample", "row"]).reset_index(level="sample").reset_index(drop=True)
    grp = concat.groupby(["step", "zone"])  # zone-level risk
    mean_df = grp["congestion"].mean().reset_index(name="mean")
    q10_df = grp["congestion"].quantile(0.10).reset_index(name="q10")
    q90_df = grp["congestion"].quantile(0.90).reset_index(name="q90")
    summary = mean_df.merge(q10_df, on=["step", "zone"]).merge(q90_df, on=["step", "zone"])  # type: ignore[arg-type]

    # Define risk zones where q90 exceeds 0.7
    risk = summary[summary["q90"] >= 0.7].copy()

    summary_dict = {
        "mean": mean_df,
        "q10": q10_df,
        "q90": q90_df,
        "risk_zones": risk,
    }

    # TODO: Replace Monte Carlo with conditional diffusion model conditioned on context and route features.

    return samples, summary_dict


