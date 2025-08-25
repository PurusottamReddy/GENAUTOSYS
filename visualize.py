from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import cm, colors as mpl_colors


RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def build_edge_color_list(G: nx.Graph, road_to_congestion: Optional[Dict[str, float]] = None, cmap_name: str = "OrRd", default_congestion: float = 0.3):
    cmap = cm.get_cmap(cmap_name)
    norm = mpl_colors.Normalize(vmin=0.0, vmax=1.0)
    color_list: List = []
    for u, v, data in G.edges(data=True):
        rid = data.get("road_id", f"R_{u}_{v}")
        c = float(default_congestion if road_to_congestion is None else road_to_congestion.get(rid, default_congestion))
        color_list.append(cmap(norm(np.clip(c, 0.0, 1.0))))
    return color_list


def get_layout(G: nx.Graph, seed: int = RANDOM_SEED):
    return nx.spring_layout(G, seed=seed)


def overlay_route(G: nx.Graph, route_nodes: List[str], pos: Dict, *, node_color: str = "#4CAF50", edge_color: str = "#FF5722", width: float = 3.0, ax=None):
    if ax is None:
        ax = plt.gca()
    edges = list(zip(route_nodes[:-1], route_nodes[1:]))
    nx.draw_networkx_nodes(G, pos, nodelist=route_nodes, node_color=node_color, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=edge_color, width=width, ax=ax)
    return ax


def plot_network(
    G: nx.Graph,
    *,
    road_to_congestion: Optional[Dict[str, float]] = None,
    route_nodes: Optional[List[str]] = None,
    pos: Optional[Dict] = None,
    title: Optional[str] = None,
    figsize: Tuple[int, int] = (7, 5),
):
    if pos is None:
        pos = get_layout(G)
    fig, ax = plt.subplots(figsize=figsize)
    edge_colors = build_edge_color_list(G, road_to_congestion)
    nx.draw(G, pos, with_labels=True, node_color="#e0e0e0", edge_color=edge_colors, width=1.6, ax=ax)
    if route_nodes:
        overlay_route(G, route_nodes, pos, ax=ax)
    if title:
        ax.set_title(title)
    return fig, ax


def road_congestion_from_df(df) -> Dict[str, float]:
    """Helper to build {road_id: congestion} map from a preprocessed latest-snapshot DataFrame."""
    if "timestamp" not in df.columns or "road_id" not in df.columns:
        return {}
    latest = df[df["timestamp"] == df["timestamp"].max()]
    if "congestion_smoothed" in latest.columns:
        vals = latest[["road_id", "congestion_smoothed"]]
    else:
        vals = latest[["road_id", "congestion_level"]]
    return {str(r): float(c) for r, c in zip(vals["road_id"], vals.iloc[:, 1])}


