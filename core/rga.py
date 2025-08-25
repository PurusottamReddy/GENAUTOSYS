from typing import List, Tuple, Optional, Dict, Any
import networkx as nx
import os
from .preprocessing import preprocess


def build_toy_graph() -> nx.Graph:
    G = nx.Graph()
    
    # Create a realistic city grid layout
    # Nodes arranged in a 5x6 grid (30 nodes total, using A-Z + 4 more)
    # This creates a more organized, city-like structure
    
    # Define nodes in a grid pattern (5 rows x 6 columns)
    # Row 1: A B C D E F
    # Row 2: G H I J K L  
    # Row 3: M N O P Q R
    # Row 4: S T U V W X
    # Row 5: Y Z 1 2 3 4
    
    nodes = [
        # Row 1 (North - Main Avenue)
        "A", "B", "C", "D", "E", "F",
        # Row 2 (Secondary Avenue)
        "G", "H", "I", "J", "K", "L",
        # Row 3 (Central Avenue)
        "M", "N", "O", "P", "Q", "R",
        # Row 4 (Secondary Avenue)
        "S", "T", "U", "V", "W", "X",
        # Row 5 (South - Main Avenue)
        "Y", "Z", "1", "2", "3", "4"
    ]
    G.add_nodes_from(nodes)

    # Define edges to create a realistic city grid
    edges = []
    
    # 1. MAIN NORTH-SOUTH AVENUES (6 lanes, high capacity)
    # Avenue 1: A-G-M-S-Y
    edges.extend([("A", "G", 1.0), ("G", "M", 1.0), ("M", "S", 1.0), ("S", "Y", 1.0)])
    # Avenue 2: B-H-N-T-Z  
    edges.extend([("B", "H", 1.0), ("H", "N", 1.0), ("N", "T", 1.0), ("T", "Z", 1.0)])
    # Avenue 3: C-I-O-U-1
    edges.extend([("C", "I", 1.0), ("I", "O", 1.0), ("O", "U", 1.0), ("U", "1", 1.0)])
    # Avenue 4: D-J-P-V-2
    edges.extend([("D", "J", 1.0), ("J", "P", 1.0), ("P", "V", 1.0), ("V", "2", 1.0)])
    # Avenue 5: E-K-Q-W-3
    edges.extend([("E", "K", 1.0), ("K", "Q", 1.0), ("Q", "W", 1.0), ("W", "3", 1.0)])
    # Avenue 6: F-L-R-X-4
    edges.extend([("F", "L", 1.0), ("L", "R", 1.0), ("R", "X", 1.0), ("X", "4", 1.0)])
    
    # 2. MAIN EAST-WEST STREETS (4 lanes, medium capacity)
    # Street 1: A-B-C-D-E-F (North Main Street)
    edges.extend([("A", "B", 0.8), ("B", "C", 0.8), ("C", "D", 0.8), ("D", "E", 0.8), ("E", "F", 0.8)])
    # Street 2: G-H-I-J-K-L (North Secondary)
    edges.extend([("G", "H", 0.7), ("H", "I", 0.7), ("I", "J", 0.7), ("J", "K", 0.7), ("K", "L", 0.7)])
    # Street 3: M-N-O-P-Q-R (Central Boulevard)
    edges.extend([("M", "N", 0.9), ("N", "O", 0.9), ("O", "P", 0.9), ("P", "Q", 0.9), ("Q", "R", 0.9)])
    # Street 4: S-T-U-V-W-X (South Secondary)
    edges.extend([("S", "T", 0.7), ("T", "U", 0.7), ("U", "V", 0.7), ("V", "W", 0.7), ("W", "X", 0.7)])
    # Street 5: Y-Z-1-2-3-4 (South Main Street)
    edges.extend([("Y", "Z", 0.8), ("Z", "1", 0.8), ("1", "2", 0.8), ("2", "3", 0.8), ("3", "4", 0.8)])
    
    # 3. EXPRESS HIGHWAYS (bypass routes)
    # Diagonal Express 1: A-O-4 (Northwest to Southeast)
    edges.extend([("A", "O", 2.5), ("O", "4", 2.5)])
    # Diagonal Express 2: F-M-Y (Northeast to Southwest)  
    edges.extend([("F", "M", 2.3), ("M", "Y", 2.3)])
    # Ring Road: A-F-4-Y-A (Perimeter)
    edges.extend([("A", "F", 2.0), ("F", "4", 2.0), ("4", "Y", 2.0), ("Y", "A", 2.0)])
    
    # 4. SHORTCUTS AND CONNECTORS (2 lanes, local access)
    # Shortcuts between parallel streets
    edges.extend([
        ("B", "G", 0.6), ("C", "H", 0.6), ("D", "I", 0.6), ("E", "J", 0.6),  # Row 1-2
        ("G", "N", 0.6), ("H", "O", 0.6), ("I", "P", 0.6), ("J", "Q", 0.6), ("K", "R", 0.6),  # Row 2-3
        ("M", "T", 0.6), ("N", "U", 0.6), ("O", "V", 0.6), ("P", "W", 0.6), ("Q", "X", 0.6),  # Row 3-4
        ("S", "Z", 0.6), ("T", "1", 0.6), ("U", "2", 0.6), ("V", "3", 0.6), ("W", "4", 0.6),  # Row 4-5
    ])
    
    # 5. PEDESTRIAN BRIDGES AND TUNNELS (very short connections)
    edges.extend([
        ("C", "O", 0.4),  # Central crossing
        ("H", "P", 0.4),  # Secondary crossing
        ("I", "Q", 0.4),  # Secondary crossing
    ])
    
    # Add all edges to the graph
    for u, v, w in edges:
        G.add_edge(u, v, weight=w, road_id=f"R_{u}_{v}")

    return G


def route_length(G: nx.Graph, path: List[str]) -> float:
    length = 0.0
    for u, v in zip(path[:-1], path[1:]):
        length += G[u][v].get("weight", 1.0)
    return length


def generate_routes(start: str, dest: str, graph: nx.Graph, k: int = 3, data_dir: str = "data", alpha: float = 1.0) -> List[Dict[str, Any]]:
    """
    Generate top-k routes using congestion-aware edge costs.

    cost(edge) = base_weight * (1 + alpha * congestion_edge)

    Returns list of dicts per route:
      {
        'route_id': str,
        'nodes': [str,...],
        'edges': [str road_id,...],
        'base_distance': float,  # sum of base weights
        'cost': float            # sum of congestion-aware costs
      }
    """
    # Build congestion-aware edge costs from latest snapshot
    df, _ = preprocess(data_dir)
    latest_ts = df["timestamp"].max()
    recent = df[df["timestamp"] == latest_ts][["road_id", "congestion_smoothed"]]
    road_to_cong = {r: float(c) for r, c in zip(recent["road_id"], recent["congestion_smoothed"])}

    H = graph.copy()
    for u, v, data in H.edges(data=True):
        base_w = float(data.get("weight", 1.0))
        rid = data.get("road_id", f"R_{u}_{v}")
        cong = road_to_cong.get(rid, 0.3)
        data["cost"] = base_w * (1.0 + alpha * cong)

    # Use a more efficient approach for large networks
    # First, try to get the shortest path
    try:
        shortest_path = nx.shortest_path(H, start, dest, weight="cost")
        paths = [shortest_path]
    except nx.NetworkXNoPath:
        # If no path exists, return empty list
        return []

    # For additional paths, use a modified approach
    # Remove some edges from the shortest path and find alternative routes
    if k > 1:
        # Try removing different edges from the shortest path to find alternatives
        for i in range(len(shortest_path) - 1):
            if len(paths) >= k:
                break
            
            # Create a copy of the graph and remove one edge from the shortest path
            H_alt = H.copy()
            u, v = shortest_path[i], shortest_path[i + 1]
            if H_alt.has_edge(u, v):
                H_alt.remove_edge(u, v)
                
                try:
                    alt_path = nx.shortest_path(H_alt, start, dest, weight="cost")
                    if alt_path not in paths:
                        paths.append(alt_path)
                except nx.NetworkXNoPath:
                    continue

    # If we still need more paths, try using different weight combinations
    if len(paths) < k:
        # Try with different alpha values to get different route preferences
        for alt_alpha in [0.5, 1.5, 2.0]:
            if len(paths) >= k:
                break
                
            H_alt = graph.copy()
            for u, v, data in H_alt.edges(data=True):
                base_w = float(data.get("weight", 1.0))
                rid = data.get("road_id", f"R_{u}_{v}")
                cong = road_to_cong.get(rid, 0.3)
                data["cost"] = base_w * (1.0 + alt_alpha * cong)
            
            try:
                alt_path = nx.shortest_path(H_alt, start, dest, weight="cost")
                if alt_path not in paths:
                    paths.append(alt_path)
            except nx.NetworkXNoPath:
                continue

    def compute_base_distance(nodes: List[str]) -> float:
        total = 0.0
        for a, b in zip(nodes[:-1], nodes[1:]):
            total += float(graph[a][b].get("weight", 1.0))
        return total

    def compute_cost(nodes: List[str]) -> float:
        total = 0.0
        for a, b in zip(nodes[:-1], nodes[1:]):
            total += float(H[a][b].get("cost", H[a][b].get("weight", 1.0)))
        return total

    def nodes_to_edges(nodes: List[str]) -> List[str]:
        out: List[str] = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            out.append(H[a][b].get("road_id", f"R_{a}_{b}"))
        return out

    routes: List[Dict[str, Any]] = []
    for i, p in enumerate(paths[:k]):
        routes.append({
            "route_id": f"R{i+1}",
            "nodes": p,
            "edges": nodes_to_edges(p),
            "base_distance": compute_base_distance(p),
            "cost": compute_cost(p),
        })
    return routes


def load_or_build_graph(graph_path: Optional[str] = None) -> nx.Graph:
    if graph_path and os.path.exists(graph_path):
        try:
            return nx.read_gpickle(graph_path)
        except Exception:
            pass
    # Fallback to toy graph
    return build_toy_graph()


