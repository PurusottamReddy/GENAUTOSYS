import os
import json
from typing import Dict, List

import numpy as np
import pandas as pd
import streamlit as st
import networkx as nx

from core.preprocessing import get_context_vector
from core.rga import load_or_build_graph, generate_routes
from core.transformer import predict_eta
from core.diffusion import sample_congestion
from core import csa, tna
from core.scoring import rank
from core.ppo_optimizer import train_step
from core.ppo_optimizer import _load_history
from core import ppo_optimizer
from importlib import reload as _reload_module


st.set_page_config(page_title="GENAUTOSYS Dashboard", layout="wide", page_icon="🚗")
st.title("GENAUTOSYS — Intelligent Transportation System")

# Persist results across reruns so feedback widgets don't wipe state
if "results" not in st.session_state:
    st.session_state["results"] = None


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


@st.cache_data(show_spinner=False)
def _load_graph():
    return load_or_build_graph()


def _fuel_cost_per_route(routes: List[dict]) -> Dict[str, float]:
    from core.preprocessing import preprocess

    df, _ = preprocess(DATA_DIR)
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


def draw_graph(G: nx.Graph, best_route: dict | None, start: str | None = None, dest: str | None = None):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    # Create a grid layout that looks like a real city
    # Define positions in a 5x6 grid (5 rows, 6 columns)
    pos = {}
    
    # Row 1 (North - Main Avenue): A B C D E F
    pos["A"] = (0, 4); pos["B"] = (1, 4); pos["C"] = (2, 4); pos["D"] = (3, 4); pos["E"] = (4, 4); pos["F"] = (5, 4)
    # Row 2 (Secondary Avenue): G H I J K L
    pos["G"] = (0, 3); pos["H"] = (1, 3); pos["I"] = (2, 3); pos["J"] = (3, 3); pos["K"] = (4, 3); pos["L"] = (5, 3)
    # Row 3 (Central Boulevard): M N O P Q R
    pos["M"] = (0, 2); pos["N"] = (1, 2); pos["O"] = (2, 2); pos["P"] = (3, 2); pos["Q"] = (4, 2); pos["R"] = (5, 2)
    # Row 4 (Secondary Avenue): S T U V W X
    pos["S"] = (0, 1); pos["T"] = (1, 1); pos["U"] = (2, 1); pos["V"] = (3, 1); pos["W"] = (4, 1); pos["X"] = (5, 1)
    # Row 5 (South - Main Avenue): Y Z 1 2 3 4
    pos["Y"] = (0, 0); pos["Z"] = (1, 0); pos["1"] = (2, 0); pos["2"] = (3, 0); pos["3"] = (4, 0); pos["4"] = (5, 0)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Set background color to light gray (like a real map)
    ax.set_facecolor('#f8f9fa')
    fig.patch.set_facecolor('#f8f9fa')
    
    # Draw the base network with different edge styles for different road types
    main_avenues = []
    secondary_streets = []
    express_highways = []
    shortcuts = []
    
    for u, v in G.edges():
        # Classify edges by their weight/type
        weight = G[u][v].get('weight', 1.0)
        if weight >= 2.0:  # Express highways
            express_highways.append((u, v))
        elif weight >= 1.0:  # Main avenues
            main_avenues.append((u, v))
        elif weight >= 0.8:  # Secondary streets
            secondary_streets.append((u, v))
        else:  # Shortcuts and local roads
            shortcuts.append((u, v))
    
    # Draw edges with more realistic styles
    # Express highways (thick red dashed lines)
    nx.draw_networkx_edges(G, pos, edgelist=express_highways, width=6, edge_color='#d32f2f', alpha=0.8, ax=ax, style='--')
    
    # Main avenues (thick blue solid lines)
    nx.draw_networkx_edges(G, pos, edgelist=main_avenues, width=5, edge_color='#1976d2', alpha=0.9, ax=ax)
    
    # Secondary streets (medium green lines)
    nx.draw_networkx_edges(G, pos, edgelist=secondary_streets, width=3, edge_color='#388e3c', alpha=0.7, ax=ax)
    
    # Local roads (thin gray lines)
    nx.draw_networkx_edges(G, pos, edgelist=shortcuts, width=2, edge_color='#757575', alpha=0.5, ax=ax)
    
    # Draw all nodes with better styling
    nx.draw_networkx_nodes(G, pos, node_color="#ffffff", node_size=500, ax=ax, edgecolors='#424242', linewidths=2)
    nx.draw_networkx_labels(G, pos, font_size=11, font_weight='bold', ax=ax, font_color='#212121')

    # Highlight start and destination nodes with better styling
    if start in G.nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=[start], node_color="#4caf50", node_size=700, ax=ax, edgecolors='#2e7d32', linewidths=3)
        # Add start label
        ax.text(pos[start][0], pos[start][1] + 0.3, "START", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#2e7d32')
    
    if dest in G.nodes:
        nx.draw_networkx_nodes(G, pos, nodelist=[dest], node_color="#f44336", node_size=700, ax=ax, edgecolors='#c62828', linewidths=3)
        # Add destination label
        ax.text(pos[dest][0], pos[dest][1] - 0.3, "DEST", ha='center', va='top', fontsize=10, fontweight='bold', color='#c62828')

    # Highlight the optimal route with better styling
    if best_route:
        path = best_route.get("nodes", [])
        if len(path) > 1:
            edges = list(zip(path[:-1], path[1:]))
            # Draw route nodes with special styling
            nx.draw_networkx_nodes(G, pos, nodelist=path, node_color="#ff9800", node_size=600, ax=ax, edgecolors='#e65100', linewidths=2.5)
            # Draw route edges with thick orange line
            nx.draw_networkx_edges(G, pos, edgelist=edges, width=8, edge_color="#ff9800", ax=ax, alpha=0.9)
            
            # Add route direction arrows
            for i, (u, v) in enumerate(edges):
                if i < len(edges) - 1:  # Don't add arrow for last edge
                    mid_x = (pos[u][0] + pos[v][0]) / 2
                    mid_y = (pos[u][1] + pos[v][1]) / 2
                    dx = pos[v][0] - pos[u][0]
                    dy = pos[v][1] - pos[u][1]
                    ax.arrow(mid_x, mid_y, dx*0.1, dy*0.1, head_width=0.1, head_length=0.1, 
                            fc='#e65100', ec='#e65100', alpha=0.8)

    # Add a more professional legend
    legend_elements = [
        patches.Patch(color='#d32f2f', alpha=0.8, label='Express Highway'),
        patches.Patch(color='#1976d2', alpha=0.9, label='Main Avenue'),
        patches.Patch(color='#388e3c', alpha=0.7, label='Secondary Street'),
        patches.Patch(color='#757575', alpha=0.5, label='Local Road'),
        patches.Circle((0, 0), 0.5, color='#4caf50', label='Start Point'),
        patches.Circle((0, 0), 0.5, color='#f44336', label='Destination'),
        patches.Circle((0, 0), 0.5, color='#ff9800', label='Optimal Route'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1), 
              fontsize=10, frameon=True, fancybox=True, shadow=True, framealpha=0.9)
    
    # Set title and labels with better styling
    ax.set_title("GENAUTOSYS City Network", fontsize=18, fontweight='bold', color='#212121', pad=20)
    ax.set_xlabel("East-West Streets", fontsize=14, fontweight='bold', color='#424242')
    ax.set_ylabel("North-South Avenues", fontsize=14, fontweight='bold', color='#424242')
    
    # Add grid with better styling
    ax.grid(True, alpha=0.3, color='#9e9e9e', linestyle='-', linewidth=0.5)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.5, 4.5)
    ax.set_aspect('equal')
    
    # Add some realistic map elements
    # Add traffic light indicators at intersections
    for node in G.nodes():
        if node in ['M', 'N', 'O', 'P', 'Q', 'R']:  # Central boulevard intersections
            ax.text(pos[node][0], pos[node][1] + 0.15, "🚦", ha='center', va='center', fontsize=12)
    
    # Add parking indicators
    for node in ['A', 'F', 'Y', '4']:  # Corner nodes
        ax.text(pos[node][0] - 0.2, pos[node][1] - 0.2, "🅿️", ha='center', va='center', fontsize=10)
    
    # Add bus stop indicators
    for node in ['G', 'H', 'I', 'J', 'K', 'L']:  # Secondary avenue
        ax.text(pos[node][0] + 0.2, pos[node][1] + 0.2, "🚌", ha='center', va='center', fontsize=8)
    
    # Add scale indicator
    ax.text(0.5, -0.3, "Scale: 1 unit = 1 km", ha='center', va='center', fontsize=9, 
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    # Add timestamp
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ax.text(4.5, -0.3, f"Generated: {timestamp}", ha='center', va='center', fontsize=8, 
            bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

    st.pyplot(fig)


with st.sidebar:
    st.header("🎯 Route Configuration")
    st.markdown("### *Input Parameters*")
    
    # Updated node selection for the new grid layout (30 nodes)
    all_nodes = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", 
                 "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", 
                 "Y", "Z", "1", "2", "3", "4"]
    
    st.subheader("📍 Location")
    start = st.selectbox("🚀 Start Point", all_nodes, index=0, help="Select your starting location")
    dest = st.selectbox("🎯 Destination", all_nodes, index=29, help="Select your destination")
    
    st.subheader("🚗 Vehicle & Priority")
    vehicle = st.selectbox("Vehicle Type", ["sedan", "suv", "truck"], index=0, help="Select your vehicle type")
    urgency = st.selectbox("Urgency Level", ["low", "medium", "high", "emergency"], index=1, help="Set your urgency level")
    
    st.subheader("⚙️ Optimization Settings")
    k = st.slider("Top-k Routes", min_value=2, max_value=6, value=3, help="Number of alternative routes to generate")
    
    st.markdown("---")
    run_btn = st.button("🚀 Run GENAUTOSYS", type="primary", use_container_width=True)
    
    if run_btn:
        st.success("✅ Route optimization started!")


if run_btn:
    # Update user_input.json on the fly for demo
    try:
        with open(os.path.join(DATA_DIR, "user_input.json"), "w", encoding="utf-8") as f:
            json.dump({
                "start": start,
                "destination": dest,
                "vehicle_type": vehicle,
                "urgency": urgency,
            }, f, indent=2)
    except Exception:
        pass

    context, dbg = get_context_vector(DATA_DIR)
    G = _load_graph()
    routes = generate_routes(start, dest, G, k=k, data_dir=DATA_DIR)

    eta = predict_eta(context, routes, data_dir=DATA_DIR)
    samples, summary = sample_congestion(context, n_samples=10, horizon_steps=3, data_dir=DATA_DIR)
    csa_scores = csa.score(routes, context, summary, data_dir=DATA_DIR)
    tna_scores = tna.score(routes, context, data_dir=DATA_DIR)
    fuel = _fuel_cost_per_route(routes)

    trip_key = f"{start}_{dest}_{vehicle}_{urgency}"
    # Rank once using default/global weights (back-compat); not used for display
    ranked, breakdown = rank(routes, eta, csa_scores, tna_scores, fuel)

    # Do NOT train on run; use last saved per-trip weights so future users inherit them
    from core.ppo_optimizer import load_weights_for_trip
    new_w = load_weights_for_trip(trip_key)
    ranked2, breakdown2 = rank(routes, eta, csa_scores, tna_scores, fuel, weights=new_w)
    best = ranked2[0]

    # Save results to session state to persist across reruns
    st.session_state["results"] = {
        "ranked2": ranked2,
        "breakdown2": breakdown2,
        "best": best,
        "routes": routes,
        "trip_key": trip_key,
        "start": start,
        "dest": dest,
        "eta": eta,
        "csa_scores": csa_scores,
        "tna_scores": tna_scores,
        "fuel": fuel,
        "weights": new_w,
        "blocked_routes": set(),  # Initialize empty set for blocked routes
    }

# Display persisted results (if any)
results = st.session_state.get("results")
if results:
    best = results["best"]
    ranked2 = results["ranked2"]
    breakdown2 = results["breakdown2"]
    routes = results.get("routes", [])
    trip_key = results.get("trip_key", "")
    start = results.get("start")
    dest = results.get("dest")
    eta = results["eta"]
    csa_scores = results["csa_scores"]
    tna_scores = results["tna_scores"]
    fuel = results["fuel"]
    new_w = results["weights"]

    # Create a professional layout
    st.header("🎯 Route Analysis Results")
    
    # Show blocked route warning if applicable
    blocked_route = results.get("blocked_route")
    blocked_routes = results.get("blocked_routes", set())
    if blocked_route:
        st.warning(f"🚧 **Previous route {blocked_route} was blocked!** New optimal route selected below.")
    
    # Optimal Route Section
    st.subheader("🏆 Optimal Route Selected")
    
    # Make route display more prominent
    route_nodes = best.get("nodes", [])
    route_str = " → ".join(route_nodes) if route_nodes else ""
    
    # Large route display
    st.markdown(f"""
    <div style="background-color: #f0f8ff; padding: 20px; border-radius: 10px; border-left: 5px solid #4CAF50; margin: 20px 0;">
        <h2 style="color: #2E7D32; margin-bottom: 10px;">🚗 <strong>Optimal Route</strong></h2>
        <h1 style="color: #1976D2; font-size: 2.5em; margin: 10px 0; font-weight: bold;">{route_str}</h1>
        <p style="color: #666; font-size: 1.1em; margin: 5px 0;"><strong>Route ID:</strong> {best['route_id']}</p>
        <p style="color: #666; font-size: 1.1em; margin: 5px 0;"><strong>Total Cost:</strong> {breakdown2[best['route_id']]['total']:.4f}</p>
        <p style="color: #666; font-size: 0.9em; margin: 5px 0;"><strong>AI Weights:</strong> ETA: {new_w['w1']:.3f} | Safety: {new_w['w2']:.3f} | Traffic: {new_w['w3']:.3f} | Fuel: {new_w['w4']:.3f}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Remove the separate weights display section

    # Candidates Section
    st.subheader("📊 Route Comparison")
    st.markdown("**Alternative routes ranked by AI optimization:**")
    
    # Create a styled dataframe
    rows = []
    for r in ranked2:
        rid = r["route_id"]
        route_nodes = r.get("nodes", [])
        route_str = " → ".join(route_nodes) if route_nodes else ""
        
        # Add status indicator for blocked routes
        status = ""
        if blocked_route and rid == blocked_route:
            status = "🚧 BLOCKED"
        elif rid == best["route_id"]:
            status = "✅ SELECTED"
        else:
            # Check if this route is in the blocked routes set
            if rid in blocked_routes:
                status = "🚧 BLOCKED"
            else:
                status = "🔄 ALTERNATIVE"
            
        rows.append({
            "Route ID": rid,
            "Path": route_str,
            "Status": status,
            "ETA (min)": round(eta.get(rid, 0.0), 2),
            "Safety Score": round(csa_scores.get(rid, 0.0), 3),
            "Traffic Score": round(tna_scores.get(rid, 0.0), 3),
            "Fuel Cost": round(fuel.get(rid, 0.0), 2),
            "Total Cost": round(breakdown2[rid]["total"], 4),
        })
    
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Network Visualization
    st.subheader("🗺️ City Network Visualization")
    st.markdown("**Interactive city map showing optimal route and network infrastructure:**")
    
    # Create columns for graph and blockage controls
    col1, col2 = st.columns([3, 1])
    
    with col1:
        draw_graph(_load_graph(), best, start=start, dest=dest)
    
    with col2:
        st.markdown("**🚧 Road Blockage**")
        
        # Road blockage button - cycle through all routes sequentially
        if st.button("🚧 Road Blocked!", type="primary", use_container_width=True):
            # Find current route index in the ranked list
            current_index = -1
            for i, route in enumerate(ranked2):
                if route["route_id"] == best["route_id"]:
                    current_index = i
                    break
            
            # Get next route index
            next_index = current_index + 1
            
            if next_index < len(ranked2):
                # Switch to next route
                next_best_route = ranked2[next_index]
                
                # Add current route to blocked routes set
                blocked_routes = st.session_state["results"].get("blocked_routes", set())
                blocked_routes.add(best["route_id"])
                
                # Update the results
                st.session_state["results"]["best"] = next_best_route
                st.session_state["results"]["blocked_route"] = best["route_id"]
                st.session_state["results"]["blocked_routes"] = blocked_routes
                
                st.success(f"🚧 **Road blocked!** Switched from route {best['route_id']} to route {next_best_route['route_id']}.")
                st.rerun()
            else:
                # No more routes available
                st.error("🚧 **No more alternative routes available!** All routes have been exhausted.")
                st.info("💡 **Tip:** Run GENAUTOSYS again to get fresh routes.")
        
        # Show if a route was blocked
        blocked_route = results.get("blocked_route")
        if blocked_route:
            st.markdown("---")
            st.warning(f"⚠️ Route {blocked_route} was blocked")

    # Feedback form and submission
    st.subheader("💬 Feedback")
    st.markdown("**Rate your experience with simple YES/NO questions:**")
    
    col1, col2 = st.columns(2)
    
    with col1:
        eta_ok = st.radio("🚗 **Was ETA accurate?**", ["Yes", "No"], help="Did the estimated arrival time match reality?") == "Yes"
        comfort_ok = st.radio("🛋️ **Was the route comfortable?**", ["Yes", "No"], help="Was the route smooth and comfortable to drive?") == "Yes"
    
    with col2:
        traffic_ok = st.radio("🚦 **Was traffic smooth?**", ["Yes", "No"], help="Was the traffic flow smooth without major delays?") == "Yes"
        fuel_ok = st.radio("⛽ **Was fuel efficiency good?**", ["Yes", "No"], help="Was the route fuel-efficient?") == "Yes"

    if st.button("Submit Feedback", type="primary"):
        # Create feedback using the new YES/NO format
        feedback = {
            "eta_ok": eta_ok,
            "comfort_ok": comfort_ok,
            "traffic_ok": traffic_ok,
            "fuel_ok": fuel_ok,
        }
        
        # Create multiple identical samples for better PPO learning
        feedback_samples = []
        for _ in range(5):  # Create 5 identical samples
            feedback_samples.append(feedback.copy())

        # Save feedback to history
        from core.ppo_optimizer import save_feedback_to_history
        for fb in feedback_samples:
            save_feedback_to_history(trip_key, fb)
        
        # Update weights using the new smart feedback system
        try:
            from core.ppo_optimizer import smart_feedback_weight_update
            new_weights = smart_feedback_weight_update(trip_key, feedback_samples)
            
            # Update the results with new weights
            st.session_state["results"]["weights"] = new_weights
            
            # Show success message with new weights
            st.success("✅ **Feedback submitted successfully!**")
            st.info(f"""
            **Updated AI Weights:**
            - 🚗 ETA: {new_weights['w1']:.3f}
            - 🛋️ Safety/Comfort: {new_weights['w2']:.3f}
            - 🚦 Traffic: {new_weights['w3']:.3f}
            - ⛽ Fuel: {new_weights['w4']:.3f}
            """)
            
            # Show what the feedback means
            st.markdown("**📊 Feedback Analysis:**")
            feedback_summary = []
            if not eta_ok:
                feedback_summary.append("🚗 ETA accuracy needs improvement")
            if not comfort_ok:
                feedback_summary.append("🛋️ Route comfort needs improvement")
            if not traffic_ok:
                feedback_summary.append("🚦 Traffic flow needs improvement")
            if not fuel_ok:
                feedback_summary.append("⛽ Fuel efficiency needs improvement")
            
            if feedback_summary:
                st.warning("**Areas for improvement:**")
                for item in feedback_summary:
                    st.write(f"• {item}")
            else:
                st.success("🎉 **All aspects were satisfactory!**")
                
        except Exception as e:
            st.error(f"Failed to update weights from feedback: {e}")
else:
    st.info("🎯 **Ready to optimize your route!** Set your parameters in the sidebar and click 'Run GENAUTOSYS' to get started.")


