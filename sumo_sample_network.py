#!/usr/bin/env python3
"""
Generate a sample SUMO network with random roads and multiple vehicles
"""

import os
import random
import math

def generate_random_network():
    """Generate a random network with multiple intersections"""
    
    # Create sumo directory
    os.makedirs("sumo", exist_ok=True)
    
    # Generate random nodes (intersections)
    nodes = []
    node_id = 0
    
    # Create a grid-like but randomized network
    for row in range(6):
        for col in range(6):
            # Add some randomness to positions
            x = col * 1000 + random.randint(-200, 200)
            y = row * 1000 + random.randint(-200, 200)
            nodes.append((f"N{node_id}", x, y))
            node_id += 1
    
    # Generate random edges (roads)
    edges = []
    edge_id = 0
    
    # Connect nodes in a grid pattern with some random connections
    for i, (node_id, x, y) in enumerate(nodes):
        row = i // 6
        col = i % 6
        
        # Connect to right neighbor
        if col < 5:
            right_node = nodes[i + 1]
            length = math.sqrt((right_node[1] - x)**2 + (right_node[2] - y)**2)
            edges.append((f"E{edge_id}", node_id, right_node[0], length, random.choice([30, 40, 50])))
            edge_id += 1
        
        # Connect to bottom neighbor
        if row < 5:
            bottom_node = nodes[i + 6]
            length = math.sqrt((bottom_node[1] - x)**2 + (bottom_node[2] - y)**2)
            edges.append((f"E{edge_id}", node_id, bottom_node[0], length, random.choice([30, 40, 50])))
            edge_id += 1
        
        # Add some diagonal connections for variety
        if random.random() < 0.3 and col < 5 and row < 5:
            diagonal_node = nodes[i + 7]
            length = math.sqrt((diagonal_node[1] - x)**2 + (diagonal_node[2] - y)**2)
            edges.append((f"E{edge_id}", node_id, diagonal_node[0], length, random.choice([25, 35, 45])))
            edge_id += 1
    
    return nodes, edges

def create_sumo_files(nodes, edges):
    """Create SUMO configuration files"""
    
    # Create nodes file
    with open("sumo/random_network.nod.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<nodes>\n')
        for node_id, x, y in nodes:
            f.write(f'  <node id="{node_id}" x="{x:.1f}" y="{y:.1f}" type="priority"/>\n')
        f.write('</nodes>\n')
    
    # Create edges file
    with open("sumo/random_network.edg.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<edges>\n')
        for edge_id, from_node, to_node, length, speed in edges:
            f.write(f'  <edge id="{edge_id}" from="{from_node}" to="{to_node}" priority="3" speed="{speed}" length="{length:.1f}"/>\n')
        f.write('</edges>\n')
    
    # Create routes file with multiple vehicles using proper edge IDs
    with open("sumo/random_routes.rou.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes>\n')
        
        # Define vehicle types
        f.write('  <vType id="car" accel="2.0" decel="4.5" length="4.5" speedDev="0.1" speedFactor="1.0"/>\n')
        f.write('  <vType id="suv" accel="1.8" decel="4.0" length="5.0" speedDev="0.15" speedFactor="1.1"/>\n')
        f.write('  <vType id="truck" accel="1.5" decel="3.5" length="8.0" speedDev="0.2" speedFactor="0.9"/>\n')
        f.write('  <vType id="bus" accel="1.2" decel="3.0" length="12.0" speedDev="0.1" speedFactor="0.8"/>\n')
        f.write('  <vType id="motorcycle" accel="3.0" decel="6.0" length="2.5" speedDev="0.2" speedFactor="1.2"/>\n')
        
        # Generate random routes for multiple vehicles using existing edges
        vehicle_id = 0
        for _ in range(20):  # 20 vehicles
            # Random start and end nodes
            start_node = random.choice(nodes)[0]
            end_node = random.choice(nodes)[0]
            
            if start_node != end_node:
                # Find a path using existing edges
                route_edges = find_path_using_edges(start_node, end_node, edges)
                
                if route_edges:
                    route_id = f"route_{vehicle_id}"
                    edge_list = " ".join(route_edges)
                    f.write(f'  <route id="{route_id}" edges="{edge_list}"/>\n')
                    
                    # Random vehicle type
                    vtype = random.choice(["car", "suv", "truck", "bus", "motorcycle"])
                    
                    # Random departure time
                    depart = random.randint(0, 60)
                    
                    f.write(f'  <vehicle id="veh{vehicle_id}" type="{vtype}" route="{route_id}" depart="{depart}" departSpeed="max"/>\n')
                    vehicle_id += 1
        
        f.write('</routes>\n')
    
    # Create SUMO configuration file
    with open("sumo/random_network.sumocfg", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<configuration>\n')
        f.write('  <input>\n')
        f.write('    <net-file value="sumo/random_network.net.xml"/>\n')
        f.write('    <route-files value="sumo/random_routes.rou.xml"/>\n')
        f.write('  </input>\n')
        f.write('  <time>\n')
        f.write('    <begin value="0"/>\n')
        f.write('    <end value="300"/>\n')
        f.write('    <step-length value="0.5"/>\n')
        f.write('  </time>\n')
        f.write('  <processing>\n')
        f.write('    <time-to-teleport value="-1"/>\n')
        f.write('  </processing>\n')
        f.write('  <report>\n')
        f.write('    <verbose value="true"/>\n')
        f.write('    <no-step-log value="true"/>\n')
        f.write('  </report>\n')
        f.write('</configuration>\n')
    
    # Create Python control script
    with open("sumo/run_random_simulation.py", "w", encoding="utf-8") as f:
        f.write('''#!/usr/bin/env python3
"""
Run the random network SUMO simulation
"""

import os
import sys
import time

try:
    import traci
    print("✅ TraCI imported successfully")
except ImportError:
    print("❌ TraCI not available. Install SUMO with Python bindings.")
    sys.exit(1)

def run_simulation():
    """Run SUMO simulation with TraCI control"""
    
    # Start SUMO
    sumo_binary = "sumo-gui"  # Use GUI for visualization
    sumo_cmd = [sumo_binary, "-c", "random_network.sumocfg"]
    
    try:
        traci.start(sumo_cmd)
        print("🚗 SUMO simulation started!")
        
        step = 0
        while step < 300:  # Run for 300 steps
            traci.simulationStep()
            
            # Get vehicle information every 10 steps
            if step % 10 == 0:
                vehicle_count = traci.vehicle.getIDCount()
                print(f"Step {step}: {vehicle_count} vehicles active")
                
                # Show some vehicle positions
                if vehicle_count > 0:
                    vehicles = traci.vehicle.getIDList()[:3]  # First 3 vehicles
                    for veh_id in vehicles:
                        try:
                            pos = traci.vehicle.getPosition(veh_id)
                            speed = traci.vehicle.getSpeed(veh_id)
                            print(f"  {veh_id}: pos=({pos[0]:.1f}, {pos[1]:.1f}), speed={speed:.1f} m/s")
                        except:
                            pass
            
            step += 1
            time.sleep(0.1)  # Slow down for visualization
        
        print("🏁 Simulation completed!")
        
    except Exception as e:
        print(f"❌ Error running simulation: {e}")
    finally:
        traci.close()

if __name__ == "__main__":
    run_simulation()
''')

def find_path_using_edges(start_node, end_node, edges):
    """Find a simple path between two nodes using existing edges"""
    # Create a simple graph representation
    graph = {}
    for edge_id, from_node, to_node, _, _ in edges:
        if from_node not in graph:
            graph[from_node] = []
        graph[from_node].append((to_node, edge_id))
    
    # Simple BFS to find a path
    if start_node not in graph or end_node not in graph:
        return None
    
    # Try to find a direct edge first
    for edge_id, from_node, to_node, _, _ in edges:
        if from_node == start_node and to_node == end_node:
            return [edge_id]
    
    # Try to find a 2-hop path
    for edge_id1, from_node1, to_node1, _, _ in edges:
        if from_node1 == start_node:
            for edge_id2, from_node2, to_node2, _, _ in edges:
                if from_node2 == to_node1 and to_node2 == end_node:
                    return [edge_id1, edge_id2]
    
    # If no path found, return a random single edge
    available_edges = [edge_id for edge_id, _, _, _, _ in edges]
    if available_edges:
        return [random.choice(available_edges)]
    
    return None

def main():
    """Generate and set up the random SUMO network"""
    print("🚗 Generating random SUMO network...")
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Generate network
    nodes, edges = generate_random_network()
    
    # Create SUMO files
    create_sumo_files(nodes, edges)
    
    print(f"✅ Generated {len(nodes)} nodes and {len(edges)} edges")
    print("📁 Files created in sumo/ directory:")
    print("  - random_network.nod.xml (nodes)")
    print("  - random_network.edg.xml (edges)")
    print("  - random_routes.rou.xml (routes)")
    print("  - random_network.sumocfg (configuration)")
    print("  - run_random_simulation.py (control script)")
    
    print("\n🔧 Next steps:")
    print("1. Build network: netconvert --node-files random_network.nod.xml --edge-files random_network.edg.xml --output-file random_network.net.xml")
    print("2. Run simulation: python run_random_simulation.py")
    print("3. Or use SUMO GUI: sumo-gui -c random_network.sumocfg")

if __name__ == "__main__":
    main()
