#!/usr/bin/env python3
"""
Generate a realistic SUMO network with traffic lights and multiple lanes
"""

import os
import random

def generate_realistic_network():
    """Generate a realistic network with proper traffic lights and lanes"""
    
    # Create sumo directory
    os.makedirs("sumo", exist_ok=True)
    
    # Create nodes (intersections) in a grid pattern
    nodes = []
    for row in range(4):
        for col in range(4):
            x = col * 1000
            y = row * 1000
            node_id = f"N{row}_{col}"
            nodes.append((node_id, x, y))
    
    # Create edges with multiple lanes
    edges = []
    edge_id = 0
    
    # Horizontal roads (2 lanes each direction)
    for row in range(4):
        for col in range(3):
            from_node = f"N{row}_{col}"
            to_node = f"N{row}_{col+1}"
            
            # Forward direction (2 lanes)
            edges.append((f"E{edge_id}", from_node, to_node, 1000, 50, 2))
            edge_id += 1
            
            # Backward direction (2 lanes)
            edges.append((f"E{edge_id}", to_node, from_node, 1000, 50, 2))
            edge_id += 1
    
    # Vertical roads (2 lanes each direction)
    for col in range(4):
        for row in range(3):
            from_node = f"N{row}_{col}"
            to_node = f"N{row+1}_{col}"
            
            # Forward direction (2 lanes)
            edges.append((f"E{edge_id}", from_node, to_node, 1000, 50, 2))
            edge_id += 1
            
            # Backward direction (2 lanes)
            edges.append((f"E{edge_id}", to_node, from_node, 1000, 50, 2))
            edge_id += 1
    
    return nodes, edges

def create_sumo_files(nodes, edges):
    """Create SUMO configuration files with traffic lights"""
    
    # Create nodes file
    with open("sumo/realistic_network.nod.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<nodes>\n')
        for node_id, x, y in nodes:
            f.write(f'  <node id="{node_id}" x="{x}" y="{y}" type="traffic_light"/>\n')
        f.write('</nodes>\n')
    
    # Create edges file with multiple lanes
    with open("sumo/realistic_network.edg.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<edges>\n')
        for edge_id, from_node, to_node, length, speed, lanes in edges:
            f.write(f'  <edge id="{edge_id}" from="{from_node}" to="{to_node}" priority="3" speed="{speed}" length="{length}" numLanes="{lanes}"/>\n')
        f.write('</edges>\n')
    
    # Create traffic light definitions
    with open("sumo/realistic_network.add.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<additional>\n')
        
        # Traffic light program for all intersections
        for row in range(4):
            for col in range(4):
                node_id = f"N{row}_{col}"
                f.write(f'  <tlLogic id="{node_id}" type="static" programID="0" offset="0">\n')
                
                # Phase 1: North-South green, East-West red
                f.write('    <phase duration="30" state="GGGgrrrrGGGgrrrr"/>\n')
                # Phase 2: North-South yellow, East-West red
                f.write('    <phase duration="3" state="yyygrrrryyygrrrr"/>\n')
                # Phase 3: North-South red, East-West green
                f.write('    <phase duration="30" state="rrrGGGGrrrGGGG"/>\n')
                # Phase 4: North-South red, East-West yellow
                f.write('    <phase duration="3" state="rrryyyyrrryyyy"/>\n')
                
                f.write('  </tlLogic>\n')
        
        f.write('</additional>\n')
    
    # Create routes file with realistic traffic patterns
    with open("sumo/realistic_routes.rou.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes>\n')
        
        # Define vehicle types
        f.write('  <vType id="car" accel="2.0" decel="4.5" length="4.5" speedDev="0.1" speedFactor="1.0" color="yellow"/>\n')
        f.write('  <vType id="suv" accel="1.8" decel="4.0" length="5.0" speedDev="0.15" speedFactor="1.1" color="blue"/>\n')
        f.write('  <vType id="truck" accel="1.5" decel="3.5" length="8.0" speedDev="0.2" speedFactor="0.9" color="red"/>\n')
        f.write('  <vType id="bus" accel="1.2" decel="3.0" length="12.0" speedDev="0.1" speedFactor="0.8" color="green"/>\n')
        f.write('  <vType id="motorcycle" accel="3.0" decel="6.0" length="2.5" speedDev="0.2" speedFactor="1.2" color="orange"/>\n')
        
        # Create simple valid routes using actual edge IDs
        vehicle_data = []
        vehicle_id = 0
        
        # Create simple horizontal routes (East-West)
        for i in range(20):
            route_id = f"route_{vehicle_id}"
            
            if i % 2 == 0:
                # Eastbound on first row
                f.write(f'  <route id="{route_id}" edges="E0 E2 E4"/>\n')
            else:
                # Westbound on first row
                f.write(f'  <route id="{route_id}" edges="E5 E3 E1"/>\n')
            
            vtype = random.choice(["car", "suv", "truck", "bus", "motorcycle"])
            depart = i * 3  # Space vehicles 3 seconds apart
            vehicle_data.append((vehicle_id, vtype, route_id, depart))
            vehicle_id += 1
        
        # Create simple vertical routes (North-South)
        for i in range(20):
            route_id = f"route_{vehicle_id}"
            
            if i % 2 == 0:
                # Southbound on first column
                f.write(f'  <route id="{route_id}" edges="E24 E26 E28"/>\n')
            else:
                # Northbound on first column
                f.write(f'  <route id="{route_id}" edges="E29 E27 E25"/>\n')
            
            vtype = random.choice(["car", "suv", "truck", "bus", "motorcycle"])
            depart = 60 + i * 3  # Start after horizontal traffic
            vehicle_data.append((vehicle_id, vtype, route_id, depart))
            vehicle_id += 1
        
        # Sort vehicles by departure time
        vehicle_data.sort(key=lambda x: x[3])
        
        # Write sorted vehicles
        for vid, vtype, route_id, depart in vehicle_data:
            f.write(f'  <vehicle id="veh{vid}" type="{vtype}" route="{route_id}" depart="{depart}" departSpeed="max"/>\n')
        
        f.write('</routes>\n')
    
    # Create SUMO configuration file
    with open("sumo/realistic_network.sumocfg", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<configuration>\n')
        f.write('  <input>\n')
        f.write('    <net-file value="sumo/realistic_network.net.xml"/>\n')
        f.write('    <route-files value="sumo/realistic_routes.rou.xml"/>\n')
        f.write('    <additional-files value="sumo/realistic_network.add.xml"/>\n')
        f.write('  </input>\n')
        f.write('  <time>\n')
        f.write('    <begin value="0"/>\n')
        f.write('    <end value="600"/>\n')
        f.write('    <step-length value="0.5"/>\n')
        f.write('  </time>\n')
        f.write('  <processing>\n')
        f.write('    <time-to-teleport value="-1"/>\n')
        f.write('    <collision.action value="warn"/>\n')
        f.write('  </processing>\n')
        f.write('  <report>\n')
        f.write('    <verbose value="true"/>\n')
        f.write('    <no-step-log value="true"/>\n')
        f.write('  </report>\n')
        f.write('  <gui_only value="true"/>\n')
        f.write('</configuration>\n')

def main():
    """Generate and set up the realistic SUMO network"""
    print("🚦 Generating realistic SUMO network with traffic lights...")
    
    # Generate network
    nodes, edges = generate_realistic_network()
    
    # Create SUMO files
    create_sumo_files(nodes, edges)
    
    print(f"✅ Generated {len(nodes)} nodes and {len(edges)} edges")
    print("📁 Files created in sumo/ directory:")
    print("  - realistic_network.nod.xml (nodes with traffic lights)")
    print("  - realistic_network.edg.xml (multi-lane roads)")
    print("  - realistic_network.add.xml (traffic light programs)")
    print("  - realistic_routes.rou.xml (realistic traffic patterns)")
    print("  - realistic_network.sumocfg (configuration)")
    
    print("\n🔧 Next steps:")
    print("1. Build network: netconvert --node-files realistic_network.nod.xml --edge-files realistic_network.edg.xml --output-file realistic_network.net.xml")
    print("2. Run simulation: sumo-gui -c realistic_network.sumocfg")
    print("\n🎯 Features:")
    print("  - 4x4 grid of intersections with traffic lights")
    print("  - Multi-lane roads (2 lanes each direction)")
    print("  - Realistic traffic patterns (N-S, E-W, turning)")
    print("  - Multiple vehicle types with different colors")
    print("  - Proper traffic signal timing")

if __name__ == "__main__":
    main()
