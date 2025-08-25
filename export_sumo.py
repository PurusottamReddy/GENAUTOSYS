import os
import math
import networkx as nx
from core.rga import load_or_build_graph

def export_to_sumo():
    """Export GENAUTOSYS NetworkX grid to SUMO simulation files"""
    
    # Same 5x6 grid positions used in the dashboard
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
    
    # Load the graph
    G = load_or_build_graph()
    
    # Create sumo directory
    os.makedirs("sumo", exist_ok=True)
    
    def dist(a, b):
        """Calculate distance between two nodes in meters"""
        x1, y1 = pos[a]
        x2, y2 = pos[b]
        return math.hypot(x2 - x1, y2 - y1) * 1000.0  # 1 grid unit = 1km
    
    # Export nodes
    with open("sumo/grid.nod.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<nodes>\n')
        for n, (x, y) in pos.items():
            f.write(f'  <node id="{n}" x="{x*1000:.1f}" y="{y*1000:.1f}" type="priority"/>\n')
        f.write('</nodes>\n')
    
    # Export edges (both directions)
    with open("sumo/grid.edg.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<edges>\n')
        for u, v in G.edges():
            length = dist(u, v)
            # Main direction
            f.write(f'  <edge id="{u}_{v}" from="{u}" to="{v}" priority="3" speed="13.9" length="{length:.1f}"/>\n')
            # Reverse direction
            f.write(f'  <edge id="{v}_{u}" from="{v}" to="{u}" priority="3" speed="13.9" length="{length:.1f}"/>\n')
        f.write('</edges>\n')
    
    # Create a sample route file
    with open("sumo/route.rou.xml", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes>\n')
        f.write('  <vType id="car" accel="2.0" decel="4.5" length="4.5" speedDev="0.1" speedFactor="1.0"/>\n')
        f.write('  <vType id="suv" accel="1.8" decel="4.0" length="5.0" speedDev="0.15" speedFactor="1.1"/>\n')
        f.write('  <vType id="truck" accel="1.5" decel="3.5" length="8.0" speedDev="0.2" speedFactor="0.9"/>\n')
        f.write('  <!-- Sample route from P to 4 via Q and R -->\n')
        f.write('  <route id="r1" edges="P_Q Q_R R_4"/>\n')
        f.write('  <vehicle id="veh0" type="car" route="r1" depart="0" departSpeed="max"/>\n')
        f.write('  <!-- Add more vehicles with different departure times -->\n')
        f.write('  <vehicle id="veh1" type="suv" route="r1" depart="10" departSpeed="max"/>\n')
        f.write('  <vehicle id="veh2" type="truck" route="r1" depart="20" departSpeed="max"/>\n')
        f.write('</routes>\n')
    
    # Create SUMO configuration file
    with open("sumo/grid.sumocfg", "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<configuration>\n')
        f.write('  <input>\n')
        f.write('    <net-file value="grid.net.xml"/>\n')
        f.write('    <route-files value="route.rou.xml"/>\n')
        f.write('  </input>\n')
        f.write('  <time>\n')
        f.write('    <begin value="0"/>\n')
        f.write('    <end value="600"/>\n')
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
    
    # Create a Python script to run the simulation
    with open("sumo/run_simulation.py", "w", encoding="utf-8") as f:
        f.write('''import os
import traci
import time

def run_simulation():
    """Run SUMO simulation with TraCI control"""
    
    # Start SUMO with GUI
    sumo_cfg = os.path.join("grid.sumocfg")
    traci.start(["sumo-gui", "-c", sumo_cfg])
    
    print("🚗 GENAUTOSYS SUMO Simulation Started!")
    print("📍 Vehicle will travel from P → Q → R → 4")
    print("⏱️  Simulation running... Close SUMO window to stop")
    
    step = 0
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            
            # Get vehicle information
            if traci.vehicle.getIDCount() > 0:
                for veh_id in traci.vehicle.getIDList():
                    x, y = traci.vehicle.getPosition(veh_id)
                    speed = traci.vehicle.getSpeed(veh_id)
                    route = traci.vehicle.getRoute(veh_id)
                    current_edge = traci.vehicle.getRoadID(veh_id)
                    
                    if step % 10 == 0:  # Print every 10 steps
                        print(f"Step {step}: {veh_id} at ({x:.1f}, {y:.1f}), Speed: {speed:.1f} m/s, Edge: {current_edge}")
            
            step += 1
            time.sleep(0.1)  # Slow down to see movement
            
    except KeyboardInterrupt:
        print("\\n⏹️  Simulation stopped by user")
    finally:
        traci.close()
        print("✅ Simulation ended")

if __name__ == "__main__":
    run_simulation()
''')
    
    print("✅ SUMO files created successfully!")
    print("📁 Files created in 'sumo/' directory:")
    print("   - grid.nod.xml (nodes)")
    print("   - grid.edg.xml (edges)")
    print("   - route.rou.xml (routes)")
    print("   - grid.sumocfg (configuration)")
    print("   - run_simulation.py (Python control)")
    print("")
    print("🚀 Next steps:")
    print("1. Install SUMO: choco install sumo -y")
    print("2. Build network: netconvert --node-files sumo/grid.nod.xml --edge-files sumo/grid.edg.xml --output-file sumo/grid.net.xml")
    print("3. Run simulation: cd sumo && python run_simulation.py")
    print("")
    print("💡 Or run directly: sumo-gui -c sumo/grid.sumocfg")

if __name__ == "__main__":
    export_to_sumo()
