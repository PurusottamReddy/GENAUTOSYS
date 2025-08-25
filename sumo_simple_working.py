#!/usr/bin/env python3
"""
Create a simple working SUMO network with visible traffic
"""

import os

def create_simple_network():
    """Create a very simple 2x2 intersection network"""
    
    # Create sumo directory
    os.makedirs("sumo", exist_ok=True)
    
    # Create simple nodes file
    with open("sumo/simple_network.nod.xml", "w", encoding="utf-8") as f:
        f.write('''<?xml version="1.0" encoding="UTF-8"?>
<nodes>
  <node id="N0" x="0" y="0" type="traffic_light"/>
  <node id="N1" x="1000" y="0" type="traffic_light"/>
  <node id="N2" x="0" y="1000" type="traffic_light"/>
  <node id="N3" x="1000" y="1000" type="traffic_light"/>
</nodes>''')
    
    # Create simple edges file
    with open("sumo/simple_network.edg.xml", "w", encoding="utf-8") as f:
        f.write('''<?xml version="1.0" encoding="UTF-8"?>
<edges>
  <edge id="E0" from="N0" to="N1" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E1" from="N1" to="N0" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E2" from="N0" to="N2" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E3" from="N2" to="N0" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E4" from="N1" to="N3" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E5" from="N3" to="N1" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E6" from="N2" to="N3" priority="3" speed="50" length="1000" numLanes="2"/>
  <edge id="E7" from="N3" to="N2" priority="3" speed="50" length="1000" numLanes="2"/>
</edges>''')
    
    # Create very simple routes file
    with open("sumo/simple_routes.rou.xml", "w", encoding="utf-8") as f:
        f.write('''<?xml version="1.0" encoding="UTF-8"?>
<routes>
  <vType id="car" accel="2.0" decel="4.5" length="4.5" color="yellow"/>
  <vType id="suv" accel="1.8" decel="4.0" length="5.0" color="blue"/>
  <vType id="truck" accel="1.5" decel="3.5" length="8.0" color="red"/>
  
  <!-- Simple routes -->
  <route id="route1" edges="E0 E4"/>
  <route id="route2" edges="E2 E6"/>
  <route id="route3" edges="E1 E3"/>
  <route id="route4" edges="E7 E5"/>
  
  <!-- Vehicles with sorted departure times -->
  <vehicle id="veh0" type="car" route="route1" depart="0" departSpeed="max"/>
  <vehicle id="veh1" type="suv" route="route2" depart="5" departSpeed="max"/>
  <vehicle id="veh2" type="truck" route="route3" depart="10" departSpeed="max"/>
  <vehicle id="veh3" type="car" route="route4" depart="15" departSpeed="max"/>
  <vehicle id="veh4" type="suv" route="route1" depart="20" departSpeed="max"/>
  <vehicle id="veh5" type="truck" route="route2" depart="25" departSpeed="max"/>
  <vehicle id="veh6" type="car" route="route3" depart="30" departSpeed="max"/>
  <vehicle id="veh7" type="suv" route="route4" depart="35" departSpeed="max"/>
  <vehicle id="veh8" type="truck" route="route1" depart="40" departSpeed="max"/>
  <vehicle id="veh9" type="car" route="route2" depart="45" departSpeed="max"/>
</routes>''')
    
    # Create simple configuration file
    with open("sumo/simple_network.sumocfg", "w", encoding="utf-8") as f:
        f.write('''<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <input>
    <net-file value="simple_network.net.xml"/>
    <route-files value="simple_routes.rou.xml"/>
  </input>
  <time>
    <begin value="0"/>
    <end value="300"/>
    <step-length value="0.5"/>
  </time>
  <processing>
    <time-to-teleport value="-1"/>
  </processing>
  <report>
    <verbose value="true"/>
    <no-step-log value="true"/>
  </report>
</configuration>''')
    
    print("✅ Created simple working network:")
    print("  - 4 nodes (intersections)")
    print("  - 8 edges (roads)")
    print("  - 10 vehicles with simple routes")
    print("  - No complex traffic lights (using SUMO defaults)")

if __name__ == "__main__":
    create_simple_network()
