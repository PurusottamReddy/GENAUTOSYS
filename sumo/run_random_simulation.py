#!/usr/bin/env python3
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
