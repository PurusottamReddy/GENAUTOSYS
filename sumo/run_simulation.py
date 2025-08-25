import os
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
        print("\n⏹️  Simulation stopped by user")
    finally:
        traci.close()
        print("✅ Simulation ended")

if __name__ == "__main__":
    run_simulation()
