# 🚗 GENAUTOSYS SUMO Simulation

This guide shows you how to run your GENAUTOSYS routes in SUMO traffic simulation.

## 🚀 Quick Start

### 1. Install SUMO
**Windows (PowerShell as Admin):**
```powershell
choco install sumo -y
```

**Linux:**
```bash
sudo apt-get install sumo
```

**macOS:**
```bash
brew install sumo
```

### 2. Generate SUMO Files
```bash
cd GENAUTOSYS
python export_sumo.py
```

This creates:
- `sumo/grid.nod.xml` - Network nodes (A-Z, 1-4)
- `sumo/grid.edg.xml` - Road connections
- `sumo/route.rou.xml` - Vehicle routes
- `sumo/grid.sumocfg` - Simulation config
- `sumo/run_simulation.py` - Python control script

### 3. Build SUMO Network
```bash
cd sumo
netconvert --node-files grid.nod.xml --edge-files grid.edg.xml --output-file grid.net.xml
```

### 4. Run Simulation

**Option A: SUMO GUI (Visual)**
```bash
sumo-gui -c grid.sumocfg
```

**Option B: Python Control (VS Code)**
```bash
python run_simulation.py
```

## 🎯 What You'll See

- **City Grid**: Your 5x6 GENAUTOSYS network (A-Z, 1-4)
- **Vehicle Movement**: Cars moving from start to destination
- **Real-time Updates**: Position, speed, and route progress
- **Multiple Vehicles**: Different types (car, SUV, truck) with staggered departures

## 🔧 Customize Routes

Edit `sumo/route.rou.xml` to change routes:

```xml
<!-- Example: Route from A to 4 via B, C, D, E, F -->
<route id="r2" edges="A_B B_C C_D D_E E_F F_4"/>
<vehicle id="veh3" type="car" route="r2" depart="30"/>
```

**Route Format**: `start_node` → `next_node` → `final_node`
- Each edge is `node1_node2` (underscore separator)
- Use the same node names from your dashboard (A-Z, 1-4)

## 📊 Simulation Features

- **Realistic Physics**: Acceleration, deceleration, turning
- **Multiple Vehicle Types**: Different behaviors and sizes
- **Visual Network**: See your city grid in action
- **TraCI Control**: Programmatic simulation control via Python

## 🎮 Controls

**SUMO GUI:**
- ▶️ Play/Pause
- ⏩ Speed up/Slow down
- 🔄 Step by step
- 📍 Zoom and pan

**Python Script:**
- Real-time position updates
- Speed monitoring
- Route tracking
- Custom simulation logic

## 🔗 Integration with GENAUTOSYS

- **Same Network**: Uses your exact NetworkX graph
- **Route Validation**: Test your AI-optimized routes
- **Performance Analysis**: See how routes perform in simulation
- **Visual Verification**: Confirm route logic matches expectations

## 🚨 Troubleshooting

**SUMO not found:**
- Restart VS Code after installing SUMO
- Check PATH: `sumo --version`

**Network build fails:**
- Ensure all XML files are created
- Check file paths in netconvert command

**Simulation errors:**
- Verify route edges exist in network
- Check vehicle departure times

## 💡 Tips

- Start with simple routes (2-3 nodes)
- Use different vehicle types for variety
- Adjust `step-length` in config for faster/slower simulation
- Monitor console output for real-time updates

## 🎯 Next Steps

1. **Test Basic Routes**: Start with P→Q→R→4
2. **Add More Vehicles**: Create traffic flows
3. **Customize Routes**: Use your dashboard's optimal routes
4. **Analyze Performance**: Compare different routing strategies

---

**Happy Simulating! 🚗💨**
