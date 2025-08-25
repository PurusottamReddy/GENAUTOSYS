GENAUTOSYS — Research Prototype of an Intelligent Transportation System

Overview
GENAUTOSYS is a 3-layer research prototype using mock data only (no external APIs). It demonstrates a mini data→prediction→decision→optimization pipeline and a Streamlit dashboard.

Layers
1) Data & Prediction Layer
- Load mock CSV/JSON for traffic, weather, incidents, events, user_input
- Preprocess: merge, normalization, simple 1D Kalman smoothing
- Transformer (PyTorch) for short-horizon ETA trends
- Diffusion (simplified Monte Carlo) congestion sampler (interface-compatible)
Outputs: ETA predictions, congestion map samples, risk zones

2) Multi-Agent Decision Layer
- RGA (Route Generator Agent): NetworkX toy graph, top-k candidate routes
- CSA (Comfort & Safety Agent): scores based on weather + incidents + predicted risk
- TNA (Traffic Negotiator Agent): scores signal/junction delays using mock features
- Multi-objective score C(Ri) with normalized inputs and weights ω1..ω4

3) Optimization & Deployment Layer
- PPO (Stable-Baselines3) to learn weights ω given feedback
- Feedback loop (mock): ETA match/mismatch, comfort rating, blocked route flag
- Output: Optimal route R_opt + metadata

Repository Structure
GENAUTOSYS/
├─ data/
│  ├─ traffic_data.csv
│  ├─ weather_data.csv
│  ├─ incident_data.json
│  ├─ event_data.json
│  └─ user_input.json
├─ core/
│  ├─ preprocessing.py
│  ├─ transformer.py
│  ├─ diffusion.py
│  ├─ rga.py
│  ├─ csa.py
│  ├─ tna.py
│  ├─ scoring.py
│  └─ ppo_optimizer.py
├─ dashboard/
│  └─ app.py
├─ visualize.py
├─ main.py
├─ tests/
├─ requirements.txt
└─ README.md

Mock Data Schemas
- traffic_data.csv: timestamp, road_id, congestion_level (0–1), eta_minutes
- weather_data.csv: timestamp, zone, rain (0/1), visibility (0–1)
- incident_data.json: list of {time, road_id, type, severity (1–5)}
- event_data.json: list of {time, zone, event_type}
- user_input.json: {start, destination, vehicle_type, urgency}

Dependencies
- PyTorch 2.0+ for Transformer ETA prediction
- Stable-Baselines3 2.0+ for PPO optimization
- Gymnasium 0.29+ for RL environment interface
- Other core ML/visualization libraries (numpy, pandas, scikit-learn, etc.)

Determinism
All modules use a fixed seed (42) for reproducibility. Results are CPU-friendly.

Quickstart
1) Environment
cd GENAUTOSYS
python -m venv .venv
.venv\Scripts\activate  (Windows)
pip install -r requirements.txt

2) Run pipeline (headless)
python main.py

3) Dashboard
streamlit run dashboard/app.py
Then open the Streamlit app and select inputs. The app will:
- Generate candidate routes and predictions
- Display scores and costs
- Draw the network graph with the optimal route highlighted
- Allow you to submit feedback, which is stored in data/feedback.json

4) Tests
pytest

Flow Diagram (Mermaid)
```mermaid
flowchart LR
  A[Mock CSV/JSON] --> B[Preprocess + Kalman]
  B --> C[Transformer ETA]
  B --> D[Diffusion Sampler]
  C --> E[ETA_pred]
  D --> F[Congestion Samples]
  E --> G[CSA]
  F --> G
  B --> G
  B --> H[TNA]
  G --> I[Scoring]
  H --> I
  I --> J[PPO Optimizer]
  J --> I
  I --> K[Optimal Route + Metadata]
  K --> L[Streamlit Dashboard]
```

Notes
- This is a research prototype. Diffusion is a Monte Carlo placeholder keeping the same interfaces for future conditional diffusion.
- The route graph is generated in code if no graph file is provided; see core/rga.py.
- PyTorch and Stable-Baselines3 are required for full functionality.

How to run (short)
- Install deps: pip install -r GENAUTOSYS/requirements.txt
- Run pipeline: python GENAUTOSYS/main.py
- Launch UI: streamlit run GENAUTOSYS/dashboard/app.py


