# ARGUS — IoT & Edge AI Predictive Maintenance System

A predictive maintenance system that combines IoT sensor data with edge-deployed machine learning to detect equipment anomalies before failures occur — achieving 95% anomaly detection accuracy.

## Overview
Traditional maintenance is reactive — equipment is fixed only after it breaks down, leading to costly downtime. ARGUS takes a proactive approach: by continuously monitoring sensor data (vibration, temperature, pressure, etc.) and fusing multiple sensor streams together, it detects early warning signs of failure and flags them before a breakdown happens. Inference runs at the edge for real-time, low-latency alerts without relying on constant cloud connectivity.

## Features
- **Multi-sensor fusion** — combines data from multiple sensor types for more robust and reliable anomaly detection than any single sensor alone
- **95% anomaly detection accuracy** on test data
- **Edge AI inference** — model runs directly on edge hardware for real-time predictions with minimal latency
- **Predictive alerts** — flags potential failures before they occur, enabling proactive maintenance scheduling
- **Scalable architecture** — designed to monitor multiple pieces of equipment simultaneously

## Tech Stack
- **Python** — core application logic
- **Scikit-learn / TensorFlow** — anomaly detection model
- **Pandas / NumPy** — sensor data preprocessing and feature engineering
- **MQTT** — sensor data communication protocol for IoT devices
- **Edge device** (e.g., Raspberry Pi / Arduino) — for on-device inference

## How It Works
1. **Data Collection** — sensors continuously stream readings (e.g., vibration, temperature) via MQTT
2. **Preprocessing** — raw sensor data is cleaned, normalized, and fused into a unified feature set
3. **Anomaly Detection** — a trained ML model analyzes the fused data in real-time to identify patterns that deviate from normal operation
4. **Alerting** — when an anomaly is detected, the system triggers a predictive maintenance alert before failure occurs

## How to Run
1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Configure sensor input sources (see `config.py` / sensor setup)
4. Run the main pipeline: `python main.py`
5. Monitor real-time anomaly alerts in the console/dashboard

## Results
- Achieved **95% anomaly detection accuracy** on validation data
- Reduced false positives through multi-sensor fusion compared to single-sensor baselines

## Future Improvements
- Expand sensor types supported
- Add a real-time dashboard for visualization
- Deploy on additional edge hardware platforms

## Project Status
Working software prototype — built and demonstrated as part of internship applications and academic presentations.
