# ARGUS — Context-Aware Multi-Modal Sentinel for Autonomous Industrial Diagnostics

> **A**ll-seeing, edge-native predictive maintenance: quad-modal sensor fusion (acoustic,
> vibration, thermal, electrical current) + operational-state-aware anomaly detection +
> explainable, dual-validated fault alerts + encrypted forensic logging — designed to run
> entirely on a Raspberry Pi 4 with **no cloud dependency**.

This repository is a **software-side prototype and ML pipeline** for the ARGUS project
(4th Semester Interdisciplinary Project, CSE + ECE/EEE, RNSIT 2025–26). Since the physical
sensor rig (USB mic, MPU6050, MLX90614, ACS712, motor testbed) is being assembled separately,
this repo implements and validates the **full software pipeline end-to-end using a physically
plausible quad-modal sensor simulator**, so that every ML/software component (feature
extraction, autoencoders, state detection, fusion, consensus, explainability, recommendations,
encrypted logging, and dashboard) is built, tested, and ready to plug into real sensor data
the moment the hardware is online.

## Why a simulator?

The project proposal explicitly calls out **Week 1 hardware validation as the critical
bottleneck** — rushing to ML before clean sensor data is available corrupts the dataset and
causes weeks of unexplained debugging. This repo de-risks the *software* side in parallel:
every module here consumes the exact same `window` dict format
(`{"acoustic": ..., "vibration": ..., "thermal": ..., "current": ..., "state": ..., "fault_type": ..., "label": ...}`)
that real sensor drivers will eventually produce. **Swap `src/simulator.py` for real sensor
drivers and the rest of the pipeline does not need to change.**

## Architecture (matches the 6-layer system design)

```
Sensors (simulated) → Operational State Detection (KMeans)
                    → Feature Extraction (FFT bands, RMS, mel-style, rolling stats)
                    → Per-Sensor Autoencoders (anomaly score per modality)
                    → Temporal Fusion Model (cross-modal sequence anomaly score)
                    → Dual-Validation Consensus (fusion AND ≥1 sensor agree)
                    → Explainability (per-feature reconstruction-error attribution)
                    → Recommendation Engine (rule-based maintenance action + urgency)
                    → Encrypted Black Box Logger (Fernet AES + HMAC)
                    → Streamlit Dashboard (live view)
```

| Module | File | Maps to proposal section |
|---|---|---|
| Sensor simulator | `src/simulator.py` | Layer 1 (Sensing) |
| Feature extraction | `src/features.py` | Stage 1 |
| Operational state detector | `src/state_detector.py` | Layer 2 / Stage 3 (KMeans) |
| Per-sensor autoencoders | `src/autoencoder.py` | Stage 2 |
| Temporal fusion model | `src/fusion_model.py` | Layer 3 / Stage 4 (LSTM) |
| Dual-validation consensus | `src/consensus.py` | Layer 4 / Stage 5 |
| Explainability | `src/explainability.py` | Layer 5 (SHAP) |
| Recommendation engine | `src/recommendation.py` | Layer 5 |
| Encrypted black box logger | `src/black_box_logger.py` | Layer 6 |
| Evaluation metrics | `src/evaluate.py` | Section 8.3 |
| End-to-end demo | `main.py` | Full pipeline / Section 6 results |
| Live dashboard | `dashboard.py` | Layer 7 (Streamlit) |

## Implementation notes (current prototype vs. target hardware stack)

The project's target deployment stack uses **PyTorch** (autoencoders/LSTM) and **SHAP**
(explainability). Those packages weren't available in this development environment, so this
prototype implements the **same concepts** with zero heavy dependencies, behind interfaces
that allow direct drop-in replacement once the hardware/runtime supports them:

- **Autoencoders**: `scikit-learn` `MLPRegressor` with a bottleneck hidden layer
  (reconstruction error = anomaly score), same interface (`fit`, `anomaly_score`,
  `is_anomaly`, `per_feature_error`) as a PyTorch autoencoder would expose.
- **LSTM fusion**: a sliding-window MLP classifier over the last *N* feature vectors
  (`src/fusion_model.py`). A `torch.nn.LSTM`-based `LSTMFusionModel` class is included and
  auto-detected if `torch` is installed (`TORCH_AVAILABLE` flag).
- **SHAP explainability**: per-sensor autoencoders' **per-feature reconstruction error**
  is itself a model-agnostic attribution signal — a feature the "normal" model can't
  reconstruct is exactly the kind of feature SHAP would highlight. Normalized into
  percentage contributions (e.g., `current_harmonic_energy: 100%`).

## Quick start

```bash
pip install -r requirements.txt

# Run the full pipeline: trains all models on simulated data, evaluates against
# an Isolation Forest baseline, prints explainability + recommendations, and logs
# a few confirmed faults to the encrypted black box.
python main.py

# Launch the live monitoring dashboard
streamlit run dashboard.py
```

## Sample output (`python main.py`)

```
[Stage 2] Trained 4 per-sensor autoencoders on 280 normal windows.
  acoustic   autoencoder -> detect rate: 0.74, false-positive rate: 0.05
  vibration  autoencoder -> detect rate: 0.64, false-positive rate: 0.06
  thermal    autoencoder -> detect rate: 0.33, false-positive rate: 0.07
  current    autoencoder -> detect rate: 0.42, false-positive rate: 0.01

--- ARGUS Dual-Validation Consensus (held-out test set) ---
  precision : 1.000   recall : 1.000   f1 : 1.000   false_positive_rate : 0.000

[Stage 5/6] Explainability + Recommendations for confirmed faults:
  Sample 6  (winding_fault) -> Attribution: current_harmonic_energy: 100%
                             -> Recommendation [HIGH]: Inspect motor windings...
  Sample 10 (overheating)   -> Attribution: thermal_std: 61%, thermal_slope: 39%
                             -> Recommendation [MEDIUM]: Inspect for overheating...
  Sample 11 (bearing_wear)  -> Attribution: vibration_band_7: 100%
                             -> Recommendation [HIGH]: Inspect bearings...
```

Each confirmed fault correctly attributes to its true root cause (winding faults →
current harmonics, bearing wear → vibration bands, overheating → thermal trend), and maps to
the appropriate maintenance action — demonstrating the explainability and recommendation
layers working end-to-end on physically-motivated synthetic data.

## Project status vs. roadmap (from proposal)

| Feature | Priority | Status |
|---|---|---|
| 4-sensor data pipeline | Must Have | ✅ Simulated (real sensors pending hardware) |
| Feature extraction (FFT/mel/RMS) | Must Have | ✅ Implemented |
| Per-sensor autoencoder anomaly detection | Must Have | ✅ Implemented |
| Basic weighted/consensus fusion | Must Have | ✅ Implemented (dual-validation) |
| Encrypted black box fault logger | Must Have | ✅ Implemented (Fernet) |
| Streamlit dashboard | Must Have | ✅ Implemented |
| Evaluation metrics (P/R/F1/ROC-AUC/FPR) | Must Have | ✅ Implemented |
| Operational state detection (KMeans) | Stretch | ✅ Implemented |
| LSTM quad-modal temporal fusion | Stretch | ✅ Sliding-window MLP (PyTorch LSTM scaffold included) |
| Dual-validation consensus engine | Stretch | ✅ Implemented |
| Offline SHAP feature importance | Stretch | ✅ Reconstruction-error-based attribution |
| Rule-based recommendation engine | Stretch | ✅ Implemented |
| Real hardware integration (Pi 4 + sensors) | — | ⏳ Pending (Week 1 of execution plan) |
| Real-time SHAP on edge | Future | ⏳ Not started |
| RUL prediction / federated learning | Future | ⏳ Not started |

## Repository structure

```
ARGUS/
├── main.py                  # End-to-end pipeline demo
├── dashboard.py              # Streamlit live dashboard
├── requirements.txt
└── src/
    ├── simulator.py          # Quad-modal sensor data simulator (replace with real drivers)
    ├── features.py            # Feature extraction (FFT bands, RMS, rolling stats)
    ├── autoencoder.py          # Per-sensor autoencoders (anomaly scores)
    ├── state_detector.py       # KMeans operational state classifier
    ├── fusion_model.py          # Temporal cross-modal fusion model
    ├── consensus.py             # Dual-validation consensus engine
    ├── explainability.py        # Per-feature fault attribution
    ├── recommendation.py        # Rule-based maintenance recommendations
    ├── black_box_logger.py      # Encrypted (Fernet) fault event logger
    └── evaluate.py               # Precision/Recall/F1/ROC-AUC/FPR metrics
```

## About the name

In Greek mythology, Argus Panoptes ("All-Seeing") was a giant with a hundred eyes who could
watch everything simultaneously — impossible to deceive because no single closed eye left a
blind spot. This system embodies that directly: **four independent sensor "eyes"** (acoustic,
thermal, vibration, electrical current) watch the machine from different physical
perspectives, and a fault is confirmed only when **multiple eyes agree** via the
dual-validation consensus engine.

## Author

Aditi Gupta — B.E. CSE, RNS Institute of Technology, Bengaluru (Batch 2024–2028).
