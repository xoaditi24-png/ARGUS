"""
ARGUS - Live Monitoring Dashboard (Layer 7 / Streamlit)
==========================================================
Real-time-style dashboard simulating the Raspberry Pi edge device output:
live quad-sensor readings, operational state, fusion/consensus anomaly
status, SHAP-style explainability, maintenance recommendations, and an
encrypted black-box fault log viewer.

Run with:
    streamlit run dashboard.py

NOTE: This file requires `streamlit` (pip install streamlit). It is not
needed to run main.py / the core ML pipeline.
"""

import time

import numpy as np
import streamlit as st

from src.simulator import generate_dataset, generate_window, OPERATIONAL_STATES, FAULT_TYPES
from src.features import extract_dataset_features, extract_features
from src.autoencoder import train_all_autoencoders, per_sensor_flags, per_sensor_scores
from src.state_detector import StateDetector
from src.fusion_model import get_fusion_model, build_sequences
from src.consensus import consensus_decision
from src.explainability import explain, explain_as_string
from src.recommendation import recommend
from src.black_box_logger import BlackBoxLogger


st.set_page_config(page_title="ARGUS - Edge Diagnostics Dashboard", layout="wide")


@st.cache_resource(show_spinner="Training ARGUS models on simulated data...")
def load_models():
    dataset = generate_dataset(n_normal=400, n_fault_per_type=80, seed=42)
    X, y, states, fault_types = extract_dataset_features(dataset)

    X_normal = X[y == 0]
    autoencoders = train_all_autoencoders(X_normal)
    state_detector = StateDetector().fit(X)
    fusion = get_fusion_model().fit(X, y)
    logger = BlackBoxLogger()

    return autoencoders, state_detector, fusion, logger


def main():
    st.title("🛰️ ARGUS -- Context-Aware Quad-Modal Edge Diagnostics")
    st.caption("Acoustic + Vibration + Thermal + Electrical Current fusion | Raspberry Pi 4 edge inference (simulated)")

    autoencoders, state_detector, fusion, logger = load_models()

    st.sidebar.header("Simulation Controls")
    state = st.sidebar.selectbox("Operational state", OPERATIONAL_STATES)
    fault_type = st.sidebar.selectbox("Inject fault type", FAULT_TYPES)
    seq_len = fusion.seq_len

    if "history" not in st.session_state:
        st.session_state.history = []

    if st.sidebar.button("Generate new sensor window"):
        window = generate_window(state=state, fault_type=fault_type)
        feats = extract_features(window)
        st.session_state.history.append((window, feats))
        if len(st.session_state.history) > 50:
            st.session_state.history = st.session_state.history[-50:]

    if not st.session_state.history:
        st.info("Click **Generate new sensor window** in the sidebar to start the live feed.")
        return

    window, feats = st.session_state.history[-1]

    # --- Live sensor readings ---------------------------------------
    st.subheader("Live Sensor Readings (current window)")
    c1, c2, c3, c4 = st.columns(4)
    c1.line_chart(window["acoustic"], height=150)
    c1.caption("🎙️ Acoustic")
    c2.line_chart(window["vibration"], height=150)
    c2.caption("📳 Vibration")
    c3.line_chart(window["thermal"], height=150)
    c3.caption("🌡️ Thermal")
    c4.line_chart(window["current"], height=150)
    c4.caption("⚡ Current")

    X_hist = np.stack([f for _, f in st.session_state.history])

    # --- Operational state -------------------------------------------
    pred_state = state_detector.predict(X_hist[-1:])[0]
    st.subheader("Operational State")
    st.metric("Detected machine phase", pred_state, help="From KMeans clustering on RPM/load/current features")

    # --- Per-sensor anomaly scores ------------------------------------
    st.subheader("Per-Sensor Anomaly Scores (Autoencoder reconstruction error)")
    scores = per_sensor_scores(autoencoders, X_hist[-1:])
    flags = per_sensor_flags(autoencoders, X_hist[-1:])
    cols = st.columns(4)
    for col, (modality, score) in zip(cols, scores.items()):
        is_anom = flags[modality][0]
        col.metric(
            modality.capitalize(),
            f"{score[0]:.4f}",
            delta="ANOMALY" if is_anom else "normal",
            delta_color="inverse" if is_anom else "normal",
        )

    # --- Fusion + Consensus --------------------------------------------
    st.subheader("Temporal Fusion + Dual-Validation Consensus")
    if len(st.session_state.history) >= seq_len:
        fusion_score = fusion.predict_proba(X_hist)[-1]
        fusion_flag = np.array([fusion.is_anomaly(X_hist)[-1]])
        confirmed, agreeing = consensus_decision(fusion_flag, {m: f[-1:] for m, f in flags.items()})

        col1, col2 = st.columns(2)
        col1.metric("Fusion anomaly probability", f"{fusion_score:.2f}")

        if confirmed[0]:
            col2.error(f"🚨 FAULT CONFIRMED -- agreeing sensors: {', '.join(agreeing[0])}")

            # --- Explainability + Recommendation ---
            st.subheader("Explainability & Recommendation")
            top_features = explain(autoencoders, X_hist, len(X_hist) - 1)
            st.write(f"**Attribution:** {explain_as_string(autoencoders, X_hist, len(X_hist) - 1)}")

            rec = recommend(top_features)
            urgency_color = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(rec["urgency"], "⚪")
            st.write(f"**Recommendation** {urgency_color} `{rec['urgency'].upper()}`: {rec['action']}")

            if st.button("Log this event to encrypted black box"):
                consensus_info = {
                    "fusion_score": float(fusion_score),
                    "agreeing_sensors": agreeing[0],
                    "predicted_state": pred_state,
                }
                sensor_window = {k: v for k, v in window.items() if hasattr(v, "__iter__")}
                path = logger.log_event(sensor_window, consensus_info, top_features, rec)
                st.success(f"Logged encrypted fault snapshot to `{path}`")
        else:
            col2.success("✅ No confirmed fault -- system operating normally")
    else:
        st.info(f"Generate at least {seq_len} windows to activate the temporal fusion model "
                f"(currently have {len(st.session_state.history)}).")

    # --- Black box log viewer -------------------------------------------
    st.subheader("Encrypted Black Box Fault Log")
    events = logger.list_events()
    if events:
        selected = st.selectbox("Select logged event", [str(e.name) for e in events])
        record = logger.read_event(logger.log_dir / selected)
        st.json(record)
    else:
        st.write("No fault events logged yet.")


if __name__ == "__main__":
    main()
