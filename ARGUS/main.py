"""
ARGUS - End-to-End Pipeline Demo
===================================
Runs the full system flow described in the proposal:

    Sensors -> Operational State Detection -> Signal Processing -> LSTM Fusion
    -> Dual-Validation Consensus -> SHAP/Explainability -> Recommendation Engine
    -> Encrypted Black Box Logger -> (Streamlit Dashboard, run separately)

This script trains all models on a training split, evaluates the consensus
engine against a single-model Isolation Forest baseline on a held-out test
split, logs a few confirmed faults to the encrypted black box, and prints a
human-readable report -- the same numbers that would feed Section 6 (Results
& Analysis) of the project's research paper.

Usage:
    python main.py
"""

import numpy as np
from sklearn.model_selection import train_test_split

from src.simulator import generate_dataset
from src.features import extract_dataset_features
from src.autoencoder import train_all_autoencoders, per_sensor_flags, per_sensor_scores
from src.state_detector import StateDetector
from src.fusion_model import get_fusion_model
from src.consensus import consensus_decision
from src.explainability import explain, explain_as_string
from src.recommendation import recommend
from src.black_box_logger import BlackBoxLogger
from src.evaluate import evaluate_predictions, isolation_forest_baseline, print_metrics


def main(seed=42, log_max=3):
    print("=" * 60)
    print("ARGUS - Context-Aware Quad-Modal Edge Diagnostics Pipeline")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Generate dataset and split into train/test
    # ------------------------------------------------------------------
    dataset = generate_dataset(n_normal=400, n_fault_per_type=80, seed=seed)
    X, y, states, fault_types = extract_dataset_features(dataset)

    X_train, X_test, y_train, y_test, ft_train, ft_test = train_test_split(
        X, y, fault_types, test_size=0.3, random_state=seed, stratify=y
    )
    print(f"\nDataset: {len(X)} windows total -> {len(X_train)} train / {len(X_test)} test")

    # ------------------------------------------------------------------
    # 2. Operational state detection (KMeans)
    # ------------------------------------------------------------------
    state_detector = StateDetector().fit(X_train)
    pred_states_test = state_detector.predict(X_test)
    print(f"\n[Stage 3] Operational state detector fitted. Sample predicted states (test): {pred_states_test[:5]}")

    # ------------------------------------------------------------------
    # 3. Per-sensor autoencoders (Stage 2) -- trained on NORMAL data only
    # ------------------------------------------------------------------
    X_train_normal = X_train[y_train == 0]
    autoencoders = train_all_autoencoders(X_train_normal)
    print(f"\n[Stage 2] Trained {len(autoencoders)} per-sensor autoencoders on {len(X_train_normal)} normal windows.")

    sensor_flags_test = per_sensor_flags(autoencoders, X_test)
    for modality, flags in sensor_flags_test.items():
        detect_rate = flags[y_test == 1].mean()
        fp_rate = flags[y_test == 0].mean()
        print(f"  {modality:10s} autoencoder -> detect rate: {detect_rate:.2f}, false-positive rate: {fp_rate:.2f}")

    # ------------------------------------------------------------------
    # 4. Temporal fusion model (Stage 4)
    # ------------------------------------------------------------------
    fusion = get_fusion_model().fit(X_train, y_train)
    fusion_flags_test = fusion.is_anomaly(X_test)
    fusion_scores_test = fusion.predict_proba(X_test)
    print(f"\n[Stage 4] Fusion model trained on {len(X_train)} windows (sequence length = {fusion.seq_len}).")

    # ------------------------------------------------------------------
    # 5. Dual-validation consensus (Stage 5)
    # ------------------------------------------------------------------
    confirmed_test, agreeing_test = consensus_decision(fusion_flags_test, sensor_flags_test)

    consensus_metrics = evaluate_predictions(y_test, confirmed_test.astype(int), fusion_scores_test)
    print_metrics("ARGUS Dual-Validation Consensus (held-out test set)", consensus_metrics)

    # ------------------------------------------------------------------
    # 6. Baseline comparison (Isolation Forest, single-model)
    # ------------------------------------------------------------------
    baseline_metrics = isolation_forest_baseline(X_test, y_test)
    print_metrics("Baseline: Isolation Forest (single-model, no fusion/consensus)", baseline_metrics)

    # ------------------------------------------------------------------
    # 7. Explainability + Recommendations (Stage 5/6) for confirmed faults
    # ------------------------------------------------------------------
    print("\n[Stage 5/6] Explainability + Recommendations for confirmed faults (first few):")
    confirmed_indices = np.where(confirmed_test)[0]

    logger = BlackBoxLogger()
    n_logged = 0

    for idx in confirmed_indices:
        top_features = explain(autoencoders, X_test, idx)
        rec = recommend(top_features)
        print(f"  Sample {idx} (true fault type: {ft_test[idx]:14s}) "
              f"| Attribution: {explain_as_string(autoencoders, X_test, idx)} "
              f"| Recommendation [{rec['urgency'].upper()}]: {rec['action']}")

        # ----------------------------------------------------------------
        # 8. Encrypted black box logging (Layer 6) -- log first few events
        # ----------------------------------------------------------------
        if n_logged < log_max:
            consensus_info = {
                "fusion_score": float(fusion_scores_test[idx]),
                "agreeing_sensors": agreeing_test[idx],
                "predicted_state": str(pred_states_test[idx]),
            }
            # NOTE: in this demo we don't have raw signal windows for the
            # test split (only extracted features); log the feature vector
            # instead as the "sensor snapshot".
            sensor_window = {"fused_features": X_test[idx].tolist()}
            path = logger.log_event(sensor_window, consensus_info, top_features, rec)
            print(f"      -> Logged encrypted fault snapshot: {path}")
            n_logged += 1

        if idx >= confirmed_indices[min(4, len(confirmed_indices) - 1)]:
            break

    print(f"\nTotal confirmed faults logged to encrypted black box: {n_logged}")
    print(f"Black box log directory: {logger.log_dir.resolve()}")
    print("\nDone. Run `streamlit run dashboard.py` for the live monitoring dashboard.")


if __name__ == "__main__":
    main()
