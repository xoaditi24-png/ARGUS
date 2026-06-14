"""
ARGUS - Dual-Validation Consensus Engine (Stage 5)
=====================================================
A fault alert is confirmed ONLY when:
    (a) the temporal fusion model flags an anomaly, AND
    (b) at least one independent per-sensor autoencoder agrees.

This combines a learned, cross-modal temporal signal (fusion model) with
independent statistical per-sensor validation (autoencoders), so a single
sensor's false alarm cannot trigger a confirmed fault, and a fusion-model
false positive without any corroborating sensor evidence is suppressed too.
"""

import numpy as np


def consensus_decision(fusion_flags, per_sensor_flags):
    """
    Args:
        fusion_flags: (n_samples,) boolean array from the fusion model
        per_sensor_flags: dict {modality: (n_samples,) boolean array}

    Returns:
        confirmed: (n_samples,) boolean array -- final confirmed fault flag
        agreeing_sensors: list of lists -- which sensors agreed for each sample
    """
    n_samples = len(fusion_flags)
    sensor_stack = np.stack(list(per_sensor_flags.values()), axis=1)  # (n, n_sensors)
    sensor_names = list(per_sensor_flags.keys())

    any_sensor_agrees = sensor_stack.any(axis=1)
    confirmed = fusion_flags & any_sensor_agrees

    agreeing_sensors = []
    for i in range(n_samples):
        agreeing_sensors.append([
            sensor_names[j] for j in range(len(sensor_names)) if sensor_stack[i, j]
        ])

    return confirmed, agreeing_sensors


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features
    from .autoencoder import train_all_autoencoders, per_sensor_flags
    from .fusion_model import get_fusion_model

    ds = generate_dataset(n_normal=300, n_fault_per_type=60)
    X, y, states, fault_types = extract_dataset_features(ds)
    X_normal = X[y == 0]

    autoencoders = train_all_autoencoders(X_normal)
    sensor_flags = per_sensor_flags(autoencoders, X)

    fusion = get_fusion_model().fit(X, y)
    fusion_flags = fusion.is_anomaly(X)

    confirmed, agreeing = consensus_decision(fusion_flags, sensor_flags)

    tp = np.sum((confirmed == 1) & (y == 1))
    fp = np.sum((confirmed == 1) & (y == 0))
    fn = np.sum((confirmed == 0) & (y == 1))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    print(f"Consensus engine -> Precision: {precision:.2f}, Recall: {recall:.2f}")
    print(f"Confirmed faults: {confirmed.sum()} / {y.sum()} actual faults")
