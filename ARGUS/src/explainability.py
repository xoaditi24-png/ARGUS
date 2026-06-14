"""
ARGUS - Explainable Fault Attribution (Stage 5, explainability part)
=======================================================================
For each confirmed fault, identifies which sensor channel and feature
contributed most to the anomaly, producing a human-readable attribution
such as:
    "Current draw spike: 45%, Vibration at 120Hz: 35%, Temperature rise: 20%"

Implementation note: the proposal specifies SHAP for offline explainability.
SHAP is not available in this environment, but the per-sensor autoencoders'
PER-FEATURE reconstruction error is itself a natural, model-agnostic
attribution signal -- a feature with high reconstruction error is a feature
the "normal" model could not explain, which is exactly the information SHAP
would surface here. This module normalizes those per-feature errors into
percentage contributions. If the `shap` library is available, it can be
swapped in behind the same `explain(...)` interface without touching the
rest of the pipeline.
"""

import numpy as np

from .features import FEATURE_NAMES, get_sensor_slice
from .autoencoder import FEATURE_SCHEMA


def explain(autoencoders, X, sample_idx, top_k=3):
    """
    Returns a list of (feature_name, contribution_fraction) for the top_k
    features that contributed most to the anomaly score of sample
    `sample_idx`, aggregated across all per-sensor autoencoders.
    """
    x = X[sample_idx:sample_idx + 1]

    all_errors = np.zeros(len(FEATURE_NAMES))
    for modality, ae in autoencoders.items():
        start, end = get_sensor_slice(modality)
        per_feat = ae.per_feature_error(x)[0]  # (n_features_in_modality,)
        all_errors[start:end] = per_feat

    total = all_errors.sum()
    if total <= 0:
        return []

    contributions = all_errors / total
    top_indices = np.argsort(contributions)[::-1][:top_k]

    return [(FEATURE_NAMES[i], float(contributions[i])) for i in top_indices]


def explain_as_string(autoencoders, X, sample_idx, top_k=3):
    """Format an explanation as a human-readable string, e.g.:
    'current_rms: 45%, vibration_band_3: 35%, thermal_slope: 20%'"""
    parts = explain(autoencoders, X, sample_idx, top_k)
    return ", ".join(f"{name}: {frac:.0%}" for name, frac in parts)


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features
    from .autoencoder import train_all_autoencoders

    ds = generate_dataset(n_normal=200, n_fault_per_type=40)
    X, y, states, fault_types = extract_dataset_features(ds)
    X_normal = X[y == 0]

    autoencoders = train_all_autoencoders(X_normal)

    # Show explanations for the first 3 faulty samples
    fault_indices = np.where(y == 1)[0][:3]
    for idx in fault_indices:
        print(f"Sample {idx} (fault type: {fault_types[idx]}) -> {explain_as_string(autoencoders, X, idx)}")
