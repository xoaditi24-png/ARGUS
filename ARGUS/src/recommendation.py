"""
ARGUS - Maintenance Recommendation Engine (Stage 6)
======================================================
Maps the dominant fault feature (from the explainability module) to a
concrete maintenance action and urgency level. This is the "Python
dictionary mapping -- low effort, high demo impact" component identified
as a stretch goal in the proposal.

The mapping is keyed on the FEATURE NAME PREFIX (acoustic/vibration/thermal/
current) plus a few specific high-signal features, so it generalizes across
all the named features in features.FEATURE_NAMES.
"""

RECOMMENDATIONS = {
    "vibration": {
        "action": "Inspect bearings and shaft alignment; schedule vibration analysis.",
        "urgency": "high",
    },
    "current_harmonic_energy": {
        "action": "Inspect motor windings for insulation degradation or short circuits.",
        "urgency": "high",
    },
    "current": {
        "action": "Check electrical load, connections, and current draw against rated values.",
        "urgency": "medium",
    },
    "thermal_slope": {
        "action": "Check cooling system and ventilation; monitor for continued temperature rise.",
        "urgency": "high",
    },
    "thermal": {
        "action": "Inspect for overheating: check lubrication, cooling, and ambient temperature.",
        "urgency": "medium",
    },
    "acoustic": {
        "action": "Investigate unusual motor noise; check for loose components or cavitation.",
        "urgency": "medium",
    },
}


def _modality_of(feature_name):
    """Map a feature name to its modality / specific override key."""
    if feature_name in RECOMMENDATIONS:
        return feature_name
    for modality in ["acoustic", "vibration", "thermal", "current"]:
        if feature_name.startswith(modality):
            return modality
    return None


def recommend(top_features):
    """
    Args:
        top_features: list of (feature_name, contribution_fraction) tuples,
                       as returned by explainability.explain(...)

    Returns:
        dict with "action", "urgency", and "based_on" (the dominant feature)
    """
    if not top_features:
        return {"action": "No specific recommendation -- insufficient signal.", "urgency": "low", "based_on": None}

    dominant_feature, _ = top_features[0]
    key = _modality_of(dominant_feature)

    if key is None or key not in RECOMMENDATIONS:
        return {"action": "Schedule general inspection.", "urgency": "medium", "based_on": dominant_feature}

    rec = RECOMMENDATIONS[key]
    return {"action": rec["action"], "urgency": rec["urgency"], "based_on": dominant_feature}


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features
    from .autoencoder import train_all_autoencoders
    from .explainability import explain

    ds = generate_dataset(n_normal=200, n_fault_per_type=40)
    X, y, states, fault_types = extract_dataset_features(ds)
    autoencoders = train_all_autoencoders(X[y == 0])

    fault_indices = [i for i in range(len(y)) if y[i] == 1][:3]
    for idx in fault_indices:
        top_features = explain(autoencoders, X, idx)
        rec = recommend(top_features)
        print(f"Sample {idx} ({fault_types[idx]}) -> [{rec['urgency'].upper()}] {rec['action']} (based on: {rec['based_on']})")
