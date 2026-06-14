"""
ARGUS - Operational State Detector (Stage 3)
===============================================
Classifies the machine's current operating phase (startup / full_load / idle)
using KMeans clustering on RPM, load, and current-draw-derived features, as
specified in the proposal. The cluster assignment is later used to select a
per-state anomaly threshold for each sensor autoencoder, so that (for
example) a vibration level that is normal during full load is not flagged as
anomalous during idle.

State features used for clustering:
    - estimated RPM      (from the vibration dominant frequency * 60)
    - current RMS         (load proxy)
    - vibration RMS        (load proxy)

Cluster IDs from KMeans are arbitrary, so after fitting we map each cluster
to a human-readable state name by ranking clusters on mean current draw
(idle = lowest, startup = middle, full_load = highest). This mapping is a
reasonable heuristic for this simulated motor and should be re-validated
against real labeled data once the hardware rig is running.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .features import get_sensor_slice

STATE_NAMES_BY_LOAD_RANK = ["idle", "startup", "full_load"]


def _state_proxy_features(X):
    """Extract the 3 features used for state clustering from the fused
    feature vector: estimated RPM, current RMS, vibration RMS."""
    vib_start, vib_end = get_sensor_slice("vibration")
    cur_start, cur_end = get_sensor_slice("current")

    vibration_rms = X[:, vib_start + 8]       # index of "vibration_rms"
    dom_freq = X[:, vib_start + 9]            # index of "vibration_dom_freq"
    current_rms = X[:, cur_start + 0]         # index of "current_rms"

    estimated_rpm = dom_freq * 60.0
    return np.stack([estimated_rpm, current_rms, vibration_rms], axis=1)


class StateDetector:
    def __init__(self, n_states=3, random_state=42):
        self.n_states = n_states
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=n_states, random_state=random_state, n_init=10)
        self.cluster_to_state = {}

    def fit(self, X):
        proxy = _state_proxy_features(X)
        proxy_scaled = self.scaler.fit_transform(proxy)
        labels = self.kmeans.fit_predict(proxy_scaled)

        # Rank clusters by mean current draw (load proxy) -> idle < startup < full_load
        cluster_current = {}
        for c in range(self.n_states):
            cluster_current[c] = proxy[labels == c, 1].mean()
        ranked = sorted(cluster_current, key=lambda c: cluster_current[c])

        for rank, cluster_id in enumerate(ranked):
            self.cluster_to_state[cluster_id] = STATE_NAMES_BY_LOAD_RANK[rank]
        return self

    def predict(self, X):
        proxy = _state_proxy_features(X)
        proxy_scaled = self.scaler.transform(proxy)
        clusters = self.kmeans.predict(proxy_scaled)
        return np.array([self.cluster_to_state[c] for c in clusters])


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features

    ds = generate_dataset(n_normal=200, n_fault_per_type=0)
    X, y, true_states, _ = extract_dataset_features(ds)

    detector = StateDetector().fit(X)
    pred_states = detector.predict(X)

    correct = np.mean(np.array(true_states) == pred_states)
    print(f"State detection accuracy vs ground truth: {correct:.2%}")
    print("Cluster -> state mapping:", detector.cluster_to_state)
