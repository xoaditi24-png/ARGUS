"""
ARGUS - Per-Sensor Autoencoders (Stage 2)
============================================
One autoencoder per sensor modality (acoustic, vibration, thermal, current).
Each is trained ONLY on normal-operation feature vectors; reconstruction
error on unseen data becomes that sensor's anomaly score.

This is the "must-have" baseline from the proposal -- it must work before
layering the LSTM fusion model on top, and it also serves as the
independent per-sensor signal required by the dual-validation consensus
engine (Stage 5).

Implementation note: the proposal's target stack uses PyTorch for the
autoencoders. This module implements the same reconstruction-error concept
using scikit-learn's MLPRegressor (bottleneck hidden layer), so the full
pipeline runs with zero extra dependencies on constrained / offline
environments such as a Raspberry Pi. A drop-in PyTorch version can replace
`SensorAutoencoder` without changing any other module, since the public
interface (`fit`, `anomaly_score`, `is_anomaly`) stays the same.
"""

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_SCHEMA, get_sensor_slice


class SensorAutoencoder:
    """A bottleneck MLP autoencoder for a single sensor modality."""

    def __init__(self, modality, bottleneck=2, random_state=42):
        self.modality = modality
        start, end = get_sensor_slice(modality)
        self.slice_ = (start, end)
        input_size = end - start
        bottleneck = max(1, min(bottleneck, input_size - 1))

        self.scaler = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=(max(2, input_size), bottleneck, max(2, input_size)),
            activation="tanh",
            max_iter=2000,
            random_state=random_state,
        )
        self.threshold_ = None

    def _slice(self, X):
        s, e = self.slice_
        return X[:, s:e]

    def fit(self, X_normal, threshold_percentile=95):
        """Train on normal-operation feature vectors and calibrate the
        anomaly threshold from the resulting reconstruction-error
        distribution."""
        Xs = self._slice(X_normal)
        Xs_scaled = self.scaler.fit_transform(Xs)
        self.model.fit(Xs_scaled, Xs_scaled)

        recon = self.model.predict(Xs_scaled)
        errors = np.mean((Xs_scaled - recon) ** 2, axis=1)
        self.threshold_ = np.percentile(errors, threshold_percentile)
        return self

    def anomaly_score(self, X):
        """Per-sample reconstruction error (scalar anomaly score)."""
        Xs = self._slice(X)
        Xs_scaled = self.scaler.transform(Xs)
        recon = self.model.predict(Xs_scaled)
        return np.mean((Xs_scaled - recon) ** 2, axis=1)

    def per_feature_error(self, X):
        """Per-feature squared reconstruction error -- used by the
        explainability module to attribute anomalies to specific
        frequency bands / signal features."""
        Xs = self._slice(X)
        Xs_scaled = self.scaler.transform(Xs)
        recon = self.model.predict(Xs_scaled)
        return (Xs_scaled - recon) ** 2

    def is_anomaly(self, X):
        return self.anomaly_score(X) > self.threshold_


def train_all_autoencoders(X_train_normal):
    """Train one autoencoder per modality on normal-operation data only.

    Returns a dict {modality_name: fitted SensorAutoencoder}.
    """
    autoencoders = {}
    for modality in FEATURE_SCHEMA:
        ae = SensorAutoencoder(modality)
        ae.fit(X_train_normal)
        autoencoders[modality] = ae
    return autoencoders


def per_sensor_scores(autoencoders, X):
    """Return a dict {modality: anomaly_score_array} for all sensors."""
    return {m: ae.anomaly_score(X) for m, ae in autoencoders.items()}


def per_sensor_flags(autoencoders, X):
    """Return a dict {modality: boolean_anomaly_flag_array} for all sensors."""
    return {m: ae.is_anomaly(X) for m, ae in autoencoders.items()}


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features

    ds = generate_dataset(n_normal=200, n_fault_per_type=40)
    X, y, states, fault_types = extract_dataset_features(ds)

    X_normal = X[y == 0]
    autoencoders = train_all_autoencoders(X_normal)

    flags = per_sensor_flags(autoencoders, X)
    for modality, flag_arr in flags.items():
        # how often this sensor's autoencoder flags an anomaly when label==1
        detected = flag_arr[y == 1].mean()
        false_pos = flag_arr[y == 0].mean()
        print(f"{modality:10s} | fault-detect rate: {detected:.2f} | false-positive rate: {false_pos:.2f}")
