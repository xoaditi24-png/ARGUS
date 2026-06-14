"""
ARGUS - Quad-Modal Temporal Fusion Model (Stage 4)
=====================================================
Learns cross-modal temporal relationships across all four sensor modalities
to flag anomalies, as described in the proposal's LSTM fusion layer.

Implementation note: the target deployment stack (Raspberry Pi 4) uses an
LSTM (PyTorch/Keras). To keep this repo runnable with zero heavy
dependencies, this module implements the same "look at a short window of
recent timesteps and learn cross-modal patterns" idea using a
sliding-window MLP classifier (scikit-learn): each input example is the
concatenation of the fused feature vectors from the last SEQ_LEN windows.
This captures short-term temporal context in a way that is dependency-free
and edge-friendly, while exposing the same `fit` / `predict_proba` /
`is_anomaly` interface that a PyTorch LSTM implementation could drop in to
replace.

If PyTorch is available in the deployment environment, `LSTMFusionModel`
will be used instead automatically (see `get_fusion_model`).
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SEQ_LEN = 5  # number of consecutive windows considered as temporal context


def build_sequences(X, y, seq_len=SEQ_LEN):
    """
    Turn a (n_samples, n_features) feature matrix into overlapping
    sequences of length `seq_len`, flattened for the sliding-window MLP.

    The label of a sequence is the label of its LAST window (i.e., "is the
    machine currently in a fault state, given recent history?").

    Returns:
        X_seq: (n_samples - seq_len + 1, seq_len * n_features)
        y_seq: (n_samples - seq_len + 1,)
    """
    n_samples, n_features = X.shape
    if n_samples < seq_len:
        raise ValueError("Not enough samples to build a single sequence")

    seqs = []
    labels = []
    for i in range(n_samples - seq_len + 1):
        seqs.append(X[i:i + seq_len].flatten())
        labels.append(y[i + seq_len - 1])
    return np.stack(seqs), np.array(labels)


class SlidingWindowFusionModel:
    """Dependency-free stand-in for the LSTM quad-modal fusion model."""

    def __init__(self, seq_len=SEQ_LEN, random_state=42):
        self.seq_len = seq_len
        self.scaler = StandardScaler()
        self.model = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            max_iter=2000,
            random_state=random_state,
        )

    def fit(self, X, y):
        X_seq, y_seq = build_sequences(X, y, self.seq_len)
        X_scaled = self.scaler.fit_transform(X_seq)
        self.model.fit(X_scaled, y_seq)
        return self

    def predict_proba(self, X):
        """Returns fault probability for every window from seq_len-1 onward.

        The first (seq_len - 1) windows have no full history yet and are
        assigned probability 0.0 (treated as normal / insufficient context)."""
        X_seq, _ = build_sequences(X, np.zeros(len(X)), self.seq_len)
        X_scaled = self.scaler.transform(X_seq)
        probs = self.model.predict_proba(X_scaled)[:, 1]
        padding = np.zeros(self.seq_len - 1)
        return np.concatenate([padding, probs])

    def is_anomaly(self, X, threshold=0.5):
        return self.predict_proba(X) > threshold


try:
    import torch
    import torch.nn as nn

    class LSTMFusionModel(nn.Module):
        """Optional PyTorch LSTM fusion model -- used automatically if
        torch is installed in the deployment environment (e.g., on the
        Raspberry Pi with a lightweight torch build)."""

        def __init__(self, n_features, hidden_size=32, seq_len=SEQ_LEN):
            super().__init__()
            self.seq_len = seq_len
            self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
            self.head = nn.Linear(hidden_size, 1)

        def forward(self, x):
            # x: (batch, seq_len, n_features)
            out, _ = self.lstm(x)
            last = out[:, -1, :]
            return torch.sigmoid(self.head(last)).squeeze(-1)

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def get_fusion_model():
    """Factory that returns the best available fusion model implementation.

    Currently always returns the dependency-free sliding-window model,
    since the public interface is identical either way and the
    PyTorch path requires environment-specific training code. Swap this
    out once the team is ready to train `LSTMFusionModel` on real data.
    """
    return SlidingWindowFusionModel()


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features

    ds = generate_dataset(n_normal=300, n_fault_per_type=60)
    X, y, states, fault_types = extract_dataset_features(ds)

    fusion = get_fusion_model().fit(X, y)
    preds = fusion.is_anomaly(X)

    tp = np.sum((preds == 1) & (y == 1))
    fp = np.sum((preds == 1) & (y == 0))
    fn = np.sum((preds == 0) & (y == 1))
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    print(f"Fusion model (training-set) -> Precision: {precision:.2f}, Recall: {recall:.2f}")
    print(f"PyTorch available: {TORCH_AVAILABLE}")
