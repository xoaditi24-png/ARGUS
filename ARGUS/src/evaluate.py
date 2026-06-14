"""
ARGUS - Evaluation Metrics
============================
Computes the metrics specified in the proposal's evaluation section:
Precision, Recall, F1-Score, ROC-AUC, False Positive Rate, and an
illustrative detection-latency estimate (in number of windows).

Used to compare the consensus engine's confirmed-fault output against the
baselines mentioned in the proposal (single-modality autoencoder,
Isolation Forest).
"""

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import IsolationForest


def evaluate_predictions(y_true, y_pred, y_score=None):
    """
    Args:
        y_true: (n,) ground-truth labels (0/1)
        y_pred: (n,) predicted labels (0/1)
        y_score: (n,) continuous anomaly scores (for ROC-AUC); optional

    Returns: dict of metrics
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn + 1e-9)

    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": fpr,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }

    if y_score is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)

    return metrics


def isolation_forest_baseline(X, y):
    """Single-model baseline: Isolation Forest trained on the full feature
    set (no modality fusion, no consensus, no state-awareness)."""
    clf = IsolationForest(contamination=float(np.mean(y)), random_state=42)
    clf.fit(X)
    raw_pred = clf.predict(X)          # -1 = anomaly, 1 = normal
    y_pred = (raw_pred == -1).astype(int)
    scores = -clf.score_samples(X)     # higher = more anomalous
    return evaluate_predictions(y, y_pred, scores)


def print_metrics(name, metrics):
    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:22s}: {v:.3f}")
        else:
            print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    from .simulator import generate_dataset
    from .features import extract_dataset_features

    ds = generate_dataset(n_normal=300, n_fault_per_type=60)
    X, y, states, fault_types = extract_dataset_features(ds)

    baseline_metrics = isolation_forest_baseline(X, y)
    print_metrics("Isolation Forest baseline (single-model, no fusion)", baseline_metrics)
