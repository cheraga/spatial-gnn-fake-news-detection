import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)


def binary_metrics(y_true, probabilities, threshold=0.5):
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    probabilities = np.asarray(probabilities).reshape(-1)
    predictions = (probabilities >= threshold).astype(int)
    result = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_true, probabilities),
    }
    result["roc_auc"] = (
        roc_auc_score(y_true, probabilities)
        if len(np.unique(y_true)) == 2 else float("nan")
    )
    return result


def best_f1_threshold(y_true, probabilities):
    """Select threshold using validation data only."""
    candidates = np.unique(np.concatenate([
        np.asarray(probabilities).reshape(-1),
        np.array([0.5])
    ]))
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        score = binary_metrics(y_true, probabilities, float(threshold))["f1"]
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return best_threshold, best_f1