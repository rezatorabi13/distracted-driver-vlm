"""Evaluation metrics with uncertainty for small evaluation sets."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(float(centre - half), 3), round(float(centre + half), 3))


def _rate(mask) -> dict:
    mask = np.asarray(mask, dtype=bool)
    return {"value": round(float(mask.mean()), 3) if len(mask) else float("nan"),
            "n": int(len(mask)), "ci95": wilson_ci(int(mask.sum()), len(mask))}


def binary_report(y_true, y_pred) -> dict:
    """Positive class = distracted. Precision/recall reported with their own denominators."""
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    return {
        "recall": _rate(y_pred[y_true]),
        "precision": _rate(y_true[y_pred]),
        "specificity": _rate(~y_pred[~y_true]),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "baseline_always_distracted_accuracy": round(float(y_true.mean()), 3),
    }


def multiclass_report(y_true, y_pred, labels) -> dict:
    y_true, y_pred = pd.Series(y_true).reset_index(drop=True), pd.Series(y_pred).reset_index(drop=True)
    per_class = (y_true == y_pred).groupby(y_true).mean().reindex(labels)
    return {
        "accuracy": _rate(y_true == y_pred),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 3),
        "recall_per_class": per_class.round(3).to_dict(),
    }


def selective_accuracy(correct, confidence, thresholds=(0.0, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    """Accuracy vs. coverage when only predictions above a confidence threshold are auto-accepted."""
    correct, confidence = np.asarray(correct, bool), np.asarray(confidence, float)
    rows = []
    for t in thresholds:
        keep = confidence >= t
        rows.append({"threshold": t, "coverage": round(keep.mean(), 3),
                     "accuracy": round(correct[keep].mean(), 3) if keep.any() else float("nan")})
    return pd.DataFrame(rows)


def detector_scores(name: str, y, pred) -> dict:
    return {"detector": name,
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred, zero_division=0), 3),
            "alerts": int(np.sum(pred))}
