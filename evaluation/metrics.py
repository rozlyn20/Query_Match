"""Evaluation metrics (implemented directly so they are easy to explain)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """[[TN, FP], [FN, TP]] with 1 = duplicate."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return np.array([[tn, fp], [fn, tp]])


def classification_metrics(y_true, y_pred) -> dict:
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"accuracy": (tp + tn) / total if total else 0.0, "precision": precision,
            "recall": recall, "f1": f1, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def threshold_curve(y_true, scores, grid=None) -> pd.DataFrame:
    grid = np.round(np.arange(0.0, 1.0001, 0.01), 2) if grid is None else grid
    scores = np.asarray(scores)
    rows = []
    for t in grid:
        m = classification_metrics(y_true, scores >= t)
        rows.append({"threshold": float(t), **{k: m[k] for k in ("precision", "recall", "f1")}})
    return pd.DataFrame(rows)


def best_threshold(y_true, scores, grid=None) -> tuple[float, float, pd.DataFrame]:
    """Threshold maximising F1 on the data given (call this on VALIDATION data only)."""
    curve = threshold_curve(y_true, scores, grid)
    best = np.flatnonzero(curve["f1"].to_numpy() >= curve["f1"].max() - 1e-12)
    row = curve.iloc[best[len(best) // 2]]            # middle of the tied plateau
    return float(row["threshold"]), float(row["f1"]), curve


# ---------------------------------------------------------------- ranking metrics
def precision_at_k(ranked, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / k if k > 0 else 0.0


def recall_at_k(ranked, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def hit_at_k(ranked, relevant: set, k: int) -> float:
    return float(bool(set(ranked[:k]) & relevant))


def reciprocal_rank(ranked, relevant: set) -> float:
    for pos, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / pos
    return 0.0
