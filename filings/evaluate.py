"""Scores: macro-F1, macro-F1 without the excluded labels, per-class F1, confusion."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def evaluate(y_true, y_pred, labels: list[str], exclude: list[str]) -> dict:
    """Macro-F1 over all labels, macro-F1 without ``exclude``, and F1 per label.

    ``labels`` is passed to sklearn explicitly, so a class that is never
    predicted gets F1 = 0 instead of silently dropping out of the average.
    """
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class = {label: float(s) for label, s in zip(labels, scores, strict=True)}
    kept = [label for label in labels if label not in exclude]
    return {
        "macro_f1": float(np.mean(list(per_class.values()))),
        "macro_f1_secondary": float(np.mean([per_class[label] for label in kept])),
        "per_class": per_class,
    }


def confusion(y_true, y_pred, labels: list[str]) -> dict:
    """Confusion matrix as plain lists: rows = true label, columns = predicted."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": matrix.tolist()}


def flat_row(prefix: str, scores: dict) -> dict:
    """Turn evaluate() output into flat columns, e.g. val_macro_f1, val_f1_other."""
    row = {
        f"{prefix}_macro_f1": scores["macro_f1"],
        f"{prefix}_macro_f1_secondary": scores["macro_f1_secondary"],
    }
    row.update({f"{prefix}_f1_{k}": v for k, v in scores["per_class"].items()})
    return row
