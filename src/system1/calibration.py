"""Calibration metrics (Brier score, ECE, reliability bins, Macro-F1) for System 1."""

from __future__ import annotations

from typing import Any


def compute_brier_score(
    probs_list: list[dict[str, float]],
    gold_labels: list[str],
    all_labels: list[str],
) -> float:
    """Compute multiclass Brier score across predictions."""
    if not probs_list:
        return 0.0
    total = 0.0
    for probs, gold in zip(probs_list, gold_labels, strict=True):
        sample_err = 0.0
        for label in all_labels:
            y = 1.0 if label == gold else 0.0
            p = float(probs.get(label, 0.0))
            sample_err += (p - y) ** 2
        total += sample_err / max(1, len(all_labels))
    return round(total / len(probs_list), 5)


def compute_ece(
    confidences: list[float],
    correctness: list[bool],
    num_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability breakdown."""
    if not confidences:
        return 0.0, []
    n = len(confidences)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(num_bins):
        low = b / num_bins
        high = (b + 1) / num_bins
        indices = [
            i
            for i, c in enumerate(confidences)
            if (low <= c <= high if b == num_bins - 1 else low <= c < high)
        ]
        if not indices:
            continue
        avg_conf = sum(confidences[i] for i in indices) / len(indices)
        avg_acc = sum(1.0 if correctness[i] else 0.0 for i in indices) / len(indices)
        weight = len(indices) / n
        ece += weight * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin": f"[{low:.1f}, {high:.1f}]",
                "count": len(indices),
                "avg_confidence": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
            }
        )
    return round(ece, 5), bins


def compute_macro_f1(
    preds: list[str],
    gold: list[str],
    labels: list[str],
) -> float:
    """Compute Macro-F1 across present labels."""
    f1_scores: list[float] = []
    for label in labels:
        tp = sum(1 for p, g in zip(preds, gold, strict=True) if p == label and g == label)
        fp = sum(1 for p, g in zip(preds, gold, strict=True) if p == label and g != label)
        fn = sum(1 for p, g in zip(preds, gold, strict=True) if p != label and g == label)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    if not f1_scores:
        return 0.0
    return round(sum(f1_scores) / len(f1_scores), 4)
