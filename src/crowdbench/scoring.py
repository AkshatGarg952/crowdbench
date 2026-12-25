"""Scoring methods and reliability metrics for CrowdBench."""

from __future__ import annotations

import math
from typing import Tuple


def compute_raw_accuracy(tp: int, fp: int, tn: int, fn: int) -> float:
    """How often a matcher's vote agrees with the observed outcome."""
    total = tp + fp + tn + fn
    if total == 0:
        return 0.5
    return (tp + tn) / total


def compute_balanced_accuracy_unadjusted(tp: int, fp: int, tn: int, fn: int) -> float:
    """Equal importance to accepted (TPR) and rejected (TNR) pairs, unadjusted."""
    pos = tp + fn
    neg = tn + fp
    tpr = (tp / pos) if pos > 0 else 0.5
    tnr = (tn / neg) if neg > 0 else 0.5
    return 0.5 * (tpr + tnr)


def compute_balanced_accuracy_with_ci(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    prior_strength: float = 10.0,
) -> Tuple[float, float, float, float]:
    """Balanced accuracy with neutral 0.5 starting score (shrinkage) and 95% CI.

    Returns (adjusted_score, ci_low, ci_high, uncertainty_half_width).
    """
    unadj = compute_balanced_accuracy_unadjusted(tp, fp, tn, fn)
    n = tp + fp + tn + fn
    if n == 0:
        return 0.5, 0.0, 1.0, 0.5

    # Shrinkage toward neutral 0.5 based on prior_strength
    weight = n / (n + prior_strength)
    adjusted = weight * unadj + (1.0 - weight) * 0.5

    # Approximate standard error for balanced accuracy
    pos = max(1, tp + fn)
    neg = max(1, tn + fp)
    tpr = (tp / (tp + fn)) if (tp + fn) > 0 else 0.5
    tnr = (tn / (tn + fp)) if (tn + fp) > 0 else 0.5
    se = 0.5 * math.sqrt((tpr * (1.0 - tpr)) / pos + (tnr * (1.0 - tnr)) / neg)
    half_width = min(0.5, 1.96 * se + (1.0 - weight) * 0.25)
    ci_low = max(0.0, adjusted - half_width)
    ci_high = min(1.0, adjusted + half_width)
    return adjusted, ci_low, ci_high, half_width


def compute_value_beyond_baseline(
    brier_matcher_sum: float,
    brier_baseline_sum: float,
    resolved: int,
) -> float:
    """Brier Skill Score: 1 - (Brier_matcher / Brier_baseline).

    Positive means the matcher's votes improve predictions beyond knowing only
    the running acceptance rate.
    """
    if resolved == 0 or brier_baseline_sum <= 1e-9:
        return 0.0
    return 1.0 - (brier_matcher_sum / brier_baseline_sum)
