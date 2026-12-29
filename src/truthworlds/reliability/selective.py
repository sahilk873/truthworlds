"""Selective prediction: when should the model decline to give a verdict?"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def risk_coverage(score: np.ndarray, hit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error rate among the most confident fraction, for every coverage 1/n ... 1."""
    order = np.argsort(-np.asarray(score, float), kind="stable")
    errors = np.cumsum(~np.asarray(hit, bool)[order])
    n = np.arange(1, len(order) + 1)
    return n / len(order), errors / n


def aurc(score: np.ndarray, hit: np.ndarray) -> float:
    return float(risk_coverage(score, hit)[1].mean())


def excess_aurc(score: np.ndarray, hit: np.ndarray) -> float:
    """AURC above a perfect ranking: isolates confidence quality from raw accuracy."""
    return aurc(score, hit) - aurc(np.asarray(hit, float), hit)


def risk_controlled_threshold(
    score: np.ndarray, hit: np.ndarray, target: float, delta: float = 0.05, candidates: int = 20
) -> float | None:
    """Lowest confidence threshold whose error rate is <= `target` with probability 1 - `delta`.

    Clopper-Pearson upper bounds, Bonferroni-corrected over a grid of candidate thresholds
    (cf. Geifman & El-Yaniv, 2017). Returns None if no threshold can be certified. The guarantee
    holds for exchangeable data; how it breaks under distribution shift is what we measure.
    """
    score, hit = np.asarray(score, float), np.asarray(hit, bool)
    grid = np.unique(np.quantile(score, np.linspace(0, 1, candidates, endpoint=False)))
    for t in grid:
        kept = hit[score >= t]
        n, errors = len(kept), int((~kept).sum())
        upper = 1.0 if errors == n else beta.ppf(1 - delta / len(grid), errors + 1, n - errors)
        if upper <= target:
            return float(t)
    return None


def selective_risk(score: np.ndarray, hit: np.ndarray, threshold: float) -> tuple[float, float]:
    """(coverage, error rate among accepted)."""
    kept = np.asarray(score) >= threshold
    if not kept.any():
        return 0.0, float("nan")
    return float(kept.mean()), float((~np.asarray(hit, bool)[kept]).mean())
