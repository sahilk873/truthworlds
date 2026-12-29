"""Cluster-aware inference. The unit of resampling is the block, never the prompt."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def interval(value: float, draws: np.ndarray, level: float = 0.95) -> Estimate:
    a = (1 - level) / 2
    low, high = np.quantile(draws, [a, 1 - a])
    return Estimate(float(value), float(low), float(high))


def cluster_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n: int = 2000,
    seed: int = 0,
) -> Estimate:
    """Percentile interval from resampling whole clusters."""
    values, clusters = np.asarray(values), np.asarray(clusters)
    members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        picked = rng.integers(len(members), size=len(members))
        draws.append(statistic(values[np.concatenate([members[i] for i in picked])]))
    return interval(statistic(values), np.array(draws))


def sign_flip_test(cluster_means: np.ndarray, n: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value for mean zero, by randomly flipping the sign of each cluster's effect."""
    x = np.asarray(cluster_means, float)
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(n, len(x)))
    null = np.abs((signs * x).mean(1))
    return float((1 + (null >= abs(x.mean()) - 1e-12).sum()) / (n + 1))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """FDR-adjusted p-values, for sweeps over layers and sites."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out
