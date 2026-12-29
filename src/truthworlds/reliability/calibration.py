"""Confidence calibration for binary verdicts. `p` is P(True); `y` is the symbolic label."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


@dataclass(frozen=True)
class Bin:
    confidence: float
    accuracy: float
    count: int


def confidence(p: np.ndarray) -> np.ndarray:
    return np.maximum(p, 1 - p)


def correct(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (p > 0.5) == np.asarray(y, bool)


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[Bin]:
    """Equal-mass bins: verdict confidences pile up near 1, where equal-width bins leave gaps."""
    conf, hit = confidence(p), correct(p, y)
    order = np.argsort(conf, kind="stable")
    return [
        Bin(float(conf[i].mean()), float(hit[i].mean()), len(i))
        for i in np.array_split(order, min(n_bins, len(p)))
    ]


def expected_calibration_error(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = reliability_bins(p, y, n_bins)
    return sum(b.count * abs(b.confidence - b.accuracy) for b in bins) / len(p)


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - np.asarray(y, float)) ** 2))


def fit_temperature(logit_diff: np.ndarray, y: np.ndarray) -> float:
    """Scalar T minimising NLL of sigmoid(logit_diff / T). Accuracy is unchanged by construction."""
    y = np.asarray(y, float)

    def nll(log_t: float) -> float:
        z = logit_diff / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    return float(np.exp(minimize_scalar(nll, bounds=(-4, 6), method="bounded").x))


def probability(logit_diff: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    return expit(np.asarray(logit_diff, float) / temperature)
