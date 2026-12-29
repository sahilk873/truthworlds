"""Decision rules, set in advance of the main experiments. See docs/hypotheses.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from truthworlds.geometry.decompose import ProfileEstimator
from truthworlds.stats import Estimate, interval

SHARES = ("universal_truth", "universal_match", "local", "content")
VERDICTS = {
    "universal_truth": "universal direction",
    "universal_match": "polarity-blind comparator",
    "local": "context-bound direction",
    "content": "content-specific relation",
}
MAJORITY = 0.5


@dataclass(frozen=True)
class LayerResult:
    total: Estimate
    shares: dict[str, Estimate]
    verdict: str


def judge(estimator: ProfileEstimator, n_boot: int = 1000, seed: int = 0) -> LayerResult:
    """Name a geometry only if its share exceeds one half with 95% confidence; otherwise "mixed".

    No verdict is given unless interaction energy itself is distinguishable from zero. "Not detected" is
    a statement about power as much as about the model: a fitted probe can pick up a weaker signal.
    """
    point = estimator.profile()
    draws = estimator.bootstrap(n_boot, seed)
    total = interval(point.total, np.array([p.total for p in draws]))
    shares = {
        name: interval(point.shares()[name], np.array([p.shares()[name] for p in draws])) for name in SHARES
    }
    if total.low <= 0:
        verdict = "not detected"
    else:
        winners = [n for n in SHARES if shares[n].low > MAJORITY]
        verdict = VERDICTS[winners[0]] if winners else "mixed"
    return LayerResult(total, shares, verdict)


def onset(energies: list[Estimate], floor: float = 0.0) -> int | None:
    """First index from which the interval stays above `floor` for the rest of the sweep."""
    first = None
    for i, e in enumerate(energies):
        if e.low > floor:
            first = i if first is None else first
        else:
            first = None
    return first
