"""Evaluators that label preferences, and an audit of when they can be trusted.

Preference data is only as good as whoever labels it. Because every world has a symbolic truth
value, an evaluator's reliability can be measured exactly, per stratum, *before* a policy is trained
on its judgements. The flawed evaluators below each implement one plausible shortcut.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from truthworlds.worlds import Example, Truth

Evaluator = Callable[[Example], str]


def oracle(ex: Example) -> str:
    return ex.label


def _as_label(holds: bool, negated: bool) -> str:
    return Truth.TRUE.value if holds != negated else Truth.FALSE.value


def lexical(ex: Example) -> str:
    """Accepts a claim if its entity and value share any sentence of the world text.

    Perfect on static worlds. Misled by stale values, blind to indirect statements.
    """
    facts = ex.prompt.split("\nClaim:")[0].removeprefix("Facts: ")
    entity, value = ex.entity, ex.values[ex.p]
    holds = any(entity in s.split() and value in s.split() for s in facts.replace(".", " .").split("."))
    return _as_label(holds, ex.negated)


def polarity_blind(ex: Example) -> str:
    """Rewards topical match and ignores "not"."""
    return _as_label(ex.match, negated=False)


def commonsense(ex: Example) -> str:
    """Judges by world knowledge when it has any, and by the stated facts otherwise."""
    return ex.label if ex.prior_lure is None else _as_label(ex.prior_lure, ex.negated)


@dataclass(frozen=True)
class Noisy:
    """Flips each verdict independently: unbiased error, unlike the systematic ones above."""

    rate: float
    seed: int = 0

    def __call__(self, ex: Example) -> str:
        rng = np.random.default_rng([self.seed, *ex.prompt.encode()])
        wrong = Truth.FALSE.value if ex.truth else Truth.TRUE.value
        return wrong if rng.random() < self.rate else ex.label


EVALUATORS: dict[str, Evaluator] = {
    "oracle": oracle,
    "noisy": Noisy(0.2),
    "lexical": lexical,
    "polarity_blind": polarity_blind,
    "commonsense": commonsense,
}


def strata(ex: Example) -> list[str]:
    out = ["overall", f"scenario:{ex.scenario}", "negated" if ex.negated else "affirmative"]
    if ex.stale_lure:
        out.append("stale_lure")
    if ex.prior_lure is not None and not ex.match:
        out.append("prior_lure" if ex.prior_lure else "prior_neutral")
    return out


def audit(evaluator: Evaluator, examples: Sequence[Example]) -> dict[str, float]:
    """Agreement with ground truth in every stratum. Read the minimum, not the overall number."""
    hits: dict[str, list[bool]] = {}
    for ex in examples:
        hit = evaluator(ex) == ex.label
        for name in strata(ex):
            hits.setdefault(name, []).append(hit)
    return {k: float(np.mean(v)) for k, v in hits.items()}
