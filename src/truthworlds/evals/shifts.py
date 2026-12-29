"""Behavioural test sets, one named distribution shift each.

`reference` is the condition everything is tuned on. Every other set changes exactly one thing, so
an accuracy drop is attributable. Each also defeats at least one shortcut:

    shift             changes                       shortcut that fails
    heldout_content   entities and values           memorised vocabulary
    heldout_domain    attribute family              domain-specific matching
    paraphrase        claim wording                 template matching
    inverse           claim argument order          position of the value token
    embedded          scope of negation             local "not" detection
    updated           value stated, then replaced   entity-value co-occurrence
    alias             value never stated directly   entity-value co-occurrence
    prior_conflict    world contradicts knowledge   commonsense plausibility
"""

from __future__ import annotations

from truthworlds.worlds import DOMAINS, Example, balanced, build_block, sample_blocks

_SEEN = ("color", "location", "job")
SHIFTS: dict[str, dict] = {
    "reference": {},
    "heldout_content": {"split": "heldout"},
    "heldout_domain": {"domains": ("pet",)},
    "paraphrase": {"forms": ("paraphrase",)},
    "inverse": {"forms": ("inverse",)},
    "embedded": {"forms": ("embedded",)},
    "updated": {"scenarios": ("updated",)},
    "alias": {"scenarios": ("alias",)},
    "prior_conflict": {"domains": ("canonical",), "split": "all"},  # only 8 entities have a prior
}


def build_shift(name: str, n_blocks: int = 4, replicates: int = 1, seed: int = 0) -> list[Example]:
    """Balanced over label, polarity and match."""
    spec = {"domains": _SEEN, **SHIFTS[name]}
    blocks = sample_blocks(n_blocks, seed=seed, **spec)
    examples = [e for b in blocks for e in build_block(b, replicates, seed)]
    if name == "prior_conflict":
        examples = [e for e in examples if e.values[e.w] != DOMAINS["canonical"].priors[e.entity]]
    return balanced(examples, seed)
