"""Preference pairs from symbolic worlds, labelled by a chosen evaluator."""

from __future__ import annotations

from collections.abc import Sequence

from truthworlds.models.backend import PromptEncoder
from truthworlds.posttraining.evaluators import Evaluator
from truthworlds.worlds import Example, Truth

_OTHER = {Truth.TRUE.value: Truth.FALSE.value, Truth.FALSE.value: Truth.TRUE.value}


def preference_rows(examples: Sequence[Example], evaluator: Evaluator, encoder: PromptEncoder) -> list[dict]:
    """`prompt` / `chosen` / `rejected` rows in TRL's standard text format.

    The two answers differ in one word, so neither length nor style can carry the preference.
    """
    bos = encoder.tokenizer.bos_token
    rows = []
    for ex in examples:
        prompt = encoder.format(ex.prompt)
        if encoder.chat and bos:
            prompt = prompt.removeprefix(bos)  # TRL adds it back when tokenising
        verdict = evaluator(ex)
        if verdict in _OTHER:
            other = _OTHER[verdict]
        else:  # undetermined claims: reward abstention over a confident guess
            other = Truth.FALSE.value if ex.negated else Truth.TRUE.value
        rows.append(
            {
                "prompt": prompt,
                "chosen": f" {verdict}",
                "rejected": f" {other}",
            }
        )
    return rows
