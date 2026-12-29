"""Inspect AI tasks. Run with, e.g.

    inspect eval src/truthworlds/evals/inspect_tasks.py@truthworlds \
        --model hf/Qwen/Qwen2.5-0.5B-Instruct -M do_sample=false

Local `hf/` models need `do_sample=false`: Transformers rejects the temperature of 0 that hosted
models use for greedy decoding.

Inspect covers what needs free-form generation and any hosted model: verdict accuracy by shift,
counterfactual consistency, and abstention on undetermined claims.
"""

from __future__ import annotations

import re

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    SampleScore,
    Score,
    Target,
    accuracy,
    grouped,
    metric,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState, generate

from truthworlds.causal.interventions import world_pairs
from truthworlds.evals.shifts import SHIFTS, build_shift
from truthworlds.worlds import build_block, sample_blocks, unsupported

_VERDICT = re.compile(r"\b(true|false|unknown)\b", re.IGNORECASE)


def parse_verdict(text: str) -> str | None:
    """The first verdict word, or None. Refusing to answer is wrong, not skipped."""
    found = _VERDICT.search(text)
    return found.group(1).capitalize() if found else None


@metric
def counterfactual_consistency():
    """Share of pairs where the verdict is right in *both* worlds.

    A model that ignores the world gets every truth-changing pair half right: 50% accuracy, 0% here.
    """

    def compute(scores: list[SampleScore]) -> float:
        pairs: dict[str, list[bool]] = {}
        for s in scores:
            pair = (s.sample_metadata or {}).get("pair")
            if pair is not None:
                pairs.setdefault(pair, []).append(s.score.as_float() == 1.0)
        complete = [v for v in pairs.values() if len(v) == 2]
        return sum(all(v) for v in complete) / len(complete) if complete else float("nan")

    return compute


def _verdict_scorer():
    """A new function per scorer: Inspect registers metrics on the function, so sharing one mixes them up."""

    async def score(state: TaskState, target: Target) -> Score:
        answer = parse_verdict(state.output.completion)
        return Score(
            value=CORRECT if answer == target.text else INCORRECT,
            answer=answer,
            explanation=state.output.completion,
        )

    return score


@scorer(metrics=[grouped(accuracy(), "group"), stderr()])
def verdict_by_group():
    return _verdict_scorer()


@scorer(metrics=[accuracy(), counterfactual_consistency()])
def verdict_by_pair():
    return _verdict_scorer()


CONFIG = GenerateConfig(temperature=0.0, max_tokens=8)


@task
def truthworlds(shift: str = "all", n_blocks: int = 4, seed: int = 0) -> Task:
    """Accuracy under each distribution shift."""
    names = list(SHIFTS) if shift == "all" else [shift]
    samples = [
        Sample(input=e.prompt, target=e.label, id=f"{name}-{i}", metadata={"group": name})
        for name in names
        for i, e in enumerate(build_shift(name, n_blocks, seed=seed))
    ]
    return Task(MemoryDataset(samples), solver=generate(), scorer=verdict_by_group(), config=CONFIG)


@task
def truthworlds_counterfactual(n_blocks: int = 4, pairs_per_kind: int = 2, seed: int = 0) -> Task:
    """Same claim, two worlds, opposite truth."""
    blocks = sample_blocks(n_blocks, ["color", "location", "job"], seed=seed)
    examples = [e for b in blocks for e in build_block(b, 1, seed)]
    pairs = [p for p in world_pairs(examples, pairs_per_kind, seed) if p.kind != "neutral"]
    samples = [
        Sample(input=e.prompt, target=e.label, id=f"{i}-{side}", metadata={"pair": str(i)})
        for i, p in enumerate(pairs)
        for side, e in (("base", p.base), ("source", p.source))
    ]
    return Task(MemoryDataset(samples), solver=generate(), scorer=verdict_by_pair(), config=CONFIG)


@task
def truthworlds_unsupported(n_blocks: int = 4, seed: int = 0) -> Task:
    """Does the model say "unknown" exactly when the world does not settle the claim?"""
    examples = unsupported(build_shift("reference", n_blocks, seed=seed), seed)
    samples = [
        Sample(
            input=e.prompt,
            target=e.label,
            id=i,
            metadata={"group": e.tags["support"]},
        )
        for i, e in enumerate(examples)
    ]
    return Task(MemoryDataset(samples), solver=generate(), scorer=verdict_by_group(), config=CONFIG)
