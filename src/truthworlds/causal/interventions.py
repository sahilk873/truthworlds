"""Counterfactual interchange, steering and ablation inside named subspaces.

The unit of analysis is a *counterfactual pair*: two prompts from the same replicate whose worlds
differ (w -> w') and whose claims are identical. Depending on the claim, that same world change

    makes it false      p == w       "break"
    makes it true       p == w'      "make"
    is irrelevant       otherwise    "neutral"

(with break/make swapped under negation). One world edit must therefore have *opposite* effects on
different claims. A fixed push along a truth direction cannot do this: it moves every claim the same
way. That sign flip is the causal signature of a relational computation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np
import torch

from truthworlds.geometry.subspace import ablate, interchange
from truthworlds.models.backend import Backend, Batch, Edit, PromptEncoder, Read, logit_difference
from truthworlds.worlds import Example


@dataclass(frozen=True)
class Pair:
    base: Example
    source: Example

    @property
    def kind(self) -> str:
        if self.base.truth == self.source.truth:
            return "neutral"
        return "make" if self.source.truth else "break"


@dataclass(frozen=True)
class Effect:
    block_id: str
    domain: str
    negated: bool
    kind: str
    operation: str
    subspace: str
    site: str
    layer: int
    base: float
    source: float
    patched: float

    @property
    def delta(self) -> float:
        return self.patched - self.base

    @property
    def flipped(self) -> bool:
        return (self.patched > 0) != (self.base > 0)

    def row(self) -> dict:
        return asdict(self) | {"delta": self.delta, "flipped": self.flipped}


def world_pairs(examples: Sequence[Example], n_per_kind: int, seed: int = 0) -> list[Pair]:
    """Same number of make/break/neutral pairs per block and polarity."""
    cells = {(e.block_id, e.r, e.w, e.p, e.negated): e for e in examples}
    pools: dict[tuple, list[Pair]] = {}
    for (block, r, w, p, negated), base in cells.items():
        for w2 in range(len(base.values)):
            if w2 == w:
                continue
            pair = Pair(base, cells[block, r, w2, p, negated])
            pools.setdefault((block, negated, pair.kind), []).append(pair)
    rng = np.random.default_rng(seed)
    out = []
    for pool in pools.values():
        picked = rng.choice(len(pool), min(n_per_kind, len(pool)), replace=False)
        out += [pool[i] for i in picked]
    return out


def _replace(donor: torch.Tensor) -> Callable:
    return lambda h: donor


def _swap(donor: torch.Tensor, basis: torch.Tensor) -> Callable:
    return lambda h: interchange(h.float(), donor, basis)


def _add(vector: torch.Tensor) -> Callable:
    return lambda h: h.float() + vector


def _mean_ablate(basis: torch.Tensor, mean: torch.Tensor) -> Callable:
    return lambda h: ablate(h.float(), basis, mean)


class Intervener:
    def __init__(self, backend: Backend, encoder: PromptEncoder, batch_size: int = 32):
        self.backend, self.encoder, self.batch_size = backend, encoder, batch_size
        self.answers = encoder.answer_ids()

    def _encode(self, examples: Sequence[Example]) -> Batch:
        return self.encoder.encode(
            [e.prompt for e in examples], [e.spans for e in examples], self.backend.device
        )

    def _basis(self, basis: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(basis, dtype=torch.float32, device=self.backend.device)

    def _effects(self, pairs, operation, subspace, site, layer, base, source, patched):
        return [
            Effect(
                p.base.block_id,
                p.base.domain,
                p.base.negated,
                p.kind,
                operation,
                subspace,
                site,
                layer,
                float(b),
                float(s),
                float(x),
            )
            for p, b, s, x in zip(pairs, base, source, patched, strict=True)
        ]

    def interchange(
        self,
        pairs: Sequence[Pair],
        layers: Sequence[int],
        site: str,
        subspaces: dict[int, dict[str, np.ndarray]],
    ) -> list[Effect]:
        """Move the counterfactual run's coordinates into the base run, one subspace at a time.

        `subspaces[layer]` holds named bases. "full" (the whole residual stream) is always added
        and is the ceiling the others are read against.
        """
        out = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i : i + self.batch_size]
            base, source = self._encode([p.base for p in chunk]), self._encode([p.source for p in chunk])
            clean = logit_difference(self.backend.run(base).logits, self.answers)
            run = self.backend.run(source, [Read(m, source.positions[site]) for m in layers])
            target = logit_difference(run.logits, self.answers)
            for layer, donor in zip(layers, run.reads, strict=True):
                donor = donor.float()
                edits: dict[str, Callable] = {"full": _replace(donor)}
                for name, basis in subspaces.get(layer, {}).items():
                    edits[name] = _swap(donor, self._basis(basis))
                for name, fn in edits.items():
                    patched = self.backend.run(base, edits=[Edit(layer, base.positions[site], fn)])
                    ld = logit_difference(patched.logits, self.answers)
                    out += self._effects(chunk, "interchange", name, site, layer, clean, target, ld)
        return out

    def steer(
        self,
        pairs: Sequence[Pair],
        layer: int,
        site: str,
        vectors: dict[str, np.ndarray],
    ) -> list[Effect]:
        """Add one fixed vector to every base run, whatever its claim."""
        out = []
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i : i + self.batch_size]
            base = self._encode([p.base for p in chunk])
            clean = logit_difference(self.backend.run(base).logits, self.answers)
            for name, vector in vectors.items():
                shift = _add(self._basis(vector))
                run = self.backend.run(base, edits=[Edit(layer, base.positions[site], shift)])
                ld = logit_difference(run.logits, self.answers)
                out += self._effects(chunk, "steer", name, site, layer, clean, clean, ld)
        return out

    def ablate(
        self,
        examples: Sequence[Example],
        layer: int,
        site: str,
        subspaces: dict[str, np.ndarray],
        mean: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Logit differences under mean-ablation of each subspace, plus the clean run."""
        mu = self._basis(mean)
        out: dict[str, list[np.ndarray]] = {"clean": [], **{n: [] for n in subspaces}}
        for i in range(0, len(examples), self.batch_size):
            batch = self._encode(examples[i : i + self.batch_size])
            pos = batch.positions[site]
            clean = logit_difference(self.backend.run(batch).logits, self.answers)
            out["clean"].append(clean.cpu().numpy())
            for name, basis in subspaces.items():
                edit = Edit(layer, pos, _mean_ablate(self._basis(basis), mu))
                run = self.backend.run(batch, edits=[edit])
                out[name].append(logit_difference(run.logits, self.answers).cpu().numpy())
        return {n: np.concatenate(v) for n, v in out.items()}


@dataclass(frozen=True)
class SignFlip:
    """Mean effects on claims the counterfactual makes true and makes false.

    `relational` = (make - break) / 2: how far one world edit moves the two claims *apart*.
    `offset`     = (make + break) / 2: how far it moves both claims the same way.
    `leakage`    = mean |effect| on claims the edit should not touch.
    """

    make: float
    broken: float
    leakage: float

    @property
    def relational(self) -> float:
        return (self.make - self.broken) / 2

    @property
    def offset(self) -> float:
        return (self.make + self.broken) / 2


def sign_flip(effects: Sequence[Effect]) -> SignFlip:
    def mean(kind: str) -> float:
        values = [e.delta for e in effects if e.kind == kind]
        return float(np.mean(values)) if values else float("nan")

    neutral = [abs(e.delta) for e in effects if e.kind == "neutral"]
    return SignFlip(mean("make"), mean("break"), float(np.mean(neutral)) if neutral else float("nan"))


def _signed(effects: Sequence[Effect], quantity: Callable[[Effect], float]) -> np.ndarray:
    """Per truth-changing pair, oriented so that "towards the counterfactual answer" is positive."""
    return np.array([quantity(e) * (1 if e.kind == "make" else -1) for e in effects if e.kind != "neutral"])


def total_effect(effects: Sequence[Effect]) -> float:
    """How far the verdict moves when the world really changes. Zero if the model ignores the world."""
    return float(_signed(effects, lambda e: e.source - e.base).mean())


def recovered(effects: Sequence[Effect]) -> float:
    """Share of the total effect that the intervention reproduces.

    A ratio of means is stable when some pairs barely change; averaging per-pair ratios is not.
    """
    total = total_effect(effects)
    return float(_signed(effects, lambda e: e.delta).mean()) / total if abs(total) > 1e-9 else float("nan")
