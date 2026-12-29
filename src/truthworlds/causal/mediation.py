"""Causal mediation: through which token, layer and component does the world reach the verdict?

For a base prompt x and counterfactual x' (world changed, claim fixed), with mediator M:

    total effect      TE  = Y(x')            - Y(x)
    indirect effect   NIE = Y(x,  M := M(x'))  - Y(x)     sufficient to carry the change
    direct effect     NDE = Y(x', M := M(x))   - Y(x)     what remains when M is held fixed

TE = NIE + NDE only when the mediator does not interact with the rest of the computation; the gap is
reported instead of being assumed away.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from torch import Tensor

from truthworlds.causal.interventions import Intervener, Pair
from truthworlds.models.backend import Edit, Read, logit_difference


@dataclass(frozen=True)
class Mediator:
    layer: int
    site: str
    component: str = "resid_post"
    head: int | None = None

    def __post_init__(self) -> None:
        if (self.head is not None) != (self.component == "z"):
            raise ValueError("head-level mediators use component 'z', and only those")


@dataclass(frozen=True)
class Mediation:
    mediator: Mediator
    total: np.ndarray  # one entry per pair, signed so that "towards the counterfactual" is positive
    indirect: np.ndarray
    direct: np.ndarray

    @property
    def interaction(self) -> np.ndarray:
        return self.total - self.indirect - self.direct

    @property
    def proportion(self) -> float:
        return float(self.indirect.sum() / self.total.sum())


def _replace(donor: Tensor, head: int | None):
    def fn(h: Tensor) -> Tensor:
        if head is None:
            return donor
        out = h.clone()
        out[:, head] = donor[:, head]
        return out

    return fn


def mediate(intervener: Intervener, pairs: Sequence[Pair], mediators: Sequence[Mediator]) -> list[Mediation]:
    pairs = [p for p in pairs if p.kind != "neutral"]
    if not pairs:
        raise ValueError("mediation needs pairs whose truth value changes")
    backend, answers = intervener.backend, intervener.answers
    total: list[np.ndarray] = []
    indirect: list[list[np.ndarray]] = [[] for _ in mediators]
    direct: list[list[np.ndarray]] = [[] for _ in mediators]

    for i in range(0, len(pairs), intervener.batch_size):
        chunk = pairs[i : i + intervener.batch_size]
        sign = np.array([1.0 if p.kind == "make" else -1.0 for p in chunk])
        base = intervener._encode([p.base for p in chunk])
        source = intervener._encode([p.source for p in chunk])
        run_b = backend.run(base, [Read(m.layer, base.positions[m.site], m.component) for m in mediators])
        run_s = backend.run(source, [Read(m.layer, source.positions[m.site], m.component) for m in mediators])
        y0 = logit_difference(run_b.logits, answers).cpu().numpy()
        y1 = logit_difference(run_s.logits, answers).cpu().numpy()
        total.append(sign * (y1 - y0))
        for n, m in enumerate(mediators):
            for batch, donor, store in (
                (base, run_s.reads[n], indirect[n]),
                (source, run_b.reads[n], direct[n]),
            ):
                edit = Edit(m.layer, batch.positions[m.site], _replace(donor, m.head), m.component)
                y = logit_difference(backend.run(batch, edits=[edit]).logits, answers)
                store.append(sign * (y.cpu().numpy() - y0))

    te = np.concatenate(total)
    return [
        Mediation(m, te, np.concatenate(a), np.concatenate(b))
        for m, a, b in zip(mediators, indirect, direct, strict=True)
    ]
