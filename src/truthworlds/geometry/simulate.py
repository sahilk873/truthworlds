"""Planted geometries: activations with a known answer.

Each generator realises one hypothesis about how truth is encoded. Running the real estimators on
them shows whether the analysis would recognise that hypothesis if it were correct, before any claim
about a language model depends on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HYPOTHESES = ("shortcut", "universal", "match_only", "local", "relational", "two_stage")


@dataclass(frozen=True)
class Planted:
    blocks: list[np.ndarray]
    groups: list[str]


def plant(
    hypothesis: str,
    n_domains: int = 4,
    blocks_per_domain: int = 6,
    k: int = 4,
    replicates: int = 4,
    d: int = 128,
    signal: float = 1.0,
    noise: float = 1.0,
    seed: int = 0,
) -> Planted:
    """`signal` is the per-cell RMS norm of the interaction, `noise` the per-cell noise norm.

    shortcut    world, claim and polarity main effects only: nothing encodes truth
    universal   truth along one direction shared by every context
    match_only  match (not truth) along one shared direction: right for "is", inverted for "is not"
    local       truth along a direction private to each block
    relational  a random bilinear form of world and claim codes, no privileged direction
    two_stage   an equal mix of relational and universal
    """
    if hypothesis not in HYPOTHESES:
        raise ValueError(f"unknown hypothesis {hypothesis!r}; choose from {HYPOTHESES}")
    rng = np.random.default_rng(seed)
    unit = lambda *s: _normalise(rng.standard_normal((*s, d)))  # noqa: E731
    shared = unit()
    polarity = np.array([1.0, -1.0])
    c = np.eye(k) - 1 / k
    c = c / np.sqrt((c**2).mean())

    blocks, groups = [], []
    for g in range(n_domains):
        for _ in range(blocks_per_domain):
            truth = np.einsum("wp,s,d->wpsd", c, polarity, shared)
            if hypothesis == "shortcut":
                inter = 0 * truth
            elif hypothesis == "universal":
                inter = truth
            elif hypothesis == "match_only":
                inter = np.einsum("wp,s,d->wpsd", c, np.ones(2), shared)
            elif hypothesis == "local":
                inter = np.einsum("wp,s,d->wpsd", c, polarity, unit())
            else:
                inter = _bilinear(rng, k, d, polarity)
                if hypothesis == "two_stage":
                    inter = (inter + truth) / np.sqrt(2)
            main = (
                2 * unit(k)[:, None, None]
                + 2 * unit(k)[None, :, None]
                + unit()[None, None, None] * polarity[None, None, :, None]
            )
            eps = rng.standard_normal((replicates, k, k, 2, d)) * noise / np.sqrt(d)
            blocks.append(main + signal * inter + eps)
            groups.append(f"domain{g}")
    return Planted(blocks, groups)


def _bilinear(rng: np.random.Generator, k: int, d: int, polarity: np.ndarray) -> np.ndarray:
    x = rng.standard_normal((k, k, d))
    x = x - x.mean(0, keepdims=True) - x.mean(1, keepdims=True) + x.mean((0, 1), keepdims=True)
    x /= np.sqrt((x**2).sum(-1).mean())
    return np.einsum("wpd,s->wpsd", x, polarity)


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)
