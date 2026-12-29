"""Symmetry-resolved factorial decomposition of hidden states.

For one block, activations form a tensor `X[r, w, p, s, d]` (replicate, world value, claimed value,
polarity, hidden dimension). Relabelling the K values applies the same permutation to w and p and
leaves truth unchanged, so S_K acts on the K x K cell space. That space splits into orthogonal,
S_K-invariant pieces:

    mean        1                       overall level
    world       K-1                     what the world says
    claim       K-1                     what the claim says
    trivial     1                       match vs mismatch, *identical for every value*
    standard    K-1                     match signal that depends on which value matched
    sym_rest    K(K-3)/2                symmetric value-pair structure
    alt         (K-1)(K-2)/2            antisymmetric value-pair structure

The last four make up the world x claim interaction, the only place truth can live in this design.
A universal truth direction puts all interaction energy in `trivial`. A content-specific relational
code (e.g. a bilinear form of world and claim features) spreads it over the others.

Crossing with polarity separates *match* (even: same sign for "is" and "is not") from *truth*
(odd: flips under negation), which affirmative-only datasets confound.

Energies are unbiased: squared norms are replaced by inner products between independent replicates,
so pure noise has expected energy zero in every component, whatever its dimension.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

COMPONENTS = ("mean", "world", "claim", "trivial", "standard", "sym_rest", "alt")
INTERACTION = ("trivial", "standard", "sym_rest", "alt")
CONTENT = ("standard", "sym_rest", "alt")
PARITIES = ("even", "odd")


@cache
def projectors(k: int) -> dict[str, np.ndarray]:
    """Orthogonal projectors on the flattened (w, p) cell space, one per isotypic piece."""
    if k < 3:
        raise ValueError("need K >= 3: with two values, match and content are not separable")
    eye, j = np.eye(k), np.full((k, k), 1 / k)
    c = eye - j
    interaction = np.kron(c, c)
    swap = np.eye(k * k).reshape(k, k, k, k).transpose(0, 1, 3, 2).reshape(k * k, k * k)

    trivial_axis = (interaction @ eye.reshape(-1))[:, None]
    trivial_axis /= np.linalg.norm(trivial_axis)
    trivial = trivial_axis @ trivial_axis.T

    diagonal = interaction @ np.stack([np.outer(e, e).reshape(-1) for e in eye], axis=1)
    u, sv, _ = np.linalg.svd(diagonal, full_matrices=False)
    u = u[:, sv > 1e-9]
    diagonal = u @ u.T

    out = {
        "mean": np.kron(j, j),
        "world": np.kron(c, j),
        "claim": np.kron(j, c),
        "trivial": trivial,
        "standard": diagonal - trivial,
        "sym_rest": interaction @ (np.eye(k * k) + swap) / 2 - diagonal,
        "alt": interaction @ (np.eye(k * k) - swap) / 2,
    }
    for p in out.values():
        p.setflags(write=False)
    return out


def dimensions(k: int) -> dict[str, int]:
    return {name: round(float(np.trace(p))) for name, p in projectors(k).items()}


def split_parity(x: np.ndarray) -> dict[str, np.ndarray]:
    """`[..., K, K, 2, d]` -> even/odd parts under negation, each `[..., K, K, d]`."""
    affirm, negate = x[..., 0, :], x[..., 1, :]
    return {"even": (affirm + negate) / 2, "odd": (affirm - negate) / 2}


def project_cells(x: np.ndarray, component: str) -> np.ndarray:
    """Apply a projector to the cell axes of `[..., K, K, d]`."""
    k = x.shape[-2]
    flat = x.reshape(*x.shape[:-3], k * k, x.shape[-1])
    return (projectors(k)[component] @ flat).reshape(x.shape)


def cross_validated_energy(x: np.ndarray) -> float:
    """Mean over replicate pairs i != j of <x_i, x_j>; unbiased for ||E x||^2. `x` is [r, ...]."""
    r = len(x)
    if r < 2:
        raise ValueError("cross-validated energy needs at least two replicates")
    flat = x.reshape(r, -1).astype(np.float64)
    total = flat.sum(0)
    return float((total @ total - np.einsum("ij,ij->", flat, flat)) / (r * (r - 1)))


def block_energies(x: np.ndarray, cross_validate: bool = True) -> dict[tuple[str, str], float]:
    """Energy per cell in every (parity, component) piece of one block `[r, K, K, 2, d]`."""
    k = x.shape[1]
    out = {}
    for parity, half in split_parity(x).items():
        for name in COMPONENTS:
            part = project_cells(half, name)
            if cross_validate:
                energy = cross_validated_energy(part)
            else:
                energy = float((part.astype(np.float64) ** 2).sum() / len(part))
            out[parity, name] = energy / k**2
    return out


def trivial_direction(x: np.ndarray, parity: str) -> np.ndarray:
    """Match-minus-mismatch vector, free of world, claim and polarity main effects.

    `parity="odd"` gives the truth direction; `parity="even"` the polarity-blind match direction.
    Input `[..., K, K, 2, d]`, output `[..., d]`.
    """
    half = split_parity(x)[parity]
    k = half.shape[-2]
    c = np.eye(k) - 1 / k
    return np.einsum("wp,...wpd->...d", c / (c**2).sum(), half)


def trivial_energy_scale(k: int) -> float:
    """||t||^2 * scale = energy per cell of the trivial component with contrast vector t."""
    return (k - 1) / k**2


@dataclass(frozen=True)
class Profile:
    """Where the world x claim interaction energy lives, at one layer and token site.

    `universal_truth` / `universal_match`: trivial energy whose direction is shared across domains.
    `local`: trivial within a block, but along a direction that does not transfer.
    `content`: depends on which values are being compared.
    """

    universal_truth: float
    universal_match: float
    local: float
    content: float

    @property
    def total(self) -> float:
        return self.universal_truth + self.universal_match + self.local + self.content

    def shares(self) -> dict[str, float]:
        parts = {k: max(v, 0.0) for k, v in self.__dict__.items()}
        total = sum(parts.values())
        return {k: v / total if total > 0 else 0.0 for k, v in parts.items()}


@dataclass
class ProfileEstimator:
    """Sufficient statistics for `Profile`, so bootstrapping blocks costs no further projections."""

    groups: np.ndarray  # [B] block -> context (domain); sharing is only counted across contexts
    trivial: dict[str, np.ndarray]  # parity -> [B] within-block energy
    content: np.ndarray  # [B]
    gram: dict[str, np.ndarray]  # parity -> [B, B] inner products of block directions, energy units

    @classmethod
    def fit(cls, blocks: list[np.ndarray], groups: list[str]) -> ProfileEstimator:
        if len(blocks) != len(groups):
            raise ValueError("one group label per block")
        scale = trivial_energy_scale(blocks[0].shape[1])
        energies = [block_energies(b) for b in blocks]
        gram = {}
        for parity in PARITIES:
            t = np.stack([trivial_direction(b.mean(0), parity) for b in blocks]).astype(np.float64)
            gram[parity] = scale * t @ t.T
        return cls(
            groups=np.asarray(groups),
            trivial={q: np.array([e[q, "trivial"] for e in energies]) for q in PARITIES},
            content=np.array([sum(e[q, c] for q in PARITIES for c in CONTENT) for e in energies]),
            gram=gram,
        )

    def profile(self, weights: np.ndarray | None = None) -> Profile:
        w = np.ones(len(self.groups)) if weights is None else np.asarray(weights, float)
        pair = np.outer(w, w) * (self.groups[:, None] != self.groups[None, :])
        n = w.sum()
        shared = {
            q: float((pair * self.gram[q]).sum() / pair.sum()) if pair.sum() > 0 else 0.0 for q in PARITIES
        }
        within = sum(float(w @ self.trivial[q]) / n for q in PARITIES)
        return Profile(
            universal_truth=shared["odd"],
            universal_match=shared["even"],
            local=within - shared["odd"] - shared["even"],
            content=float(w @ self.content) / n,
        )

    def bootstrap(self, n: int = 1000, seed: int = 0) -> list[Profile]:
        """Resample blocks within domain, so every domain stays represented."""
        rng = np.random.default_rng(seed)
        members = [np.flatnonzero(self.groups == g) for g in np.unique(self.groups)]
        out = []
        for _ in range(n):
            weights = np.zeros(len(self.groups))
            for idx in members:
                np.add.at(weights, rng.choice(idx, len(idx)), 1)
            out.append(self.profile(weights))
        return out
