"""Subspaces estimated from the factorial design, and the operations interventions need."""

from __future__ import annotations

import numpy as np

from truthworlds.geometry.decompose import (
    CONTENT,
    project_cells,
    split_parity,
    trivial_direction,
)


def orthonormal(rows: np.ndarray, rank: int | None = None, tol: float = 1e-6) -> np.ndarray:
    """Top right-singular vectors of `rows` as `[k, d]`."""
    _, s, vt = np.linalg.svd(np.atleast_2d(rows).astype(np.float64), full_matrices=False)
    keep = int((s > tol * max(s[0], 1e-30)).sum())
    return vt[: keep if rank is None else min(rank, keep)]


def remove(rows: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Component of `rows` orthogonal to an orthonormal `basis`."""
    return rows - (rows @ basis.T) @ basis


def random_subspace(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((d, k)))
    return q.T


def principal_angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angles in radians between two orthonormal bases, smallest first."""
    return np.arccos(np.clip(np.linalg.svd(a @ b.T, compute_uv=False), -1, 1))


def interchange(base, source, basis):
    """Swap the coordinates of `base` inside `basis` for those of `source`. Numpy or torch."""
    return base + ((source - base) @ basis.T) @ basis


def ablate(h, basis, mean):
    """Mean-ablate a subspace: remove its variation while staying near the data manifold."""
    return interchange(h, mean, basis)


def fit_subspaces(
    block: np.ndarray,
    others: list[np.ndarray],
    rank: int,
    seed: int = 0,
    sees_claim: bool = True,
) -> dict[str, np.ndarray]:
    """Named bases for intervening on one block, all shaped `[r, K, K, 2, d]` at one site.

    `truth` and `universal` (truth + match) come only from `others`, which should be blocks from
    other domains: they work here only if the direction really transfers. The rest are fitted on the
    block's own estimation replicates. `content` is orthogonal to both the universal directions and
    the block's local truth direction, so the subspaces make separate causal predictions.
    `random` matches `content` in rank.

    At a token that precedes the claim, causal masking makes every claim-dependent effect exactly
    zero. Pass `sees_claim=False` there: only `world` and a rank-matched `random` exist, and
    fitting the others would turn floating-point noise into directions.
    """
    d = block.shape[-1]
    rng = np.random.default_rng(seed)
    world = orthonormal(project_cells(split_parity(block.mean(0))["even"], "world")[:, 0], rank)
    if not sees_claim:
        return {"world": world, "random": random_subspace(d, len(world), rng)}
    transferred = [
        np.mean([trivial_direction(b.mean(0), parity) for b in others], axis=0) for parity in ("odd", "even")
    ]
    truth = orthonormal(transferred[0])
    universal = orthonormal(np.stack([v / np.linalg.norm(v) for v in transferred]))

    m = block.mean(0)
    halves = split_parity(m)
    own = np.stack([trivial_direction(m, parity) for parity in ("odd", "even")])
    trivial = orthonormal(np.concatenate([universal, own]))
    content = np.concatenate([project_cells(h, c).reshape(-1, d) for h in halves.values() for c in CONTENT])
    content_basis = orthonormal(remove(content, trivial), rank)
    return {
        "truth": truth,
        "universal": universal,
        "local": orthonormal(own),
        "content": content_basis,
        "world": world,
        "claim": orthonormal(project_cells(halves["even"], "claim")[0], rank),
        "random": random_subspace(d, len(content_basis), rng),
    }


def world_shift(block: np.ndarray, w: int, w_new: int) -> np.ndarray:
    """Main-effect vector for changing the world from `w` to `w_new`, averaged over every claim."""
    m = block.mean((0, 2, 3))
    return m[w_new] - m[w]
