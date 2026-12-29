"""Sparse-autoencoder features, analysed with the same factorial decomposition as raw activations.

Each feature gets an energy profile over the design's components, so "world feature", "claim
feature", "truth feature" and "conjunction feature" are read off the design. No feature is named by
looking at its top-activating text. Ablations subtract the chosen features' decoder contributions
from the original activation, which keeps the SAE's reconstruction error in place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from truthworlds.causal.interventions import Intervener
from truthworlds.geometry.decompose import (
    CONTENT,
    PARITIES,
    project_cells,
    split_parity,
)
from truthworlds.models.backend import Edit, logit_difference
from truthworlds.worlds import Example

ROLES = ("world", "claim", "truth", "match", "conjunction")


def load_sae(release: str, sae_id: str, device: str = "cpu") -> Any:
    from sae_lens import SAE

    return SAE.from_pretrained(release, sae_id, device=device)


@torch.no_grad()
def encode(sae: Any, states: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Feature activations for states of any leading shape."""
    flat = torch.as_tensor(states.reshape(-1, states.shape[-1]), dtype=sae.W_dec.dtype)
    out = [sae.encode(x.to(sae.W_dec.device)).float().cpu().numpy() for x in flat.split(batch_size)]
    return np.concatenate(out).reshape(*states.shape[:-1], -1)


@dataclass(frozen=True)
class FeatureProfiles:
    """`energy[role][feature]`, cross-validated over replicates and averaged over blocks."""

    energy: dict[str, np.ndarray]
    mean_activation: np.ndarray

    def top(self, role: str, n: int) -> np.ndarray:
        order = np.argsort(-self.energy[role], kind="stable")[:n]
        return order[self.energy[role][order] > 0]

    def matched_controls(self, chosen: np.ndarray, seed: int = 0) -> np.ndarray:
        """Features with similar mean activation that carry no positive truth or match energy."""
        rng = np.random.default_rng(seed)
        relevant = (self.energy["truth"] > 0) | (self.energy["match"] > 0)
        pool = np.flatnonzero(~relevant & (self.mean_activation > 0))
        pool = np.setdiff1d(pool, chosen)
        out: list[int] = []
        for f in chosen:
            free = np.setdiff1d(pool, out)
            if len(free) == 0:
                break
            gap = np.abs(self.mean_activation[free] - self.mean_activation[f])
            out.append(int(rng.choice(free[np.argsort(gap)[:5]])))
        return np.array(out, dtype=int)


def _feature_energy(x: np.ndarray) -> np.ndarray:
    """Per-feature version of `cross_validated_energy`; `x` is `[r, K, K, f]`."""
    r, k = x.shape[0], x.shape[1]
    total = x.sum(0)
    return ((total**2).sum((0, 1)) - (x**2).sum((0, 1, 2))) / (r * (r - 1) * k**2)


def profile_features(blocks: Sequence[np.ndarray]) -> FeatureProfiles:
    """`blocks` are feature activations shaped `[r, K, K, 2, f]`."""
    energy = {role: np.zeros(blocks[0].shape[-1]) for role in ROLES}
    for b in blocks:
        halves = split_parity(b.astype(np.float64))
        parts = {
            "world": [project_cells(halves["even"], "world")],
            "claim": [project_cells(halves["even"], "claim")],
            "truth": [project_cells(halves["odd"], "trivial")],
            "match": [project_cells(halves["even"], "trivial")],
            "conjunction": [project_cells(halves[q], c) for q in PARITIES for c in CONTENT],
        }
        for role, items in parts.items():
            energy[role] += sum(_feature_energy(x) for x in items) / len(blocks)
    mean = np.mean([b.mean((0, 1, 2, 3)) for b in blocks], axis=0)
    return FeatureProfiles(energy, mean)


def ablate_features(
    intervener: Intervener,
    sae: Any,
    examples: Sequence[Example],
    layer: int,
    site: str,
    features: np.ndarray,
) -> np.ndarray:
    """Logit differences with `features` switched off at one site."""
    idx = torch.as_tensor(features, device=sae.W_dec.device)

    def fn(h: torch.Tensor) -> torch.Tensor:
        acts = sae.encode(h.to(sae.W_dec.dtype))[:, idx]
        return h - (acts @ sae.W_dec[idx]).to(h.dtype)

    out = []
    for i in range(0, len(examples), intervener.batch_size):
        batch = intervener._encode(examples[i : i + intervener.batch_size])
        run = intervener.backend.run(batch, edits=[Edit(layer, batch.positions[site], fn)])
        out.append(logit_difference(run.logits, intervener.answers).cpu().numpy())
    return np.concatenate(out)
