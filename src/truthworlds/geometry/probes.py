"""Probes that embody the competing hypotheses.

* `truth_direction` / `transfer_matrix`: one linear direction, tested on contexts it never saw.
* `AdditiveProbe`: any linear readout of [world state; claim state]. In the balanced factorial it is
  at chance *by construction*, because truth is an interaction.
* `BilinearProbe`: a low-rank compatibility score u(world)^T v(claim). Success on held-out *values*
  means compatibility is computable by a general comparison of the two representations.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from truthworlds.geometry.decompose import trivial_direction


def truth_direction(blocks: list[np.ndarray]) -> np.ndarray:
    return np.mean([trivial_direction(b.mean(0), "odd") for b in blocks], axis=0)


def truth_labels(k: int, r: int) -> np.ndarray:
    match = np.eye(k, dtype=bool)
    return np.broadcast_to(np.stack([match, ~match], axis=-1), (r, k, k, 2))


def direction_auroc(blocks: list[np.ndarray], direction: np.ndarray) -> float:
    """AUROC of projection onto `direction`, scored within block x polarity, then averaged.

    Pooling polarities would reward detecting "not": the factorial has 1:K-1 match:mismatch, so
    polarity alone predicts truth.
    """
    scores = []
    for b in blocks:
        y = truth_labels(b.shape[1], b.shape[0])
        proj = b @ direction
        for s in range(2):
            scores.append(roc_auc_score(y[..., s].ravel(), proj[..., s].ravel()))
    return float(np.mean(scores))


def transfer_matrix(contexts: dict[str, list[np.ndarray]]) -> tuple[list[str], np.ndarray]:
    """Fit a truth direction in each context, score it in every context.

    The diagonal is leave-one-block-out, so it is comparable with the off-diagonal.
    """
    names = list(contexts)
    out = np.zeros((len(names), len(names)))
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                out[i, j] = direction_auroc(contexts[b], truth_direction(contexts[a]))
                continue
            blocks = contexts[a]
            if len(blocks) < 2:
                out[i, j] = np.nan
                continue
            out[i, j] = np.mean(
                [
                    direction_auroc([held], truth_direction(blocks[:n] + blocks[n + 1 :]))
                    for n, held in enumerate(blocks)
                ]
            )
    return names, out


class AdditiveProbe:
    def __init__(self, dim: int = 64):
        self.dim = dim

    def fit(self, world: np.ndarray, claim: np.ndarray, y: np.ndarray) -> AdditiveProbe:
        x = np.concatenate([world, claim], axis=1)
        self.model = make_pipeline(
            StandardScaler(),
            PCA(min(self.dim, *x.shape), random_state=0),
            LogisticRegression(max_iter=2000),
        ).fit(x, y)
        return self

    def score(self, world: np.ndarray, claim: np.ndarray) -> np.ndarray:
        return self.model.decision_function(np.concatenate([world, claim], axis=1))


class BilinearProbe:
    """score = (U z_world) . (V z_claim) + b on PCA-reduced, standardised states."""

    def __init__(
        self,
        rank: int = 8,
        dim: int = 64,
        weight_decay: float = 1e-2,
        steps: int = 400,
        lr: float = 1e-2,
        seed: int = 0,
    ):
        self.rank, self.dim, self.weight_decay = rank, dim, weight_decay
        self.steps, self.lr, self.seed = steps, lr, seed

    def _reduce(self, x: np.ndarray) -> PCA:
        return PCA(min(self.dim, *x.shape), whiten=True, random_state=0).fit(x)

    def fit(self, world: np.ndarray, claim: np.ndarray, y: np.ndarray) -> BilinearProbe:
        self.world_pca, self.claim_pca = self._reduce(world), self._reduce(claim)
        a, b = self._inputs(world, claim)
        t = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        gen = torch.Generator().manual_seed(self.seed)
        self.u = (torch.randn(a.shape[1], self.rank, generator=gen) * 0.1).requires_grad_()
        self.v = (torch.randn(b.shape[1], self.rank, generator=gen) * 0.1).requires_grad_()
        self.bias = torch.zeros((), requires_grad=True)
        opt = torch.optim.AdamW([self.u, self.v, self.bias], lr=self.lr, weight_decay=self.weight_decay)
        # Match is the minority class; weight it so the bias does not dominate early training.
        pos_weight = (1 - t).sum() / t.sum().clamp(min=1)
        for _ in range(self.steps):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                self._forward(a, b), t, pos_weight=pos_weight
            )
            loss.backward()
            opt.step()
        return self

    def _inputs(self, world: np.ndarray, claim: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(self.world_pca.transform(world), dtype=torch.float32),
            torch.as_tensor(self.claim_pca.transform(claim), dtype=torch.float32),
        )

    def _forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return ((a @ self.u) * (b @ self.v)).sum(-1) + self.bias

    @torch.no_grad()
    def score(self, world: np.ndarray, claim: np.ndarray) -> np.ndarray:
        return self._forward(*self._inputs(world, claim)).numpy()
