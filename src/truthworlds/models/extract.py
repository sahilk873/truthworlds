"""Read activations for whole blocks into factorial tensors."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from truthworlds.models.backend import (
    SITES,
    Backend,
    Batch,
    PromptEncoder,
    Read,
    logit_difference,
)
from truthworlds.worlds import Example


@dataclass(frozen=True)
class Activations:
    """`states[n, layer, site, d]` and `logit_diff[n]`, aligned with `examples`."""

    examples: list[Example]
    layers: tuple[int, ...]
    states: np.ndarray
    logit_diff: np.ndarray
    answer_logits: np.ndarray  # [n, 3]: True, False, Unknown

    def blocks(self, layer: int, site: str) -> dict[str, np.ndarray]:
        """Block id -> `[r, w, p, s, d]`."""
        x = self.states[:, self.layers.index(layer), SITES.index(site)].astype(np.float32)
        return {b: x[i].reshape(*shape, -1) for b, (i, shape) in self._index().items()}

    def block_logits(self) -> dict[str, np.ndarray]:
        return {b: self.logit_diff[i].reshape(shape) for b, (i, shape) in self._index().items()}

    def _index(self) -> dict[str, tuple[np.ndarray, tuple[int, ...]]]:
        members: dict[str, list[int]] = {}
        for i, ex in enumerate(self.examples):
            members.setdefault(ex.block_id, []).append(i)
        out: dict[str, tuple[np.ndarray, tuple[int, ...]]] = {}
        for block, idx in members.items():
            k = len(self.examples[idx[0]].values)
            shape = (len(idx) // (2 * k * k), k, k, 2)
            cells = [(e.r, e.w, e.p, int(e.negated)) for e in (self.examples[i] for i in idx)]
            if cells != list(np.ndindex(shape)):
                raise ValueError(f"block {block} is not a complete factorial in canonical order")
            out[block] = (np.array(idx), shape)
        return out

    def save(self, path: str | Path) -> None:
        # float16 keeps a full sweep in a few GB. Scaling each layer to [-1, 1] first matters: large
        # residual streams would otherwise exceed the float16 maximum of 65504 and become inf.
        scale = np.abs(self.states).max(axis=(0, 2, 3), initial=1e-30).astype(np.float32)
        np.savez(
            path,
            layers=self.layers,
            states=(self.states / scale[None, :, None, None]).astype(np.float16),
            scale=scale,
            logit_diff=self.logit_diff,
            answer_logits=self.answer_logits,
        )

    @classmethod
    def load(cls, path: str | Path, examples: list[Example]) -> Activations:
        z = np.load(path)
        if len(z["logit_diff"]) != len(examples):
            raise ValueError("activations and examples are misaligned")
        states = z["states"].astype(np.float32) * z["scale"][None, :, None, None]
        return cls(examples, tuple(z["layers"].tolist()), states, z["logit_diff"], z["answer_logits"])


def batches(
    encoder: PromptEncoder, examples: Sequence[Example], size: int, device: torch.device
) -> Iterator[tuple[slice, Batch]]:
    for i in range(0, len(examples), size):
        chunk = examples[i : i + size]
        yield (
            slice(i, i + len(chunk)),
            encoder.encode([e.prompt for e in chunk], [e.spans for e in chunk], device),
        )


def extract(
    backend: Backend,
    encoder: PromptEncoder,
    examples: list[Example],
    layers: Sequence[int],
    batch_size: int = 32,
) -> Activations:
    answers = encoder.answer_ids()
    states = np.zeros((len(examples), len(layers), len(SITES), backend.d_model), np.float32)
    logits = np.zeros((len(examples), 3), np.float32)
    diff = np.zeros(len(examples), np.float32)
    for where, batch in batches(encoder, examples, batch_size, backend.device):
        reads = [Read(layer, batch.positions[site]) for layer in layers for site in SITES]
        run = backend.run(batch, reads)
        if reads:
            stacked = torch.stack(run.reads, 1).float().cpu().numpy()
            states[where] = stacked.reshape(len(batch), len(layers), len(SITES), -1)
        logits[where] = run.logits[:, answers].float().cpu().numpy()
        diff[where] = logit_difference(run.logits, answers).cpu().numpy()
    return Activations(examples, tuple(layers), states, diff, logits)
