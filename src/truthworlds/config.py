"""Typed experiment configuration. Unknown keys are errors, so typos cannot silently do nothing."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelConfig(_Strict):
    name: str
    backend: Literal["transformer_lens", "nnsight"] = "transformer_lens"
    device: str = "auto"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    chat: bool = True
    adapter: Path | None = None

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if torch.backends.mps.is_available() else "cpu"


class DesignConfig(_Strict):
    domains: tuple[str, ...] = ("color", "location", "job", "pet")
    scenarios: tuple[str, ...] = ("static",)
    forms: tuple[str, ...] = ("base",)
    splits: tuple[str, ...] = ("train", "heldout")
    k: int = Field(default=4, ge=3, le=4)
    blocks_per_condition: int = 4
    replicates: int = Field(default=4, ge=4)  # two halves of two: estimation and test
    seed: int = 0


class CausalConfig(_Strict):
    layers: tuple[int, ...]
    pairs_per_kind: int = 4
    rank: int = 6
    max_blocks: int | None = None
    mediation_pairs: int = 64
    heads: bool = False


class SAEConfig(_Strict):
    release: str
    ids: dict[int, str]
    site: Literal["world_value", "claim_value", "last"] = "last"
    n_features: int = 20


class ReliabilityConfig(_Strict):
    blocks: int = 4
    replicates: int = 2
    probe_layer: int
    target_risk: float = 0.1


class Config(_Strict):
    name: str
    model: ModelConfig
    design: DesignConfig = DesignConfig()
    layers: tuple[int, ...]
    batch_size: int = 32
    bootstrap: int = 1000
    causal: CausalConfig
    reliability: ReliabilityConfig
    sae: SAEConfig | None = None

    @model_validator(mode="after")
    def _layers_available(self) -> Config:
        needed = {*self.causal.layers, self.reliability.probe_layer}
        needed |= set(self.sae.ids) if self.sae else set()
        if missing := needed - set(self.layers):
            raise ValueError(f"layers {sorted(missing)} are analysed but not extracted")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Config:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
