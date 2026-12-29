"""One small interface over TransformerLens and NNsight.

Experiments only need "run these tokens, read these activations, apply these edits". Both backends
implement exactly that, and the test suite checks that they agree numerically. TransformerLens gives
component- and head-level hooks. NNsight runs the unmodified Hugging Face module, which is what we
want for LoRA-tuned checkpoints and as an independent check on hook conventions.

Batches are right-padded and no attention mask is passed: with causal attention, tokens after the
position being read cannot affect it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import torch
from torch import Tensor

COMPONENTS = ("resid_post", "attn_out", "mlp_out", "z")
SITES = ("world_value", "claim_value", "last")


@dataclass(frozen=True)
class Read:
    layer: int
    positions: Tensor  # [batch]
    component: str = "resid_post"


@dataclass(frozen=True)
class Edit:
    """`fn` maps activations at `positions`, shape `[batch, ...]`, to their replacement."""

    layer: int
    positions: Tensor
    fn: Callable[[Tensor], Tensor]
    component: str = "resid_post"


@dataclass(frozen=True)
class Batch:
    ids: Tensor  # [batch, seq], right-padded
    positions: dict[str, Tensor]  # site -> [batch]

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class Run:
    logits: Tensor  # [batch, vocab] at the last real token
    reads: list[Tensor]


class Backend(Protocol):
    tokenizer: Any
    n_layers: int
    d_model: int
    device: torch.device

    def run(self, batch: Batch, reads: Sequence[Read] = (), edits: Sequence[Edit] = ()) -> Run: ...


class PromptEncoder:
    """Chat formatting, tokenisation, and the character-span to token-position map."""

    def __init__(self, tokenizer: Any, chat: bool, prefill: str = "Answer:"):
        if not tokenizer.is_fast:
            raise ValueError("a fast tokenizer is required for offset mappings")
        self.tokenizer, self.chat, self.prefill = tokenizer, chat, prefill

    def format(self, prompt: str) -> str:
        if not self.chat:
            return f"{prompt}\n{self.prefill}"
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        return text + self.prefill

    def _tokenize(self, text: str) -> Any:
        # Chat templates already contain BOS.
        return self.tokenizer(text, return_offsets_mapping=True, add_special_tokens=not self.chat)

    def encode(
        self, prompts: Sequence[str], spans: Sequence[dict[str, tuple[int, int]]], device: Any = "cpu"
    ) -> Batch:
        rows: list[list[int]] = []
        positions: dict[str, list[int]] = {site: [] for site in SITES}
        for prompt, span in zip(prompts, spans, strict=True):
            text = self.format(prompt)
            start = text.index(prompt)
            enc = self._tokenize(text)
            offsets = enc["offset_mapping"]
            rows.append(enc["input_ids"])
            for site in SITES[:-1]:
                # Unsupported claims have no decisive fact; -1 marks the site as absent.
                pos = -1
                if site in span:
                    final_char = start + span[site][1] - 1
                    pos = next(i for i, (s, e) in enumerate(offsets) if s <= final_char < e)
                positions[site].append(pos)
            positions["last"].append(len(rows[-1]) - 1)
        pad = self.tokenizer.pad_token_id
        pad = self.tokenizer.eos_token_id if pad is None else pad
        width = max(map(len, rows))
        ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
        return Batch(ids, {k: torch.tensor(v, device=device) for k, v in positions.items()})

    def answer_ids(self, words: Sequence[str] = ("True", "False", "Unknown")) -> list[int]:
        """First token of each answer, *in context*, so spacing conventions cannot be wrong."""
        text = self.format("x")
        prefix = self._tokenize(text)["input_ids"]
        out = []
        for word in words:
            full = self._tokenize(f"{text} {word}")["input_ids"]
            if full[: len(prefix)] != prefix:
                raise ValueError(f"appending {word!r} re-tokenises the prompt")
            out.append(full[len(prefix)])
        if len(set(out)) != len(out):
            raise ValueError(f"answers {words} share a first token")
        return out


def _gather(x: Tensor, positions: Tensor) -> Tensor:
    return x[torch.arange(len(x), device=x.device), positions.to(x.device)]


def _scatter(x: Tensor, positions: Tensor, fn: Callable[[Tensor], Tensor]) -> Tensor:
    out = x.clone()
    rows = torch.arange(len(x), device=x.device)
    pos = positions.to(x.device)
    out[rows, pos] = fn(out[rows, pos]).to(x.dtype)
    return out


def _last_logits(logits: Tensor, kept: Tensor, last: Tensor) -> Tensor:
    return _gather(logits, torch.searchsorted(kept, last.to(kept.device)))


class TransformerLensBackend:
    _HOOKS: ClassVar[dict[str, str]] = {
        "resid_post": "blocks.{}.hook_resid_post",
        "attn_out": "blocks.{}.hook_attn_out",
        "mlp_out": "blocks.{}.hook_mlp_out",
        "z": "blocks.{}.attn.hook_z",
    }

    def __init__(self, model: Any):
        self.model = model
        self.tokenizer = model.tokenizer
        self.n_layers, self.d_model = model.cfg.n_layers, model.cfg.d_model
        self.n_heads = model.cfg.n_heads
        self.device = next(model.parameters()).device

    @classmethod
    def load(
        cls, name: str, device: str = "cpu", dtype: str = "float32", **kw: Any
    ) -> TransformerLensBackend:
        from transformer_lens import TransformerBridge

        model = TransformerBridge.boot_transformers(name, device=device, dtype=getattr(torch, dtype), **kw)
        return cls(model.eval())

    @torch.no_grad()
    def run(self, batch: Batch, reads: Sequence[Read] = (), edits: Sequence[Edit] = ()) -> Run:
        captured: list[Any] = [None] * len(reads)

        def editor(edit: Edit) -> Callable:
            return lambda x, hook: _scatter(x, edit.positions, edit.fn)

        def reader(i: int, read: Read) -> Callable:
            def hook_fn(x: Tensor, hook: Any) -> None:
                captured[i] = _gather(x, read.positions).detach().clone()

            return hook_fn

        # Edits first, so a read at the same hook sees the edited value.
        hooks = [(self._HOOKS[e.component].format(e.layer), editor(e)) for e in edits]
        hooks += [(self._HOOKS[r.component].format(r.layer), reader(i, r)) for i, r in enumerate(reads)]
        kept = torch.unique(batch.positions["last"])
        logits = self.model.run_with_hooks(batch.ids, fwd_hooks=hooks, logits_to_keep=kept)
        return Run(_last_logits(logits, kept, batch.positions["last"]), captured)


class NNsightBackend:
    def __init__(self, model: Any, device: str | torch.device = "cpu"):
        self.model = model
        self.tokenizer = model.tokenizer
        self.device = torch.device(device)
        model._module.to(self.device)  # NNsight otherwise moves the module to any accelerator
        self.path, layers = _find_layers(model._module)
        self.n_layers = len(layers)
        self.d_model = model._module.get_input_embeddings().weight.shape[1]

    @classmethod
    def load(cls, name: str, device: str = "cpu", dtype: str = "float32", **kw: Any) -> NNsightBackend:
        from nnsight.modeling.transformers import TransformersModel

        model = TransformersModel(
            name,
            task="text-generation",
            device_map=device,
            dtype=getattr(torch, dtype),
            dispatch=True,
            **kw,
        )
        return cls(model, device)

    @classmethod
    def wrap(cls, hf_model: Any, tokenizer: Any) -> NNsightBackend:
        """Wrap an in-memory model, e.g. a merged LoRA checkpoint."""
        from nnsight.modeling.transformers import TransformersModel

        device = next(hf_model.parameters()).device
        return cls(TransformersModel(hf_model, tokenizer=tokenizer, task="text-generation"), device)

    def _layer(self, i: int) -> Any:
        node = self.model
        for name in self.path.split("."):
            node = getattr(node, name)
        return node[i]

    @torch.no_grad()
    def run(self, batch: Batch, reads: Sequence[Read] = (), edits: Sequence[Edit] = ()) -> Run:
        operations: list[Read | Edit] = [*reads, *edits]
        unsupported = {x.component for x in operations} - {"resid_post"}
        if unsupported:
            raise NotImplementedError(f"NNsightBackend exposes resid_post only, not {unsupported}")
        kept = torch.unique(batch.positions["last"])
        captured: list[Any] = [None] * len(reads)
        # NNsight executes interventions in module order, so walk the layers once.
        touched = sorted({x.layer for x in operations})
        store: dict[str, Any] = {}
        with self.model.trace(batch.ids, logits_to_keep=kept):
            for i in touched:
                layer = self._layer(i)
                raw = layer.output
                hidden = raw[0] if isinstance(raw, tuple) else raw
                here = [e for e in edits if e.layer == i]
                for e in here:
                    hidden = _scatter(hidden, e.positions, e.fn)
                if here:
                    layer.output = (hidden, *raw[1:]) if isinstance(raw, tuple) else hidden
                for n, r in enumerate(reads):
                    if r.layer == i:
                        captured[n] = _gather(hidden, r.positions).clone()
            store["logits"] = self.model.output.logits
        return Run(_last_logits(store["logits"], kept, batch.positions["last"]), captured)


def _find_layers(module: torch.nn.Module) -> tuple[str, torch.nn.ModuleList]:
    """The decoder stack is the longest ModuleList outside any vision or audio tower."""
    found = [
        (name, m)
        for name, m in module.named_modules()
        if isinstance(m, torch.nn.ModuleList) and "vision" not in name and "audio" not in name
    ]
    if not found:
        raise ValueError("no decoder layers found")
    return max(found, key=lambda x: len(x[1]))


BACKENDS: dict[str, Any] = {"transformer_lens": TransformerLensBackend, "nnsight": NNsightBackend}


def load_backend(kind: str, name: str, device: str = "cpu", dtype: str = "float32") -> Backend:
    return BACKENDS[kind].load(name, device=device, dtype=dtype)


def logit_difference(logits: Tensor, answer_ids: Sequence[int]) -> Tensor:
    """logit(True) - logit(False)."""
    return (logits[:, answer_ids[0]] - logits[:, answer_ids[1]]).float()
