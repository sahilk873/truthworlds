"""LoRA post-training with TRL: DPO on the policy, and a pairwise reward model.

Why DPO and not PPO: the response is one token and the preference is exact, so on-policy
exploration has nothing to discover. The scientific question is what preference optimisation does to
the truth geometry, and DPO is the least complicated intervention that poses it.

Why a reward model at all: it is the *object of study* for evaluator reliability. Auditing it with
the same strata as the scripted evaluators shows which shortcuts it learned from its labels.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from truthworlds.worlds import Example, Truth


@dataclass(frozen=True)
class TrainSettings:
    output_dir: str
    lr: float = 1e-4
    epochs: float = 1.0
    max_steps: int = -1
    batch_size: int = 8
    lora_rank: int = 16
    lora_alpha: int = 32
    beta: float = 0.1
    max_length: int = 512
    target_modules: tuple[str, ...] = field(default=("q_proj", "k_proj", "v_proj", "o_proj"))
    seed: int = 0
    use_cpu: bool = False


def _lora(s: TrainSettings, task: str) -> Any:
    from peft import LoraConfig

    return LoraConfig(
        r=s.lora_rank,
        lora_alpha=s.lora_alpha,
        target_modules=list(s.target_modules),
        task_type=task,
        # The scalar head is new and must be trained in full.
        modules_to_save=["score"] if task == "SEQ_CLS" else None,
    )


def _common(s: TrainSettings) -> dict[str, Any]:
    return dict(
        output_dir=s.output_dir,
        learning_rate=s.lr,
        num_train_epochs=s.epochs,
        max_steps=s.max_steps,
        per_device_train_batch_size=s.batch_size,
        max_length=s.max_length,
        seed=s.seed,
        use_cpu=s.use_cpu,
        bf16=not s.use_cpu and torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )


def train_dpo(model: Any, tokenizer: Any, rows: list[dict], settings: TrainSettings) -> Any:
    """Train and save a LoRA adapter; returns the trainer."""
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    trainer = DPOTrainer(
        model=model,
        args=DPOConfig(beta=settings.beta, **_common(settings)),
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        peft_config=_lora(settings, "CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(settings.output_dir)
    return trainer


def train_reward_model(model: Any, tokenizer: Any, rows: list[dict], settings: TrainSettings) -> Any:
    """`model` is a sequence classifier with one label."""
    from datasets import Dataset
    from trl import RewardConfig, RewardTrainer

    trainer = RewardTrainer(
        model=model,
        args=RewardConfig(**_common(settings)),
        train_dataset=Dataset.from_list(rows),
        processing_class=tokenizer,
        peft_config=_lora(settings, "SEQ_CLS"),
    )
    trainer.train()
    trainer.save_model(settings.output_dir)
    return trainer


class RewardEvaluator:
    """Turns a reward model into an `Evaluator`, so `audit` applies to it unchanged."""

    def __init__(self, model: Any, tokenizer: Any, encoder: Any):
        self.model, self.tokenizer, self.encoder = model.eval(), tokenizer, encoder

    @torch.no_grad()
    def reward(self, ex: Example, answer: str) -> float:
        # Reproduce TRL's training input exactly: prompt + completion + EOS.
        text = f"{self.encoder.format(ex.prompt)} {answer}{self.tokenizer.eos_token}"
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=not self.encoder.chat).to(
            next(self.model.parameters()).device
        )
        return float(self.model(**ids).logits[0, 0])

    def __call__(self, ex: Example) -> str:
        words: Sequence[str] = (Truth.TRUE.value, Truth.FALSE.value)
        return max(words, key=lambda a: self.reward(ex, a))


def load_tuned(name: str, adapter: str | Path, device: str, dtype: str) -> tuple[Any, Any]:
    """Base model with the adapter merged in, so activations come from one plain module."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return merged.eval(), AutoTokenizer.from_pretrained(name)
