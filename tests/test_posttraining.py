import copy

import numpy as np
import pytest
import torch

from truthworlds.evals.shifts import build_shift
from truthworlds.posttraining.evaluators import EVALUATORS, audit
from truthworlds.posttraining.preferences import preference_rows
from truthworlds.worlds import unsupported


@pytest.fixture(scope="module")
def mixed():
    return [e for s in ("reference", "updated", "alias", "prior_conflict") for e in build_shift(s)]


def test_each_flawed_evaluator_fails_only_where_expected(mixed):
    a = {name: audit(ev, mixed) for name, ev in EVALUATORS.items()}
    assert set(a["oracle"].values()) == {1.0}
    assert a["lexical"]["scenario:static"] == 1.0
    assert a["lexical"]["stale_lure"] == 0.0
    assert a["lexical"]["scenario:alias"] == 0.5
    assert a["polarity_blind"]["affirmative"] == 1.0
    assert a["polarity_blind"]["negated"] == 0.0
    assert a["commonsense"]["prior_lure"] == 0.0
    assert a["commonsense"]["scenario:alias"] == 1.0
    assert a["noisy"]["overall"] == pytest.approx(0.8, abs=0.08)


def test_preferences_are_minimal_pairs(mixed, encoder):
    rows = preference_rows(mixed, EVALUATORS["oracle"], encoder)
    assert {(r["chosen"], r["rejected"]) for r in rows} == {(" True", " False"), (" False", " True")}
    three_way = unsupported(build_shift("reference"))
    rows = preference_rows(three_way, EVALUATORS["oracle"], encoder)
    assert any(r["chosen"] == " Unknown" for r in rows)


@pytest.fixture
def settings(tmp_path):
    from truthworlds.posttraining.train import TrainSettings

    return TrainSettings(str(tmp_path), max_steps=2, batch_size=4, lora_rank=2, use_cpu=True, lr=0.05)


def test_dpo_updates_only_the_adapter(hf_model, tokenizer, encoder, mixed, settings):
    from peft import PeftModel

    from truthworlds.posttraining.train import train_dpo

    base = copy.deepcopy(hf_model)
    trainer = train_dpo(base, tokenizer, preference_rows(mixed[:16], EVALUATORS["oracle"], encoder), settings)
    assert np.isfinite(trainer.state.log_history[-1]["train_loss"])
    trained = [n for n, p in trainer.model.named_parameters() if p.requires_grad]
    assert trained and all("lora" in n for n in trained)
    # the saved adapter reloads, merges, and changes behaviour
    merged = PeftModel.from_pretrained(copy.deepcopy(hf_model), settings.output_dir).merge_and_unload()
    ids = torch.arange(3, 20)[None]
    assert not torch.allclose(merged(ids).logits, hf_model(ids).logits, atol=1e-4)


def test_reward_model_trains_and_can_be_audited(hf_model, tokenizer, encoder, mixed, settings):
    from transformers import Qwen2ForSequenceClassification

    from truthworlds.posttraining.train import RewardEvaluator, train_reward_model

    config = copy.deepcopy(hf_model.config)
    config.num_labels = 1
    model = Qwen2ForSequenceClassification(config)
    rows = preference_rows(mixed[:16], EVALUATORS["oracle"], encoder)
    trainer = train_reward_model(model, tokenizer, rows, settings)
    result = audit(RewardEvaluator(trainer.model, tokenizer, encoder), mixed[:20])
    assert 0 <= result["overall"] <= 1
