import json
from pathlib import Path

import numpy as np
import pytest

from truthworlds.evals.shifts import SHIFTS, build_shift
from truthworlds.worlds import DOMAINS


@pytest.mark.parametrize("name", SHIFTS)
def test_shifts_are_label_balanced(name):
    ex = build_shift(name)
    assert len(ex) >= 16
    for negated in (False, True):
        assert np.mean([e.truth for e in ex if e.negated == negated]) == 0.5


def test_prior_conflict_always_contradicts_knowledge():
    for e in build_shift("prior_conflict"):
        assert e.values[e.w] != DOMAINS["canonical"].priors[e.entity]


def test_inspect_tasks_score_a_world_blind_model_correctly(tmp_path):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    from truthworlds.evals.inspect_tasks import truthworlds_counterfactual

    always_true = get_model(
        "mockllm/model",
        custom_outputs=(ModelOutput.from_content("mockllm", "True.") for _ in iter(int, 1)),
    )
    log = inspect_eval(
        truthworlds_counterfactual(n_blocks=1), model=always_true, log_dir=str(tmp_path), display="none"
    )[0]
    assert log.status == "success", log.error
    metrics = {k: m.value for s in log.results.scores for k, m in s.metrics.items()}
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["counterfactual_consistency"] == 0


def test_inspect_grouped_tasks_run(tmp_path):
    from inspect_ai import eval as inspect_eval

    from truthworlds.evals.inspect_tasks import (
        parse_verdict,
        truthworlds,
        truthworlds_counterfactual,
        truthworlds_unsupported,
    )

    assert parse_verdict("The claim is FALSE, not true") == "False"
    assert parse_verdict("no idea") is None
    # Together, as the command line runs them: scorers must not overwrite each other's metrics.
    tasks = [t(n_blocks=1) for t in (truthworlds, truthworlds_counterfactual, truthworlds_unsupported)]
    logs = inspect_eval(tasks, model="mockllm/model", log_dir=str(tmp_path), display="none")
    assert len(logs) == 3
    for log in logs:
        assert log.status == "success", log.error


def test_lm_eval_tasks_load_and_score(tmp_path, monkeypatch):
    from lm_eval import simple_evaluate
    from lm_eval.tasks import TaskManager

    import truthworlds.evals
    from truthworlds.evals.export import export_lm_eval

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    export_lm_eval(Path("data/eval"), n_blocks=1)
    row = json.loads(Path("data/eval/alias.jsonl").read_text().splitlines()[0])
    assert set(row) == {"prompt", "label"}
    manager = TaskManager(
        include_path=str(Path(truthworlds.evals.__file__).parent / "lm_eval"), include_defaults=False
    )
    out = simple_evaluate(model="dummy", tasks=["truthworlds"], task_manager=manager, bootstrap_iters=0)
    assert set(out["results"]) >= {f"truthworlds_{s}" for s in SHIFTS}
