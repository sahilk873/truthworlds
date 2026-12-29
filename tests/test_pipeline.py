import csv
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from truthworlds import plots
from truthworlds.cli import app
from truthworlds.config import Config
from truthworlds.evals.shifts import SHIFTS, build_shift
from truthworlds.pipeline import STAGES, Experiment
from truthworlds.worlds import sample_blocks

CONFIGS = sorted((Path(__file__).parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_are_valid(path):
    config = Config.load(path)
    assert config.name == path.stem
    result = CliRunner().invoke(app, ["plan", str(path)])
    assert result.exit_code == 0 and "forward passes" in result.output


def test_config_rejects_typos_and_unextracted_layers():
    raw = dict(
        name="x", model={"name": "m"}, layers=[0], causal={"layers": [0]}, reliability={"probe_layer": 0}
    )
    Config.model_validate(raw)
    with pytest.raises(ValidationError):
        Config.model_validate(raw | {"batchsize": 3})
    with pytest.raises(ValidationError, match="not extracted"):
        Config.model_validate(raw | {"causal": {"layers": [5]}})


@pytest.fixture(scope="module", params=["tl", "nn"])
def finished(request, tl_backend, nn_backend, tmp_path_factory):
    config = Config.model_validate(
        dict(
            name="tiny",
            model={"name": "tiny", "chat": False},
            design=dict(domains=["color", "job"], forms=["base", "inverse"], blocks_per_condition=1, k=3),
            layers=[0, 1, 2],
            batch_size=16,
            bootstrap=20,
            causal=dict(layers=[0, 2], pairs_per_kind=1, max_blocks=2, mediation_pairs=6, heads=True),
            reliability=dict(blocks=2, replicates=1, probe_layer=1),
        )
    )
    exp = Experiment(config, tmp_path_factory.mktemp(request.param))
    exp.__dict__["backend"] = tl_backend if request.param == "tl" else nn_backend
    for stage in STAGES.values():
        stage(exp)
    return exp


def test_every_stage_runs_end_to_end(finished):
    for name in ("geometry", "causal", "mediation", "reliability"):
        assert json.loads((finished.dir / f"{name}.json").read_text())
    text = (finished.dir / "report.md").read_text()
    for figure in ("geometry", "steering", "shifts", "transfer_domain", "transfer_form"):
        assert (finished.dir / "figures" / f"{figure}.png").exists()
        assert f"figures/{figure}.png" in text


def test_final_layer_full_patch_reproduces_the_counterfactual(finished):
    with (finished.dir / "effects.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (r["operation"], r["site"], r["subspace"], r["layer"]) == ("interchange", "last", "full", "2")
        ]
    assert rows
    for r in rows:
        assert float(r["patched"]) == pytest.approx(float(r["source"]), abs=1e-3)


def test_share_of_a_null_effect_is_not_reported(finished):
    """A random network has no reliable total effect, so "recovered" must be withheld somewhere."""
    rows = [e for e in finished.read("causal.json")["effects"] if e["operation"] == "interchange"]
    for r in rows:
        assert (r["recovered"] is None) == (r["total"]["low"] <= 0)


def test_compare_and_simulate_commands(finished, tmp_path):
    runner = CliRunner()
    out = runner.invoke(app, ["compare", str(finished.dir), str(finished.dir)])
    assert out.exit_code == 0 and "Reliability" in out.output
    out = runner.invoke(app, ["simulate", "--out", str(tmp_path)])
    assert out.exit_code == 0 and (tmp_path / "planted.png").exists()
    assert runner.invoke(app, ["audit-evaluators"]).exit_code == 0


def test_sae_stage_runs_when_configured(finished, monkeypatch):
    import torch
    from sae_lens import StandardSAE, StandardSAEConfig

    from truthworlds.causal import sae as sae_lib

    torch.manual_seed(0)
    sae = StandardSAE(StandardSAEConfig(d_in=32, d_sae=64))
    with torch.no_grad():
        sae.W_enc.normal_()
        sae.W_dec.normal_()
    monkeypatch.setattr(sae_lib, "load_sae", lambda release, sae_id, device: sae)
    raw = finished.config.model_dump(mode="json")
    raw["sae"] = {"release": "fake", "ids": {1: "layer_1"}, "n_features": 4}
    exp = Experiment(Config.model_validate(raw), finished.dir.parent)
    exp.__dict__["backend"] = finished.backend
    STAGES["sae"](exp)
    (row,) = exp.read("sae.json")
    assert set(sae_lib.ROLES) < set(row)
    STAGES["report"](exp)
    assert "SAE features" in (exp.dir / "report.md").read_text()


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shipped_configs_can_build_their_data(path):
    c = Config.load(path)
    d = c.design
    for split in d.splits:
        assert sample_blocks(d.blocks_per_condition, d.domains, d.scenarios, d.forms, d.k, split, d.seed)
    for shift in SHIFTS:
        assert build_shift(shift, c.reliability.blocks, c.reliability.replicates)


def test_interchange_figure_renders_measurable_effects(tmp_path):
    ci = {"value": 0.5, "low": 0.4, "high": 0.6}
    rows = [
        {"operation": "interchange", "site": s, "subspace": v, "layer": m, "recovered": ci}
        for s in ("world_value", "last")
        for v in ("world", "random", "full")
        for m in (0, 1)
    ]
    plots.interchange(rows, tmp_path / "x.png")
    assert (tmp_path / "x.png").stat().st_size > 0
