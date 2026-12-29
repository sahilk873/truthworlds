"""Command line. Heavy imports are deferred so `--help` and the simulations stay fast."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
ConfigPath = Annotated[Path, typer.Argument(exists=True, dir_okay=False)]


@app.command()
def simulate(
    out: Annotated[Path, typer.Option(help="Directory for the figure and numbers")] = Path("results/planted"),
    seed: int = 0,
) -> None:
    """Check that the analysis recovers geometries planted in synthetic activations."""
    from truthworlds.plots import planted_validation
    from truthworlds.report import simulate as run

    results = run(seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "planted.json").write_text(json.dumps(results, indent=2) + "\n")
    planted_validation(results, out / "planted.png")
    for name, r in results.items():
        typer.echo(f"{name:12s} -> {r['verdict']}")


@app.command()
def run(
    config: ConfigPath,
    stages: Annotated[str, typer.Option(help="Comma-separated subset, or 'all'")] = "all",
    root: Path = Path("results"),
) -> None:
    """Run experiment stages."""
    from truthworlds.config import Config
    from truthworlds.pipeline import STAGES, Experiment

    names = list(STAGES) if stages == "all" else stages.split(",")
    if unknown := set(names) - set(STAGES):
        raise typer.BadParameter(f"unknown stages {sorted(unknown)}; choose from {list(STAGES)}")
    experiment = Experiment(Config.load(config), root)
    for name in names:
        typer.echo(f"[{experiment.config.name}] {name}")
        STAGES[name](experiment)


@app.command()
def plan(config: ConfigPath) -> None:
    """Estimate a run's size without loading a model."""
    from truthworlds.config import Config

    c = Config.load(config)
    d = c.design
    blocks = len(d.domains) * len(d.scenarios) * len(d.forms) * len(d.splits) * d.blocks_per_condition
    prompts = blocks * d.replicates * d.k**2 * 2
    causal = min(blocks, c.causal.max_blocks or blocks)
    layers = len(c.causal.layers)
    # full + 7 named subspaces, two sites, three kinds, two polarities; plus base and source runs
    interchange = causal * 2 * 6 * c.causal.pairs_per_kind * (2 + 8 * layers)
    test_cells = (d.replicates - d.replicates // 2) * d.k * 2
    steer = causal * 2 * layers * test_cells * 4
    ablate = causal * layers * test_cells * d.k * 8
    typer.echo(f"blocks {blocks}, prompts {prompts}")
    typer.echo(f"forward passes: extract {prompts}, causal ~{interchange + steer + ablate}")
    typer.echo(
        f"activation file: ~{prompts * len(c.layers) * 3 * 2 * 1000 / 1e9:.1f} GB per 1,000 hidden units"
    )


@app.command("audit-evaluators")
def audit_evaluators() -> None:
    """Score each scripted preference evaluator against ground truth, by stratum."""
    from truthworlds.evals.shifts import SHIFTS, build_shift
    from truthworlds.posttraining.evaluators import EVALUATORS, audit
    from truthworlds.report import table

    examples = [e for s in SHIFTS for e in build_shift(s)]
    results = {name: audit(ev, examples) for name, ev in EVALUATORS.items()}
    typer.echo(
        table(["stratum", *results], [[s, *(r[s] for r in results.values())] for s in results["oracle"]])
    )


@app.command()
def train(
    model: str,
    out: Path,
    kind: Annotated[str, typer.Option(help="dpo | reward")] = "dpo",
    evaluator: Annotated[str, typer.Option(help="Who labels the preferences")] = "oracle",
    n_blocks: int = 8,
    replicates: int = 8,
    max_steps: int = -1,
    chat: bool = True,
    seed: int = 0,
) -> None:
    """LoRA post-training on symbolic preferences.

    Trains on the seen domains, static and updated worlds, plus unsupported claims. Every other
    shift stays unseen, so it measures generalisation and not fit.
    """
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    from truthworlds.evals.shifts import build_shift
    from truthworlds.models.backend import PromptEncoder
    from truthworlds.posttraining.evaluators import EVALUATORS, audit
    from truthworlds.posttraining.preferences import preference_rows
    from truthworlds.posttraining.train import (
        RewardEvaluator,
        TrainSettings,
        train_dpo,
        train_reward_model,
    )
    from truthworlds.worlds import unsupported

    if kind not in ("dpo", "reward"):
        raise typer.BadParameter("kind must be 'dpo' or 'reward'")
    tokenizer = AutoTokenizer.from_pretrained(model)
    encoder = PromptEncoder(tokenizer, chat)
    train_seed = seed + 1  # never the evaluation seed
    examples = [e for s in ("reference", "updated") for e in build_shift(s, n_blocks, replicates, train_seed)]
    if evaluator == "oracle":
        examples += [e for e in unsupported(examples, train_seed) if e.tags["support"] != "absent"]
    rows = preference_rows(examples, EVALUATORS[evaluator], encoder)
    settings = TrainSettings(str(out), max_steps=max_steps, seed=seed)
    if kind == "dpo":
        train_dpo(AutoModelForCausalLM.from_pretrained(model), tokenizer, rows, settings)
        return
    classifier = AutoModelForSequenceClassification.from_pretrained(model, num_labels=1)
    classifier.config.pad_token_id = tokenizer.pad_token_id
    trainer = train_reward_model(classifier, tokenizer, rows, settings)
    held_out = [
        e for s in ("reference", "updated", "alias", "prior_conflict") for e in build_shift(s, seed=seed)
    ]
    result = audit(RewardEvaluator(trainer.model, tokenizer, encoder), held_out)
    (out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    typer.echo(json.dumps(result, indent=2))


@app.command("export-eval")
def export_eval(out: Path = Path("data/eval"), n_blocks: int = 8, replicates: int = 2, seed: int = 0) -> None:
    """Write the shift suite for lm-evaluation-harness."""
    from truthworlds.evals.export import export_lm_eval

    export_lm_eval(out, n_blocks, replicates, seed)


@app.command()
def compare(before: Path, after: Path) -> None:
    """Geometry and reliability of two runs side by side, e.g. before and after DPO."""
    from truthworlds.report import table

    def read(run: Path, name: str) -> dict:
        return json.loads((run / name).read_text())

    def share(row: dict, key: str) -> str:
        return "n/a" if row["verdict"] == "not detected" else f"{row['shares'][key]['value']:.2f}"

    a, b = read(before, "geometry.json")["profiles"]["last"], read(after, "geometry.json")["profiles"]["last"]
    keys = list(a[0]["shares"])
    typer.echo("Geometry at the last token (share before -> after)\n")
    typer.echo(
        table(
            ["layer", *keys],
            [
                [x["layer"], *(f"{share(x, k)} -> {share(y, k)}" for k in keys)]
                for x, y in zip(a, b, strict=True)
            ],
        )
    )
    ra, rb = read(before, "reliability.json")["shifts"], read(after, "reliability.json")["shifts"]
    typer.echo("\nReliability (before -> after)\n")
    typer.echo(
        table(
            ["shift", "accuracy", "ece_raw", "aurc"],
            [
                [s, *(f"{ra[s][m]:.3f} -> {rb[s][m]:.3f}" for m in ("accuracy", "ece_raw", "aurc"))]
                for s in ra
            ],
        )
    )


if __name__ == "__main__":
    app()
