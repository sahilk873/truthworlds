<div align="center">

# TruthWorlds

**Is truth in a language model a direction, or a relation?**

Controlled worlds, symmetry analysis and causal interventions for studying how LLMs judge what is true.

[![ci](https://github.com/sahilk873/truthworlds/actions/workflows/ci.yml/badge.svg)](https://github.com/sahilk873/truthworlds/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-257de0)
[![License: MIT](https://img.shields.io/badge/license-MIT-00b894)](LICENSE)

[Idea](#the-idea) · [Method](#method) · [Validation](#validation) · [Quickstart](#quickstart) · [Hypotheses](docs/hypotheses.md) · [Design notes](docs/design.md)

</div>

---

Linear probes can read "true" and "false" out of a language model's hidden states. That is often taken to mean that
truth is a **direction**: a property each statement carries.

But *"the cup is red"* is not true on its own. It is true **of a world**. To judge it, a model has to compare what is claimed
with what it represents as being the case. TruthWorlds is a framework for finding out whether that comparison
is visible in the model's geometry, whether the model uses it, and whether it survives new
wording, new domains and counterfactual worlds.

## The idea

Every prompt describes a small world and makes one claim about it:

```text
Facts: The table is yellow. The lamp is green. The chair is red. The shirt is blue.
Claim: The shirt is not blue.
According to the facts, is the claim true or false? Answer with one word.
```

Crossing every world value with every claimed value, with and without "not", removes the easy shortcuts. For a balanced
set of claims, neither the world, the claimed value nor the word "not" predicts the answer. Only their **interaction** does.

![Truth tables for plain and negated claims, and the predicted effect of editing the world](docs/figures/design.png)

This gives two tests:

1. **Geometry.** Renaming the values does not change what is true. That symmetry splits the interaction into parts, and
   each theory of truth puts its signal in a different part.
2. **Causality.** Edit the represented world and leave the claim alone. If the model compares the two, claims that become true
   and claims that become false should move in *opposite* directions. A generic "more true" vector pushes both the same way.

| If truth is encoded as… | the signal is… | and the verdict reads |
|---|---|---|
| one universal direction | the same for every value and domain, and flips with "not" | *universal direction* |
| a match detector | the same everywhere, but ignores "not" | *polarity-blind comparator* |
| a direction per context | shared across values, but not across domains | *context-bound direction* |
| a content-specific relation | different for each pair of values | *content-specific relation* |

The decision rules, and what would count against each hypothesis, are written down in advance in
[docs/hypotheses.md](docs/hypotheses.md).

## Method

```mermaid
flowchart LR
    W["<b>Synthetic worlds</b><br/>world × claim × polarity"] --> X["<b>Activations</b><br/>every layer, three tokens"]
    X --> G["<b>Geometry</b><br/>symmetry decomposition"]
    X --> C["<b>Causal tests</b><br/>patch, steer, ablate, mediate"]
    W --> R["<b>Reliability</b><br/>reference + eight shifts"]
    W --> P["<b>Post-training</b><br/>LoRA, DPO, reward model"]
    P -. "tuned model" .-> X
    G --> V["<b>Report</b>"]
    C --> V
    R --> V
```

| Area | What it does | Code |
|---|---|---|
| **Representation geometry** | S<sub>K</sub> symmetry decomposition with cross-validated energies, layerwise onset, transfer of directions, additive and bilinear probes | [`geometry/`](src/truthworlds/geometry) |
| **Causal interpretability** | subspace interchange, steering, ablation, causal mediation down to single heads, sparse-autoencoder feature ablation | [`causal/`](src/truthworlds/causal) |
| **Robustness** | test sets that each change one thing and defeat a named shortcut | [`evals/shifts.py`](src/truthworlds/evals/shifts.py) |
| **Reliability** | calibration, selective prediction with a certified risk bound, detection of claims the world does not settle | [`reliability/`](src/truthworlds/reliability) |
| **Post-training** | DPO with LoRA, a pairwise reward model, an audit of preference evaluators | [`posttraining/`](src/truthworlds/posttraining) |
| **LLM evaluation** | Inspect AI tasks and an lm-evaluation-harness task group | [`evals/`](src/truthworlds/evals) |

**Built with** TransformerLens, NNsight, SAELens, TRL, PEFT, Inspect AI and lm-evaluation-harness. TransformerLens
runs the main experiments. NNsight runs the unmodified Hugging Face model as an independent check, and the tests require the two
backends to agree.

### One change at a time

Each test set changes a single thing, so a drop in accuracy has a single explanation.

| Shift | Example | Shortcut it defeats |
|---|---|---|
| `reference` | *The shirt is not blue.* | – |
| `heldout_content` | *The boat is not white.* | memorised vocabulary |
| `heldout_domain` | *James does not own a rabbit.* | domain-specific matching |
| `paraphrase` | *The color of the shirt is not blue.* | template matching |
| `inverse` | *Blue is not the color of the shirt.* | position of the value |
| `embedded` | *It is not the case that the shirt is blue.* | spotting a local "not" |
| `updated` | *The shirt is green. […] Now the shirt is blue.* | words that appear together |
| `alias` | *The shirt is the same color as the table.* | words that appear together |
| `prior_conflict` | *The banana is purple.* | common sense |

## Validation

An analysis like this is only useful if it would recognise each answer when that answer is correct. So before being pointed at a
model, the estimators are run on simulated activations with a known geometry planted inside.

![Estimated geometry for six planted hypotheses](docs/figures/planted.png)

All six are identified correctly. A shortcut with no relational signal is reported as "not detected", and an equal mix of two
geometries as "mixed" instead of being forced into a category.

The interventions are checked against exact identities on small random networks. For example, patching the full final
state has to reproduce the counterfactual output.

### Auditing the evaluators

Preference optimisation is only as good as the evaluator behind it. Every label here has a symbolic ground truth, so an
evaluator's blind spots can be measured exactly:

| Preference accuracy | noisy | lexical | polarity-blind | common sense |
|---|---|---|---|---|
| Overall | 0.79 | 0.87 | 0.50 | 0.97 |
| Negated claims | 0.78 | 0.87 | **0.00** | 0.97 |
| Claim names an outdated value | 0.75 | **0.00** | 0.50 | 1.00 |
| Claim is plausible but false here | 0.88 | 1.00 | 0.50 | **0.00** |

An evaluator can look 97% accurate and still be wrong *every time* on the cases that matter. Training on one of these shows
which blind spots a policy inherits.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sahilk873/truthworlds && cd truthworlds
uv sync --all-extras

uv run pytest -q                                  # no model downloads
uv run truthworlds simulate                       # recover the planted geometries
uv run truthworlds audit-evaluators               # reproduce the table above
uv run truthworlds plan configs/gemma3_4b.yaml    # size of a run, before paying for it
uv run truthworlds run configs/smoke.yaml         # every stage end to end, on GPT-2
```

The estimators also work on their own, on any activations arranged as
`[replicate, world value, claimed value, polarity, hidden]`:

```python
from truthworlds.geometry.decompose import ProfileEstimator
from truthworlds.geometry.simulate import plant
from truthworlds.hypotheses import judge

data = plant("relational")  # or your own blocks, with the domain of each
result = judge(ProfileEstimator.fit(data.blocks, data.groups))

print(result.verdict)  # content-specific relation
print(result.shares["content"])  # estimate with a 95% interval
```

### Experiments

| Config | Model | Question |
|---|---|---|
| [`gemma3_4b`](configs/gemma3_4b.yaml) | Gemma 3 4B-it | main experiment, with Gemma Scope 2 SAEs |
| [`gemma3_4b_transforms`](configs/gemma3_4b_transforms.yaml) | Gemma 3 4B-it | does the geometry survive new wording and world structure? |
| [`qwen25_3b`](configs/qwen25_3b.yaml) | Qwen2.5-3B-Instruct | does it replicate in another model family? |
| [`qwen25_0.5b`](configs/qwen25_0.5b.yaml) | Qwen2.5-0.5B-Instruct | small-scale development |
| [`smoke`](configs/smoke.yaml) | GPT-2 | installation check |

Each run writes tables, figures and a `report.md` to `results/<name>/`. Use [`scripts/run.slurm`](scripts/run.slurm) on a cluster.

<details>
<summary><b>Does post-training change the geometry, or only the readout?</b></summary>

```bash
uv run truthworlds train Qwen/Qwen2.5-0.5B-Instruct adapters/qwen25_0.5b_dpo --evaluator oracle
uv run truthworlds run configs/qwen25_0.5b.yaml
uv run truthworlds run configs/qwen25_0.5b_dpo.yaml
uv run truthworlds compare results/qwen25_0.5b results/qwen25_0.5b_dpo
```

Replace `oracle` with a flawed evaluator to see which errors are inherited.

</details>

<details>
<summary><b>Run the test sets in Inspect or lm-evaluation-harness</b></summary>

```bash
uv run inspect eval src/truthworlds/evals/inspect_tasks.py \
  --model hf/Qwen/Qwen2.5-0.5B-Instruct -M do_sample=false

uv run truthworlds export-eval
uv run lm-eval run --model hf --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct \
  --include_path src/truthworlds/evals/lm_eval --tasks truthworlds --apply_chat_template
```

After training, add `peft=adapters/qwen25_0.5b_dpo` to `--model_args` and run `--tasks truthfulqa_mc1 arc_easy`
to check that general ability is intact.

</details>

## Project status

The framework is complete and tested. **This repository does not report findings about pretrained models yet**, so everything
shown above comes from simulated activations or symbolic evaluation. The Gemma 3 and Qwen2.5 experiments are the next step.

## Reading further

- **[Hypotheses and decision rules](docs/hypotheses.md)**: what each theory predicts, what would count against it, and what these tests cannot show
- **[Design notes](docs/design.md)**: why the data, estimators, controls and training setup are the way they are

This work builds on research into linear truth representations
([Marks & Tegmark 2023](https://arxiv.org/abs/2310.06824), [Bürger et al. 2024](https://arxiv.org/abs/2407.12831),
[Burns et al. 2022](https://arxiv.org/abs/2212.03827)), their limits
([Levinstein & Herrmann 2023](https://arxiv.org/abs/2307.00175), [Schouten et al. 2024](https://arxiv.org/abs/2404.18865)),
and represented world states
([Li et al. 2021](https://arxiv.org/abs/2106.00737), [Feng & Steinhardt 2023](https://arxiv.org/abs/2310.17191),
[Feng et al. 2024](https://arxiv.org/abs/2406.19501)). The full list is in the [design notes](docs/design.md#references).

## License

[MIT](LICENSE) © Sahil Kapadia
