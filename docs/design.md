# Design decisions

## Data

**Synthetic worlds instead of factual statements.** With real facts, truth is confounded with frequency,
plausibility and topic, and the model's "world state" is unknown. Here the world is given in the prompt, labels
come from symbolic evaluation, and a counterfactual world changes one value.

**All K values appear in every world.** Otherwise a claim about an unmentioned value could be rejected without
binding values to entities.

**K = 4.** At least three values are needed to separate a universal match signal from value-specific structure.
Four give nine interaction dimensions while keeping prompts short.

**Balanced evaluation sets.** The full factorial has one match for every three mismatches, so "not" alone
predicts truth. Behavioural sets are balanced over label and polarity, and probe AUROC is computed within
polarity.

**Negation and rewording are part of the design.** A true affirmative claim in the base wording repeats a fact
verbatim, so a model could detect it by copying. Negated claims dissociate match from truth. The `paraphrase` and
`inverse` forms remove the repetition, and `updated` and `alias` worlds defeat co-occurrence.

**Unsupported claims come as matched triplets.** The same facts are queried about a described entity, an entity that is
mentioned without a value, and an entity that never appears. Only the second comparison is informative.

## Geometry

**Isotypic decomposition instead of PCA or probes alone.** The value labels are arbitrary, so the analysis should not
depend on them. The components invariant under S_K are fixed by the design, need no fitting, and map
onto the hypotheses.

**Cross-validated energies.** Squared norms are positively biased by noise, and more so for components with more dimensions,
which would favour the relational account. Inner products between independent replicates have
expectation zero under noise.

**Sharing is measured across domains.** A direction shared only by blocks of the same domain could reflect its vocabulary.

**Blocks are the unit of inference.** Prompts within a block share content, so intervals resample blocks and tests
flip signs by block.

## Causal tests

**Separate data for fitting and testing.** Subspaces are fitted on half the replicates and tested on the other half. The
universal direction comes from *other domains* only.

**Rank-matched random controls and dose-matched random vectors.** Any sufficiently large edit changes the output.

**Interchange before ablation.** Swapping in values from a real counterfactual run stays closer to the model's own distribution than
deletion does. Ablation is reported as a complement.

**Mediation reports the interaction gap.** Total effect equals indirect plus direct effect only without interaction, and here
an interaction is the hypothesis.

**SAE features are chosen on one half of the data and ablated on the other**, with matched control features. SAEs are optional
because they exist for few models. Gemma 3 4B-it was chosen as the main model because its SAEs were trained on
the same instruct model.

## Two backends

TransformerLens exposes attention and MLP outputs and individual heads. NNsight wraps the unmodified Hugging Face module
and supports residual-stream edits. Tests require matching results, which guards against errors in weight
conversion or hook placement.

**float32.** Effects are logit differences, and bfloat16 resolves logits near 20 only in steps of 0.125.

## Reliability

**Temperature is fitted on `reference` alone** and applied unchanged to every shift. Refitting per shift would hide the
failure being measured.

**The abstention threshold is certified** with a Clopper–Pearson bound, corrected for the number of thresholds tried. The
guarantee covers the reference distribution, and the shifts show how far it breaks.

## Post-training

**DPO, not PPO or GRPO.** The response is a single verdict and the preference is exact, so on-policy exploration has nothing to
discover. The question is what preference optimisation does to the geometry, and DPO is the simplest intervention that poses it.

**A reward model anyway**, because evaluator reliability is one of the questions. It is audited on the same strata as the
scripted evaluators. It is not used to train a policy.

**LoRA**, so that the tuned model is the base model plus a small, removable change.

**Evaluators fail in known ways.** Each implements one plausible shortcut, so an inherited error can be traced to its
source. Random label noise is included as the unbiased comparison.

## Evaluation harnesses

**Inspect** covers free-form generation, abstention and counterfactual consistency, and can run hosted models.
**lm-evaluation-harness** scores the same shifts by log-likelihood next to standard benchmarks, which are used to check for
regressions after DPO.

## Known limits

- Worlds are small and templated, and the vocabulary is English. Results may not carry over to facts stored in weights.
- One entity is queried and one value changes. Multi-hop claims and quantifiers are not covered.
- Four domains give few units for "shared across domains", so universality claims are limited to these domains.
- The causal stage dominates the cost, at about 350,000 forward passes for the main config.

## References

Truth representations:
[The Geometry of Truth](https://arxiv.org/abs/2310.06824) ·
[Truth is Universal](https://arxiv.org/abs/2407.12831) ·
[Discovering Latent Knowledge](https://arxiv.org/abs/2212.03827) ·
[Inference-Time Intervention](https://arxiv.org/abs/2306.03341) ·
[The Internal State of an LLM Knows When It's Lying](https://arxiv.org/abs/2304.13734) ·
[Still No Lie Detector](https://arxiv.org/abs/2307.00175) ·
[Truth-value judgment in language models](https://arxiv.org/abs/2404.18865)

World states and binding:
[Implicit Representations of Meaning](https://arxiv.org/abs/2106.00737) ·
[How do Language Models Bind Entities in Context?](https://arxiv.org/abs/2310.17191) ·
[Propositional Probes](https://arxiv.org/abs/2406.19501)

Causal methods:
[Causal Mediation Analysis](https://arxiv.org/abs/2004.12265) ·
[ROME](https://arxiv.org/abs/2202.05262) ·
[IOI](https://arxiv.org/abs/2211.00593) ·
[Best Practices of Activation Patching](https://arxiv.org/abs/2309.16042) ·
[Distributed Alignment Search](https://arxiv.org/abs/2303.02536) ·
[Sparse Autoencoders](https://arxiv.org/abs/2309.08600) ·
[Gemma Scope](https://arxiv.org/abs/2408.05147) ·
[NNsight and NDIF](https://arxiv.org/abs/2407.14561)

Reliability and post-training:
[Language Models (Mostly) Know What They Know](https://arxiv.org/abs/2207.05221) ·
[Selective Classification](https://arxiv.org/abs/1705.08500) ·
[DPO](https://arxiv.org/abs/2305.18290) ·
[LoRA](https://arxiv.org/abs/2106.09685)
