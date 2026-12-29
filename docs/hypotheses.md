# Hypotheses and decision rules

These rules are set in advance of the main experiments, and later changes will be visible in the git history. Rules 2 and 3 are
implemented in [`hypotheses.py`](../src/truthworlds/hypotheses.py), and rules 5 and 6 in
[`pipeline.py`](../src/truthworlds/pipeline.py). Rules 1 and 4 are applied when reading the report.

## Hypotheses

| | Claim | Interaction energy | Direction transfer | World edit *w → w′* at the world token |
|---|---|---|---|---|
| **H0 shortcut** | the verdict ignores the relation | none | chance | no effect, or the same for both claim types |
| **H1 universal direction** | one direction encodes true/false everywhere | mostly universal truth | high across domains and forms | opposite effects |
| **H2 polarity-blind comparator** | the model encodes match, not truth | mostly universal match | reverses under negation | opposite effects |
| **H3 context-bound direction** | each context has its own truth direction | mostly local | high within a domain, low across | opposite effects |
| **H4 content-specific relation** | the code depends on which values are compared | mostly content | low | opposite effects |
| **H5 two-stage** | a relational stage feeds a universal readout | content early, universal truth late | emerges late | opposite effects |

The question in the README is mainly **H1 against H4 and H5**. H5 matters because a universal direction at the last
token does not show that truth was computed without a relation. It may be where the answer is written down.

## Rules

1. **Competence gate.** Representations are interpreted only for models that beat chance on `reference`, for
   affirmative and negated claims separately. Otherwise the run is a negative control.
2. **Detection.** A layer has an interaction only if the 95% interval of its interaction energy excludes zero.
   Failing this is reported as "not detected".
3. **Geometry.** A layer gets a named verdict only if the lower bound of one share exceeds 0.5. Otherwise it
   is "mixed".
4. **Causal use.** A subspace is used by the model if interchanging it recovers more of the counterfactual effect than a
   random subspace of the same rank, with non-overlapping intervals.
5. **Relational effect.** For a steering vector, the effects on claims that become true (*make*) and false (*break*) split into
   `relational = (make − break) / 2` and `offset = (make + break) / 2`. An effect is relational if the first
   is non-zero after Benjamini–Hochberg correction at 5%.
6. **No ratios of nothing.** Shares of an effect are withheld when the total effect is not distinguishable from
   zero.

## What would count against each answer

- **Against H1:** the universal share is a minority at the last token in competent models, or interchanging
  the universal direction recovers little of the counterfactual effect while the content subspace recovers much more.
- **Against H4 and H5:** no layer before the universal direction's onset carries content-specific energy, and
  removing the content subspace leaves the verdict intact.
- **Against any general claim:** the verdict differs between Gemma and Qwen, or between `static` and
  `updated`/`alias` worlds.

## What these tests cannot show

- **An interaction does not refute a universal direction.** A universal truth signal *is* an interaction in this
  design. The split between its components is what distinguishes the hypotheses.
- **Opposite effects of a world edit do not identify the format.** Every competent model should show them. They establish that the
  verdict is computed from a represented world, and they rule out H0.
- **Energy share is not importance.** A small component can drive the output, so geometry and causal results
  are reported separately.
- **"Not detected" is not "absent".** Energies are unbiased, but noisy with few blocks. A fitted probe is more
  sensitive and can pick up a signal that the energy test misses.
- **Before the claim, there is nothing to find.** Under causal masking, the world token cannot depend on the claim.
  Interactions are analysed only at the claim-value and last tokens.
- **Decodable is not known.** A probe that detects unsupported claims shows that the information is present, not that the
  model uses it.
