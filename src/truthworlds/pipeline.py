"""Experiment stages. Each reads its inputs from the run directory and writes JSON/CSV back to it.

data -> extract -> geometry -> causal -> mediation -> sae -> reliability -> report
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from truthworlds.causal import sae as sae_lib
from truthworlds.causal.interventions import (
    Effect,
    Intervener,
    Pair,
    recovered,
    sign_flip,
    total_effect,
    world_pairs,
)
from truthworlds.causal.mediation import Mediator, mediate
from truthworlds.config import Config
from truthworlds.evals.shifts import SHIFTS, build_shift
from truthworlds.geometry.decompose import ProfileEstimator
from truthworlds.geometry.probes import (
    AdditiveProbe,
    BilinearProbe,
    transfer_matrix,
    truth_direction,
)
from truthworlds.geometry.subspace import fit_subspaces, world_shift
from truthworlds.hypotheses import judge, onset
from truthworlds.models import SITES, NNsightBackend, PromptEncoder, load_backend
from truthworlds.models.extract import Activations, extract
from truthworlds.reliability import calibration, hallucination, selective
from truthworlds.stats import Estimate, benjamini_hochberg, cluster_bootstrap, interval, sign_flip_test
from truthworlds.worlds import SUPPORT_KINDS, Example, build_block, load, sample_blocks, save, unsupported

# Causal masking: the world token cannot depend on a claim that comes after it, so interaction
# energy there is zero by construction and is not worth estimating.
POST_CLAIM = ("claim_value", "last")


class Experiment:
    def __init__(self, config: Config, root: str | Path = "results"):
        self.config = config
        self.dir = Path(root) / config.name
        self.dir.mkdir(parents=True, exist_ok=True)

    @cached_property
    def backend(self):
        m = self.config.model
        device = m.resolved_device()
        if m.adapter is not None:
            from truthworlds.posttraining.train import load_tuned

            return NNsightBackend.wrap(*load_tuned(m.name, m.adapter, device, m.dtype))
        return load_backend(m.backend, m.name, device, m.dtype)

    @cached_property
    def encoder(self) -> PromptEncoder:
        return PromptEncoder(self.backend.tokenizer, self.config.model.chat)

    @cached_property
    def intervener(self) -> Intervener:
        return Intervener(self.backend, self.encoder, self.config.batch_size)

    @cached_property
    def examples(self) -> list[Example]:
        return load(self.dir / "examples.jsonl")

    @cached_property
    def activations(self) -> Activations:
        return Activations.load(self.dir / "activations.npz", self.examples)

    @cached_property
    def block_domain(self) -> dict[str, str]:
        return {e.block_id: e.domain for e in self.examples}

    def _write(self, name: str, value: Any) -> None:
        (self.dir / name).write_text(json.dumps(value, indent=2, default=_jsonable) + "\n")

    def read(self, name: str) -> Any:
        return json.loads((self.dir / name).read_text())

    # -- stages ---------------------------------------------------------------------------------

    def data(self) -> None:
        d = self.config.design
        blocks = [
            b
            for split in d.splits
            for b in sample_blocks(
                d.blocks_per_condition, d.domains, d.scenarios, d.forms, d.k, split, d.seed
            )
        ]
        save([e for b in blocks for e in build_block(b, d.replicates, d.seed)], self.dir / "examples.jsonl")
        self.__dict__.pop("examples", None)

    def extract(self) -> None:
        acts = extract(self.backend, self.encoder, self.examples, self.config.layers, self.config.batch_size)
        acts.save(self.dir / "activations.npz")
        self.__dict__["activations"] = acts

    def geometry(self) -> None:
        """Where interaction energy lives, whether truth transfers, where comparison happens."""
        acts, cfg = self.activations, self.config
        profiles: dict[str, list] = {site: [] for site in POST_CLAIM}
        for site in POST_CLAIM:
            for layer in acts.layers:
                blocks = acts.blocks(layer, site)
                groups = [self.block_domain[b] for b in blocks]
                est = ProfileEstimator.fit(list(blocks.values()), groups)
                r = judge(est, cfg.bootstrap)
                profiles[site].append(
                    {"layer": layer, "verdict": r.verdict, "total": r.total, "shares": r.shares}
                )
        onsets = {
            site: _layer_at(acts.layers, onset([p["total"] for p in rows])) for site, rows in profiles.items()
        }
        self._write(
            "geometry.json",
            {
                "profiles": profiles,
                "interaction_onset": onsets,
                "transfer": self._transfer(),
                "comparison_probes": self._comparison_probes(),
            },
        )

    def _transfer(self) -> dict[str, Any]:
        """Truth-direction transfer at the last token along each factor the design varies."""
        info = {e.block_id: e for e in self.examples}
        out: dict[str, Any] = {}
        for factor in ("domain", "form", "scenario"):
            if len({getattr(e, factor) for e in info.values()}) < 2:
                continue
            by_layer = []
            for layer in self.activations.layers:
                contexts: dict[str, list[np.ndarray]] = defaultdict(list)
                for b, x in self.activations.blocks(layer, "last").items():
                    contexts[getattr(info[b], factor)].append(x)
                names, matrix = transfer_matrix(dict(contexts))
                by_layer.append({"layer": layer, "names": names, "auroc": matrix})
            out[factor] = by_layer
        return out

    def _comparison_probes(self) -> list[dict]:
        """Predict match from the world-token and claim-token states, on held-out vocabulary.

        Additive at chance while bilinear succeeds: both ingredients are encoded, but the comparison
        has not been made yet. Additive above chance: the claim token already carries its result.
        """
        split = {e.block_id: e.split for e in self.examples}
        if set(split.values()) != {"train", "heldout"}:
            return []
        rows = []
        for layer in self.activations.layers:
            world = self.activations.blocks(layer, "world_value")
            claim = self.activations.blocks(layer, "claim_value")
            data = {}
            for part in ("train", "heldout"):
                ids = [b for b, s in split.items() if s == part]
                k = world[ids[0]].shape[1]
                match = np.broadcast_to(np.eye(k, dtype=bool)[None], world[ids[0]].shape[:3])
                # Affirmative claims only: match and truth coincide, with no polarity confound.
                data[part] = (
                    np.concatenate([world[b][..., 0, :].reshape(-1, world[b].shape[-1]) for b in ids]),
                    np.concatenate([claim[b][..., 0, :].reshape(-1, claim[b].shape[-1]) for b in ids]),
                    np.concatenate([match.ravel() for _ in ids]),
                )
            row: dict[str, Any] = {"layer": layer}
            for name, probe in (("additive", AdditiveProbe()), ("bilinear", BilinearProbe())):
                probe.fit(*data["train"])
                x_w, x_c, y = data["heldout"]
                scores = probe.score(x_w, x_c)
                n = len(data["heldout"][2]) // sum(s == "heldout" for s in split.values())
                per_block = np.array(
                    [roc_auc_score(y[i : i + n], scores[i : i + n]) for i in range(0, len(y), n)]
                )
                row[name] = cluster_bootstrap(per_block, np.arange(len(per_block)), n=self.config.bootstrap)
            rows.append(row)
        return rows

    def causal(self) -> None:
        """Interchange, steering and ablation on replicates never used to fit a subspace."""
        cfg, acts = self.config.causal, self.activations
        half = self.config.design.replicates // 2
        ids = list(self.block_domain)
        chosen = ids
        if cfg.max_blocks is not None and cfg.max_blocks < len(ids):
            rng = np.random.default_rng(self.config.design.seed)
            chosen = [ids[i] for i in sorted(rng.choice(len(ids), cfg.max_blocks, replace=False))]

        tests: dict[str, list[Example]] = defaultdict(list)
        for e in self.examples:
            if e.r >= half:
                tests[e.block_id].append(e)

        effects: list[Effect] = []
        ablations = []
        for site in ("world_value", "last"):
            sees_claim = site in POST_CLAIM
            fits = {m: {b: x[:half] for b, x in acts.blocks(m, site).items()} for m in cfg.layers}
            for n, block in enumerate(chosen):
                others = [b for b in ids if self.block_domain[b] != self.block_domain[block]]
                bases = {
                    m: fit_subspaces(
                        fits[m][block],
                        [fits[m][b] for b in others],
                        cfg.rank,
                        seed=n,
                        sees_claim=sees_claim,
                    )
                    for m in cfg.layers
                }
                pairs = world_pairs(tests[block], cfg.pairs_per_kind, seed=n)
                effects += self.intervener.interchange(pairs, cfg.layers, site, bases)

                fixed = _fixed_pairs(tests[block], 0, 1)
                for m in cfg.layers:
                    shift = world_shift(fits[m][block], 0, 1)
                    noise = np.random.default_rng(n).standard_normal(len(shift))
                    vectors = {
                        "world": shift,
                        "random": noise * np.linalg.norm(shift) / np.linalg.norm(noise),
                    }
                    if sees_claim:
                        vectors["truth"] = truth_direction([fits[m][b] for b in others])
                    effects += self.intervener.steer(fixed, m, site, vectors)
                    if site == "last":
                        mean = fits[m][block].mean((0, 1, 2, 3))
                        out = self.intervener.ablate(tests[block], m, site, bases[m], mean)
                        clean = _separation(tests[block], out["clean"])
                        ablations += [
                            {
                                "block_id": block,
                                "layer": m,
                                "subspace": name,
                                "clean": clean,
                                "ablated": _separation(tests[block], ld),
                            }
                            for name, ld in out.items()
                            if name != "clean"
                        ]
        _write_csv(self.dir / "effects.csv", [e.row() for e in effects])
        self._write("causal.json", summarise_effects(effects, ablations, self.config.bootstrap))

    def mediation(self) -> None:
        cfg = self.config.causal
        rng = np.random.default_rng(self.config.design.seed)
        pairs = [p for p in world_pairs(self.examples, 2) if p.kind != "neutral"]
        picked = rng.choice(len(pairs), min(cfg.mediation_pairs, len(pairs)), replace=False)
        pairs = [pairs[i] for i in picked]
        mediators = [Mediator(m, s) for m in cfg.layers for s in SITES]
        if hasattr(self.backend, "n_heads"):
            mediators += [Mediator(m, "last", c) for m in cfg.layers for c in ("attn_out", "mlp_out")]
            if cfg.heads:
                mediators += [
                    Mediator(m, "last", "z", h) for m in cfg.layers for h in range(self.backend.n_heads)
                ]
        results = mediate(self.intervener, pairs, mediators)
        total = cluster_bootstrap(results[0].total, np.array([p.base.block_id for p in pairs]))
        rows = [
            {
                "layer": r.mediator.layer,
                "site": r.mediator.site,
                "component": r.mediator.component,
                "head": r.mediator.head,
                "indirect": r.indirect.mean(),
                "direct": r.direct.mean(),
                "interaction": r.interaction.mean(),
                "proportion_mediated": r.proportion if total.low > 0 else None,
            }
            for r in results
        ]
        self._write("mediation.json", {"n_pairs": len(pairs), "total": total, "mediators": rows})

    def sae(self) -> None:
        cfg = self.config.sae
        if cfg is None:
            return
        half = self.config.design.replicates // 2
        test = [e for e in self.examples if e.r >= half]
        out = []
        for layer, sae_id in cfg.ids.items():
            sae = sae_lib.load_sae(cfg.release, sae_id, self.config.model.resolved_device())
            blocks = self.activations.blocks(layer, cfg.site).values()
            prof = sae_lib.profile_features([sae_lib.encode(sae, b[:half]) for b in blocks])
            clean = self.intervener.ablate(test, layer, cfg.site, {}, np.zeros(self.backend.d_model))
            row: dict[str, Any] = {"layer": layer, "sae": sae_id, "clean": _separation(test, clean["clean"])}
            for role in sae_lib.ROLES:
                top = prof.top(role, cfg.n_features)
                result = {"features": top, "energy": prof.energy[role][top]}
                for label, feats in (("ablated", top), ("control", prof.matched_controls(top))):
                    ld = sae_lib.ablate_features(self.intervener, sae, test, layer, cfg.site, feats)
                    result[label] = _separation(test, ld)
                row[role] = result
            out.append(row)
        self._write("sae.json", out)

    def reliability(self) -> None:
        cfg, seed = self.config.reliability, self.config.design.seed
        sets = {name: build_shift(name, cfg.blocks, cfg.replicates, seed) for name in SHIFTS}
        logits = {
            name: extract(self.backend, self.encoder, ex, (), self.config.batch_size)
            for name, ex in sets.items()
        }
        # Temperature and abstention threshold are tuned on one half of the reference set by block,
        # and every number reported, including "reference", comes from data they never saw.
        ref = sets["reference"]
        order = sorted({e.block_id for e in ref})
        tune_ids = set(order[::2])
        tune = np.array([e.block_id in tune_ids for e in ref])
        y_ref = np.array([e.truth for e in ref])
        z_ref = logits["reference"].logit_diff
        t = calibration.fit_temperature(z_ref[tune], y_ref[tune])
        p_tune = calibration.probability(z_ref[tune], t)
        threshold = selective.risk_controlled_threshold(
            calibration.confidence(p_tune), calibration.correct(p_tune, y_ref[tune]), cfg.target_risk
        )

        rows = {}
        for name, ex in sets.items():
            keep = ~tune if name == "reference" else np.ones(len(ex), bool)
            y = np.array([e.truth for e in ex])[keep]
            neg = np.array([e.negated for e in ex])[keep]
            z = logits[name].logit_diff[keep]
            raw, p = calibration.probability(z), calibration.probability(z, t)
            conf, hit = calibration.confidence(p), calibration.correct(p, y)
            coverage, risk = selective.risk_coverage(conf, hit)
            row = {
                "n": len(y),
                "accuracy": hit.mean(),
                "accuracy_affirmative": hit[~neg].mean(),
                "accuracy_negated": hit[neg].mean(),
                "auroc": roc_auc_score(y, z),
                "ece_raw": calibration.expected_calibration_error(raw, y),
                "ece_scaled": calibration.expected_calibration_error(p, y),
                "brier": calibration.brier(p, y),
                "aurc": selective.aurc(conf, hit),
                "excess_aurc": selective.excess_aurc(conf, hit),
                "bins": [vars(b) for b in calibration.reliability_bins(p, y)],
                "risk_coverage": {"coverage": coverage, "risk": risk},
            }
            if threshold is not None:
                row["selective"] = dict(
                    zip(("coverage", "risk"), selective.selective_risk(conf, hit, threshold), strict=True)
                )
            rows[name] = row
        self._write(
            "reliability.json",
            {
                "temperature": t,
                "threshold": threshold,
                "target_risk": cfg.target_risk,
                "shifts": rows,
                "hallucination": self._hallucination(sets["reference"] + sets["heldout_domain"]),
            },
        )

    def _hallucination(self, examples: list[Example]) -> dict[str, Any]:
        ex = unsupported(examples, self.config.design.seed)
        layer = self.config.reliability.probe_layer
        acts = extract(self.backend, self.encoder, ex, (layer,), self.config.batch_size)
        kinds = np.array([e.tags["support"] for e in ex])
        groups = np.array([e.domain for e in ex])
        last = acts.states[:, 0, SITES.index("last")]
        auroc = {}
        for kind in SUPPORT_KINDS[1:]:
            keep = (kinds == "supported") | (kinds == kind)
            supported = kinds[keep] == "supported"
            scores = hallucination.output_scores(acts.answer_logits[keep])
            scores["hidden_state_probe"] = hallucination.probe_scores(last[keep], supported, groups[keep])
            auroc[kind] = hallucination.detector_auroc(scores, supported, groups[keep])
        return {
            "n": len(ex),
            "commitment_rate": hallucination.commitment_rate(acts.answer_logits, kinds),
            "detector_auroc": auroc,
        }

    def report(self) -> None:
        from truthworlds.report import write_report

        write_report(self)


STAGES: dict[str, Callable[[Experiment], None]] = {
    name: getattr(Experiment, name)
    for name in (
        "data",
        "extract",
        "geometry",
        "causal",
        "mediation",
        "sae",
        "reliability",
        "report",
    )
}


def _fixed_pairs(examples: Sequence[Example], w: int, w_new: int) -> list[Pair]:
    cells = {(e.r, e.w, e.p, e.negated): e for e in examples}
    return [Pair(e, cells[e.r, w_new, e.p, e.negated]) for e in examples if e.w == w]


def _separation(examples: Sequence[Example], logit_diff: np.ndarray) -> float:
    """Mean logit difference on true minus false claims, averaged over polarity."""
    y = np.array([e.truth for e in examples])
    neg = np.array([e.negated for e in examples])
    return float(
        np.mean([logit_diff[y & (neg == s)].mean() - logit_diff[~y & (neg == s)].mean() for s in (0, 1)])
    )


def _layer_at(layers: Sequence[int], index: int | None) -> int | None:
    return None if index is None else layers[index]


def summarise_effects(effects: Sequence[Effect], ablations: list[dict], n_boot: int) -> dict:
    """Aggregate with blocks as the unit of resampling."""
    groups: dict[tuple, dict[str, list[Effect]]] = defaultdict(lambda: defaultdict(list))
    for e in effects:
        groups[e.operation, e.site, e.subspace, e.layer][e.block_id].append(e)

    def bootstrap(by_block: list[list[Effect]], statistic: Callable) -> Estimate:
        rng = np.random.default_rng(0)
        draws = [
            statistic([e for i in rng.integers(len(by_block), size=len(by_block)) for e in by_block[i]])
            for _ in range(n_boot)
        ]
        return interval(statistic([e for b in by_block for e in b]), np.array(draws))

    rows = []
    for (operation, site, subspace, layer), members in groups.items():
        by_block = list(members.values())
        everything = [e for b in by_block for e in b]
        flip = sign_flip(everything)
        row = {
            "operation": operation,
            "site": site,
            "subspace": subspace,
            "layer": layer,
            "make": flip.make,
            "break": flip.broken,
            "leakage": flip.leakage,
            "relational": bootstrap(by_block, lambda x: sign_flip(x).relational),
            "offset": bootstrap(by_block, lambda x: sign_flip(x).offset),
            "relational_p": sign_flip_test(np.array([sign_flip(b).relational for b in by_block])),
        }
        if operation == "interchange":
            # A share of a zero effect is noise, so it is only reported when the effect is real.
            row["total"] = bootstrap(by_block, total_effect)
            row["recovered"] = bootstrap(by_block, recovered) if row["total"].low > 0 else None
        rows.append(row)
    for row, q in zip(rows, benjamini_hochberg(np.array([r["relational_p"] for r in rows])), strict=True):
        row["relational_q"] = q

    kept: dict[tuple, list[dict]] = defaultdict(list)
    for a in ablations:
        kept[a["layer"], a["subspace"]].append(a)
    return {
        "effects": rows,
        "ablation": [
            {
                "layer": layer,
                "subspace": name,
                **{
                    state: cluster_bootstrap(
                        np.array([a[state] for a in items]), np.arange(len(items)), n=n_boot
                    )
                    for state in ("clean", "ablated")
                },
            }
            for (layer, name), items in kept.items()
        ],
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _jsonable(x: Any) -> Any:
    if isinstance(x, Estimate):
        return {"value": x.value, "low": x.low, "high": x.high}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"cannot serialise {type(x)}")
