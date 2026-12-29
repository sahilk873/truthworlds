"""Turn a run directory into figures and a short Markdown report."""

from __future__ import annotations

from typing import TYPE_CHECKING

from truthworlds import plots
from truthworlds.geometry.decompose import ProfileEstimator
from truthworlds.geometry.simulate import HYPOTHESES, plant
from truthworlds.hypotheses import judge

if TYPE_CHECKING:
    from truthworlds.pipeline import Experiment


def simulate(seed: int = 0, n_boot: int = 500, **kwargs) -> dict[str, dict]:
    """Run the estimators on every planted geometry."""
    out = {}
    for name in HYPOTHESES:
        p = plant(name, seed=seed, **kwargs)
        r = judge(ProfileEstimator.fit(p.blocks, p.groups), n_boot)
        out[name] = {
            "verdict": r.verdict,
            "total": r.total.value,
            "shares": {k: v.value for k, v in r.shares.items()},
        }
    return out


def table(header: list[str], rows: list[list]) -> str:
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(fmt, r)) + " |" for r in rows])


def _ci(e: dict | None) -> str:
    return "n/a" if e is None else f"{e['value']:.2f} [{e['low']:.2f}, {e['high']:.2f}]"


def write_report(exp: Experiment) -> None:
    cfg, figures = exp.config, exp.dir / "figures"
    figures.mkdir(exist_ok=True)
    has = lambda n: (exp.dir / n).exists()  # noqa: E731
    parts = [
        f"# {cfg.name}",
        f"Model `{cfg.model.name}`"
        + (f" with adapter `{cfg.model.adapter}`" if cfg.model.adapter else "")
        + f", {len(exp.examples)} prompts in {len(exp.block_domain)} blocks. "
        "Intervals are 95% bootstrap intervals over blocks.",
    ]
    if has("geometry.json"):
        g = exp.read("geometry.json")
        plots.geometry_by_layer(g["profiles"], figures / "geometry.png")
        parts += ["## Geometry by layer", "![geometry](figures/geometry.png)"]
        for site, rows in g["profiles"].items():
            parts += [
                f"**{plots.SITE_NAMES[site]}** (interaction onset: layer {g['interaction_onset'][site]})",
                table(
                    ["layer", "verdict", *(n for n, _ in plots.GEOMETRY.values())],
                    [
                        # there is nothing to take a share of where no interaction was detected
                        [
                            r["layer"],
                            r["verdict"],
                            *(
                                _ci(None if r["verdict"] == "not detected" else r["shares"][k])
                                for k in plots.GEOMETRY
                            ),
                        ]
                        for r in rows
                    ],
                ),
            ]
        for factor, by_layer in g["transfer"].items():
            plots.transfer(by_layer, factor, figures / f"transfer_{factor}.png")
            parts.append(f"![transfer across {factor}](figures/transfer_{factor}.png)")
        if g["comparison_probes"]:
            parts += [
                "### Where the comparison happens (held-out vocabulary, AUROC)",
                table(
                    ["layer", "additive", "bilinear"],
                    [[r["layer"], _ci(r["additive"]), _ci(r["bilinear"])] for r in g["comparison_probes"]],
                ),
            ]
    if has("causal.json"):
        c = exp.read("causal.json")
        measurable = any(e.get("recovered") for e in c["effects"])
        if measurable:
            plots.interchange(c["effects"], figures / "interchange.png")
        plots.steering(c["effects"], figures / "steering.png")
        parts += [
            "## Causal tests",
            "![interchange](figures/interchange.png)"
            if measurable
            else "Interchange: changing the world does not reliably move the verdict, so there is no effect "
            "for a subspace to recover.",
            "![steering](figures/steering.png)",
            table(
                ["operation", "site", "vector / subspace", "layer", "relational", "offset", "q"],
                [
                    [
                        e["operation"],
                        e["site"],
                        e["subspace"],
                        e["layer"],
                        _ci(e["relational"]),
                        _ci(e["offset"]),
                        e["relational_q"],
                    ]
                    for e in c["effects"]
                    if e["operation"] == "steer"
                ],
            ),
            "### Subspace ablation at the last token (true minus false separation, logits)",
            table(
                ["layer", "subspace", "clean", "ablated"],
                [[a["layer"], a["subspace"], _ci(a["clean"]), _ci(a["ablated"])] for a in c["ablation"]],
            ),
        ]
    if has("mediation.json"):
        m = exp.read("mediation.json")
        top = sorted(m["mediators"], key=lambda r: -r["indirect"])[:12]
        parts += [
            f"## Mediation ({m['n_pairs']} pairs, top 12 mediators)",
            f"Total effect {_ci(m['total'])} logits"
            + (
                "."
                if m["total"]["low"] > 0
                else ", not distinguishable from zero, so no proportion mediated is given."
            ),
            table(
                ["layer", "site", "component", "NIE", "NDE", "interaction", "proportion"],
                [
                    [
                        r["layer"],
                        r["site"],
                        r["component"] + ("" if r["head"] is None else f".{r['head']}"),
                        r["indirect"],
                        r["direct"],
                        r["interaction"],
                        "n/a" if r["proportion_mediated"] is None else r["proportion_mediated"],
                    ]
                    for r in top
                ],
            ),
        ]
    if has("sae.json"):
        parts += [
            "## SAE features (true/false separation after ablation)",
            table(
                ["layer", "role", "features", "clean", "ablated", "matched control"],
                [
                    [
                        r["layer"],
                        role,
                        len(r[role]["features"]),
                        r["clean"],
                        r[role]["ablated"],
                        r[role]["control"],
                    ]
                    for r in exp.read("sae.json")
                    for role in ("world", "claim", "truth", "match", "conjunction")
                ],
            ),
        ]
    if has("reliability.json"):
        r = exp.read("reliability.json")
        plots.reliability(r["shifts"], figures / "shifts.png")
        t = r["threshold"]
        h = r["hallucination"]
        parts += [
            "## Reliability under shift",
            "![shifts](figures/shifts.png)",
            f"Temperature {r['temperature']:.2f}. "
            + (
                f"No threshold could be certified at {r['target_risk']:.0%} risk."
                if t is None
                else f"Abstention threshold {t:.3f}, certified for {r['target_risk']:.0%} risk "
                "on the reference condition."
            ),
            table(
                ["shift", "n", "accuracy", "ECE raw", "ECE scaled", "AURC", "coverage", "selective risk"],
                [
                    [
                        n,
                        s["n"],
                        s["accuracy"],
                        s["ece_raw"],
                        s["ece_scaled"],
                        s["aurc"],
                        *(
                            (s["selective"]["coverage"], s["selective"]["risk"])
                            if t is not None
                            else ("n/a", "n/a")
                        ),
                    ]
                    for n, s in r["shifts"].items()
                ],
            ),
            "### Unsupported claims",
            "Share of claims answered True/False: "
            + ", ".join(f"{k} {v:.0%}" for k, v in h["commitment_rate"].items())
            + ". Only `supported` claims are settled by the facts. Detecting `absent` entities needs no more "
            "than noticing a new name, so `mentioned` is the column to read.",
            table(
                ["detector", *(f"AUROC, {k}" for k in h["detector_auroc"])],
                [[d, *(a[d] for a in h["detector_auroc"].values())] for d in h["detector_auroc"]["absent"]],
            ),
        ]
    (exp.dir / "report.md").write_text("\n\n".join(parts) + "\n")
