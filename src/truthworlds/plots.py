"""Figures. Colour follows the entity: a geometry or subspace keeps its hue in every plot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GEOMETRY = {
    "universal_truth": ("Universal truth direction", BLUE),
    "universal_match": ("Universal match direction", ORANGE),
    "local": ("Context-bound direction", AQUA),
    "content": ("Content-specific relation", YELLOW),
}
SUBSPACES = {
    "truth": ("Universal truth (rank 1)", BLUE),
    "world": ("World state", ORANGE),
    "content": ("Content-specific relation", YELLOW),
    "random": ("Random (matched rank)", "#8a8a8a"),
}
SITE_NAMES = {"world_value": "World-value token", "claim_value": "Claim-value token", "last": "Last token"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#84b9f3", "#257de0", "#0e3d7e"])

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.titlesize": 10,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 200,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _legend(fig: plt.Figure, ax: plt.Axes, ncol: int = 4) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol)


def _line(ax: plt.Axes, x: list[int], rows: list[dict], label: str, color: str) -> None:
    ax.plot(x, [r["value"] for r in rows], color=color, lw=2, marker="o", ms=4, label=label)
    ax.fill_between(x, [r["low"] for r in rows], [r["high"] for r in rows], color=color, alpha=0.15, lw=0)


def design_overview(path: Path) -> None:
    """Why truth is an interaction, and the causal signature that follows from it."""
    values = ["red", "blue", "green", "yellow"]
    k = len(values)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.1), width_ratios=[1, 1, 1.25])
    titles = {False: '"The cup is …"', True: '"The cup is not …"'}
    for ax, (negated, title) in zip(axes, titles.items(), strict=False):
        for w in range(k):
            for p in range(k):
                true = (w == p) != negated
                ax.add_patch(
                    plt.Rectangle((p - 0.47, w - 0.47), 0.94, 0.94, color=BLUE if true else "#eeeeee", lw=0)
                )
                label, color = ("true", "white") if true else ("false", MUTED)
                ax.text(p, w, label, ha="center", va="center", color=color)
        ax.set_xlim(-0.5, k - 0.5)
        ax.set_ylim(k - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(k), values)
        ax.set_yticks(range(k), values)
        ax.set_xlabel("Claimed value")
        ax.set_title(title)
        ax.spines[["left", "bottom"]].set_visible(False)
    axes[0].set_ylabel("Value in the world")

    ax = axes[2]
    bars = [(0, 1, BLUE), (0.8, -1, ORANGE), (2.4, 1, BLUE), (3.2, 1, ORANGE)]
    for x, height, color in bars:
        ax.bar(x, height, width=0.7, color=color)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.6, 3.8)
    ax.set_ylim(-1.35, 1.35)
    ax.set_xticks([0.4, 2.8], ["Relational\ncomputation", 'Generic\n"more true" push'])
    ax.set_yticks([-1, 0, 1], ["toward\nfalse", "0", "toward\ntrue"])
    ax.set_title("Predicted effect of editing the world (schematic)")
    ax.spines[["left", "bottom"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE)]
    ax.legend(
        handles,
        ["Claim becomes true", "Claim becomes false"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        columnspacing=1.2,
        handlelength=1.2,
    )
    fig.tight_layout(w_pad=2)
    _save(fig, path)


PLANTED_NAMES = {
    "shortcut": "Shortcut, no relation",
    "universal": "Universal truth",
    "match_only": "Universal match",
    "local": "Context-bound truth",
    "relational": "Content-specific relation",
    "two_stage": "Relation, then readout",
}


def planted_validation(results: dict[str, dict], path: Path) -> None:
    """Estimated geometry (columns) for each planted hypothesis (rows)."""
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(results) + 0.7))
    for i, r in enumerate(results.values()):
        left = 0.0
        if r["verdict"] == "not detected":
            ax.text(0.01, i, "no interaction detected", va="center", color=MUTED)
        else:
            for key, (label, color) in GEOMETRY.items():
                share = r["shares"][key]
                ax.barh(
                    i,
                    share,
                    left=left,
                    height=0.62,
                    color=color,
                    edgecolor="white",
                    lw=1.5,
                    label=label if i == 1 else None,
                )
                left += share
        ax.text(1.02, i, r["verdict"], va="center", color=INK)
    ax.set_yticks(range(len(results)), [PLANTED_NAMES.get(n, n) for n in results], color=INK)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_xlabel(
        "Estimated share of world × claim interaction energy\n(simulated activations, not model data)"
    )
    ax.invert_yaxis()
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.text(1.02, -0.75, "Verdict", color=MUTED, va="center")
    ax.text(-0.02, -0.75, "Planted", color=MUTED, va="center", ha="right")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in GEOMETRY.values()]
    fig.legend(
        handles, [n for n, _ in GEOMETRY.values()], loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2
    )
    _save(fig, path)


def geometry_by_layer(profiles: dict[str, list[dict]], path: Path) -> None:
    fig, axes = plt.subplots(1, len(profiles), figsize=(3.8 * len(profiles), 2.7), sharey=True)
    for ax, (site, rows) in zip(axes, profiles.items(), strict=True):
        layers = [r["layer"] for r in rows]
        # Shares are meaningless where there is no interaction to divide up.
        ok = [i for i, r in enumerate(rows) if r["verdict"] != "not detected"]
        for key, (label, color) in GEOMETRY.items():
            _line(ax, [layers[i] for i in ok], [rows[i]["shares"][key] for i in ok], label, color)
        for i, r in enumerate(rows):
            if r["verdict"] == "not detected":
                ax.axvspan(layers[i] - 0.5, layers[i] + 0.5, color="#f3f3f3", lw=0)
        ax.set_title(SITE_NAMES[site])
        ax.set_xlabel("Layer")
        ax.set_xlim(min(layers) - 0.5, max(layers) + 0.5)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID, lw=0.7)
    axes[0].set_ylabel("Share of interaction energy")
    fig.tight_layout()
    _legend(fig, axes[-1], ncol=2)
    _save(fig, path)


def transfer(by_layer: list[dict], factor: str, path: Path) -> None:
    """Matrix at the layer where transfer to unseen contexts is best."""

    def off_diagonal(row: dict) -> float:
        m = np.array(row["auroc"], float)
        return float(m[~np.eye(len(m), dtype=bool)].mean())

    best = max(by_layer, key=off_diagonal)
    m, names = np.array(best["auroc"], float), best["names"]
    fig, ax = plt.subplots(figsize=(1.0 * len(names) + 1.2, 0.8 * len(names) + 0.8))
    ax.imshow(m, cmap=SEQUENTIAL, vmin=0.5, vmax=1, aspect="auto")
    for i, j in np.ndindex(m.shape):
        ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] > 0.75 else INK)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel(f"Tested on {factor}")
    ax.set_ylabel(f"Fitted on {factor}")
    ax.set_title(f"Truth-direction AUROC, layer {best['layer']}")
    ax.spines[:].set_visible(False)
    _save(fig, path)


def interchange(effects: list[dict], path: Path) -> None:
    sites = ("world_value", "last")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, site in zip(axes, sites, strict=True):
        # No recovered share exists where the world change itself did not reliably move the verdict.
        valid = [e for e in effects if e.get("recovered") is not None]
        for key, (label, color) in SUBSPACES.items():
            # Claim-dependent subspaces do not exist before the claim is read.
            if rows := _select(valid, "interchange", site, key):
                _line(ax, [r["layer"] for r in rows], [r["recovered"] for r in rows], label, color)
        full = _select(valid, "interchange", site, "full")
        if not full:
            ax.text(
                0.5,
                0.5,
                "total effect not distinguishable\nfrom zero: no share to report",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color=MUTED,
            )
            ax.set_yticks([])
        ax.plot(
            [r["layer"] for r in full],
            [r["recovered"]["value"] for r in full],
            color=INK,
            lw=1.2,
            ls=(0, (4, 2)),
            label="Full state",
        )
        ax.axhline(0, color=GRID, lw=1)
        ax.set_title(SITE_NAMES[site])
        ax.set_xlabel("Layer patched")
        ax.grid(axis="y", color=GRID, lw=0.7)
    axes[0].set_ylabel("Counterfactual effect recovered")
    fig.tight_layout()
    _legend(fig, max(axes, key=lambda a: len(a.get_legend_handles_labels()[1])), ncol=3)
    _save(fig, path)


def steering(effects: list[dict], path: Path) -> None:
    """The sign-flip test: does one fixed vector push the two claims apart, or together?"""
    panels = [
        ("world", "world_value", "Add world shift w→w′"),
        ("truth", "last", "Add universal truth direction"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=False)
    for ax, (vector, site, title) in zip(axes, panels, strict=True):
        rows = _select(effects, "steer", site, vector)
        x = [r["layer"] for r in rows]
        for key, label, color in (
            ("make", "Claim that becomes true in w′", BLUE),
            ("break", "Claim that becomes false in w′", ORANGE),
        ):
            ax.plot(x, [r[key] for r in rows], color=color, lw=2, marker="o", ms=4, label=label)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(f"{title}\n({SITE_NAMES[site].lower()})")
        ax.set_xlabel("Layer")
        ax.grid(axis="y", color=GRID, lw=0.7)
    axes[0].set_ylabel("Δ logit(True) − logit(False)")
    fig.tight_layout()
    _legend(fig, axes[0], ncol=2)
    _save(fig, path)


def reliability(shifts: dict[str, dict], path: Path) -> None:
    """Accuracy by shift, split by polarity."""
    names = list(shifts)
    fig, ax = plt.subplots(figsize=(6.6, 0.34 * len(names) + 0.8))
    for i, n in enumerate(names):
        a, b = shifts[n]["accuracy_affirmative"], shifts[n]["accuracy_negated"]
        ax.plot([a, b], [i, i], color=GRID, lw=2, zorder=1)
        ax.scatter(
            a,
            i,
            s=48,
            color=BLUE,
            edgecolor="white",
            lw=1.5,
            zorder=2,
            label="Affirmative" if i == 0 else None,
        )
        ax.scatter(
            b, i, s=48, color=ORANGE, edgecolor="white", lw=1.5, zorder=2, label="Negated" if i == 0 else None
        )
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 2)))
    ax.text(0.51, len(names) - 0.3, "chance", color=MUTED, ha="left", va="center", fontsize=8.5)
    ax.set_yticks(range(len(names)), [n.replace("_", " ") for n in names], color=INK)
    ax.set_ylim(len(names) + 0.1, -0.6)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Accuracy (label-balanced)")
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    _save(fig, path)


def _select(effects: list[dict], operation: str, site: str, subspace: str) -> list[dict[str, Any]]:
    rows = [e for e in effects if (e["operation"], e["site"], e["subspace"]) == (operation, site, subspace)]
    return sorted(rows, key=lambda r: r["layer"])
