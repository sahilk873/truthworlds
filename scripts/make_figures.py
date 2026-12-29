"""Regenerate the figures shown in the README."""

from pathlib import Path

from truthworlds.plots import design_overview, planted_validation
from truthworlds.report import simulate

if __name__ == "__main__":
    out = Path("docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    design_overview(out / "design.png")
    planted_validation(simulate(seed=0), out / "planted.png")
