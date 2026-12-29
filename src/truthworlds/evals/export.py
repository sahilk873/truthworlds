"""Write the shift suite as JSONL for lm-evaluation-harness."""

from __future__ import annotations

import json
from pathlib import Path

from truthworlds.evals.shifts import SHIFTS, build_shift


def export_lm_eval(out: Path, n_blocks: int = 8, replicates: int = 2, seed: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in SHIFTS:
        rows = [
            {"prompt": e.prompt, "label": int(e.truth)} for e in build_shift(name, n_blocks, replicates, seed)
        ]
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
