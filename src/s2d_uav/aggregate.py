from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def aggregate_seed_files(paths: list[str | Path]) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("At least two seed metric files are required")
    records = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    summary: dict[str, Any] = {"seeds": len(records), "ddof": 1, "metrics": {}}
    for key in ("ne", "sr", "osr"):
        values = np.asarray([float(record[key]) for record in records])
        summary["metrics"][key] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "values": values.tolist(),
        }
    episode_counts = {int(record["episodes"]) for record in records}
    summary["episodes_per_seed"] = (
        episode_counts.pop() if len(episode_counts) == 1 else sorted(episode_counts)
    )
    return summary
