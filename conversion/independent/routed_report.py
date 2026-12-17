"""Recompute archived GPU quality totals and paired intervals without CUDA."""

import json
import math

from .summarize import base, interval, totals


def report():
    folder = base.parent / "qwen30b-routed"
    profiles = {}
    output = {}
    workload = None
    for name in ("bf16", "astra", "intel", "intel_m50", "routed"):
        data = json.loads((folder / f"{name}.json").read_bytes())
        workload = workload or data["workload"]
        if data["model"] != name or data["workload"] != workload:
            raise ValueError("Mismatched model or validation set")
        rows = data["cases"]
        if len(rows) != 68 or any(row["tokens"] != 64 for row in rows[36:]):
            raise ValueError("Unexpected sample lengths")
        profiles[name] = rows
        for key, group, expected in (
            ("original", rows[:36], 1454),
            ("held_out", rows[36:], 2048),
        ):
            result = totals(group)
            if result["tokens"] != expected or not all(
                math.isclose(value, data[key][metric], rel_tol=1e-12)
                for metric, value in result.items()
            ):
                raise ValueError(f"Invalid {name} {key} totals")
            output.setdefault(key, {})[name] = result
    for key, part in (("original", slice(36)), ("held_out", slice(36, None))):
        for name in ("astra", "intel", "intel_m50"):
            output[key][f"routed_minus_{name}_95"] = {
                metric: interval(profiles["routed"][part], profiles[name][part], metric)
                for metric in ("hits", "log_ppl", "kl")
            }
    return output


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
