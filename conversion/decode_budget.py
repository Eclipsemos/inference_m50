"""Relate M11.189 projection requests to card cycles and same-run HTTP rates.

Rates use all prompt pairs. Cycle fractions come from a separate profiled
prompt. Amdahl estimates assume unchanged costs outside each selected group.
"""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

from .compare_cycles import summarize
from .profile_cycles import costs
from .projection_bytes import operator_group


def _rates(stream, trace):
    trials = {t["backend"]: t for t in stream["trials"]}
    if (
        len(trials) != len(stream["trials"])
        or not {"compiled", "vendor"} <= trials.keys()
    ):
        raise ValueError("Expected distinct compiled and vendor trials")
    left, right = trials["compiled"], trials["vendor"]
    if left["sha256"] != trace["program_sha256"]:
        raise ValueError("Different compiled program")
    rates = []
    n = stream["n"]
    if n < 3 or not left["samples"]:
        raise ValueError("Expected at least three tokens per request")
    for a, b in zip(left["samples"], right["samples"], strict=True):
        if a["ids"] != b["ids"]:
            raise ValueError("Mismatched prompts")
    for trial in (left, right):
        seconds = 0
        for s in trial["samples"]:
            interval = s["last"] - s["first"]
            if len(s["tokens"]) != n or not isfinite(interval) or interval <= 0:
                raise ValueError("Invalid stream timing or length")
            seconds += interval
        rates.append(len(trial["samples"]) * (n - 1) / seconds)
    prompt = trace["original"]
    if not any(
        s["ids"] == prompt["ids"] and s["tokens"] == prompt["tokens"][:n]
        for s in left["samples"]
    ):
        raise ValueError("Trace does not reproduce any compiled HTTP sample")
    return rates


def budget(weights, trace, stream):
    opts = stream["compiled_options"]
    if (
        weights["program_sha256"] != trace["program_sha256"]
        or not weights["scaled_linear"]
        or not weights["trim_mlp"]
        or weights["device"] != stream["device"]
        or not all(
            opts[k]
            for k in (
                "device_greedy",
                "linked",
                "split_rms",
                "te_controls",
                "batched_history",
                "half_history",
                "vp_history",
                "vp_update",
                "vp_attention",
            )
        )
        or any(
            not (trace[k] and opts[k])
            for k in ("scaled_linear", "ring_conv", "early_vp")
        )
        or "weight_sha256" in trace
        or opts.get("row_head")
        or any(
            opts.get(k + "_sha256") for k in ("paired_mlp", "paired_qkv", "combined")
        )
    ):
        raise ValueError(
            "Expected matching scaled-linear runs with the original backbone"
        )
    compiled, vendor = _rates(stream, trace)
    stop = stream["n"]
    summary = summarize(trace, stop)
    total = summary["cycles_per_step"]
    cycles = Counter()
    for step in trace["profile"]["times"][2:stop]:
        for name, value in costs(trace["labels"], step["cycles"]).items():
            if name.startswith("m64_te_rows_2048."):
                cycles[name.split(".")[1]] += value
            elif name == "vocab":
                cycles["head"] += value
    requested = Counter()
    count = Counter()
    for row in weights["compiled"]["groups"]:
        k = row["group"]
        requested[k] += row["requested"]
        count[k] += row["products"]
    expected = Counter(
        operator_group(output)
        for k, output in trace["labels"]
        if k == "m64_te_rows_2048"
    )
    if set(cycles) != set(requested) or count != expected:
        raise ValueError("Projection labels or counts differ")
    groups = {
        k: dict(
            products=count[k],
            requested_mib=requested[k] / 2**20,
            cycles=v / (stop - 2),
            share=v / (stop - 2) / total,
        )
        for k, v in cycles.most_common()
    }
    joint = sum(row["share"] for row in groups.values())
    tower = joint - groups["head"]["share"]
    saved = 1 - compiled / vendor
    return dict(
        compiled_tps=compiled,
        vendor_tps=vendor,
        gap_ms=1000 / compiled - 1000 / vendor,
        required_fraction_saved=saved,
        trace_steps=stop - 2,
        trace_cycles_per_step=total,
        groups=groups,
        requested_mib=sum(requested.values()) / 2**20,
        projected_tps_if_tower_time_halved=compiled / (1 - tower / 2),
        projected_tps_if_tower_and_head_time_halved=compiled / (1 - joint / 2),
        required_tower_and_head_fraction_saved=saved / joint,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "trace", "stream"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = budget(
        *(
            json.loads(p.read_text(encoding="utf8"))
            for p in (args.weights, args.trace, args.stream)
        )
    )
    print(json.dumps(result, indent=2))
