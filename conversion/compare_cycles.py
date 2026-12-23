"""Compare decode cycles over the same token history, excluding the first two steps."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .profile_cycles import costs


def category(name):
    if name.startswith("m64_te_rows_2048."):
        return "projection"
    if name.startswith("qwen35_te_pack."):
        return "packing"
    if name.startswith("qwen35_te_reduce"):
        return "reduction"
    return {
        "qwen35_conv_silu": "convolution",
        "qwen35_vp_history": "history",
        "qwen35_vp_scores": "attention",
        "qwen35_vp_values": "attention",
        "vocab": "vocab",
    }.get(name, "other")


def summarize(trace, stop):
    original = trace["original"]
    profile = trace["profile"]
    n = len(original["tokens"])
    if (
        not 2 < stop <= n
        or len(profile["times"]) != n
        or len(original["seconds"]) != n
        or any(profile[k] != original[k] for k in ("tokens", "state"))
    ):
        raise ValueError("Invalid trace length or profiling changed results")
    groups = Counter()
    for step in profile["times"][2:stop]:
        for name, cycles in costs(trace["labels"], step["cycles"]).items():
            groups[category(name)] += cycles
    seconds = sum(original["seconds"][2:stop])
    if seconds <= 0:
        raise ValueError("Expected a positive decode time")
    return {
        "tokens_per_second": (stop - 2) / seconds,
        "cycles_per_step": sum(groups.values()) / (stop - 2),
        "groups": {k: v / (stop - 2) for k, v in groups.items()},
    }


def compare(before, after, stop=None):
    a, b = (t["original"] for t in (before, after))
    if stop is None:
        stop = min(len(a["tokens"]), len(b["tokens"]))
    if a["ids"] != b["ids"] or a["tokens"][: stop - 1] != b["tokens"][: stop - 1]:
        raise ValueError("Different prompts or decode histories")
    base, candidate = (summarize(t, stop) for t in (before, after))
    left, right = (s["groups"] for s in (base, candidate))
    return {
        "first_position": len(a["ids"]) + 1,
        "last_position": len(a["ids"]) + stop - 2,
        "before": base,
        "after": candidate,
        "cycles_saved_per_step": {
            k: left.get(k, 0) - right.get(k, 0)
            for k in sorted(left.keys() | right.keys())
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--steps", type=int, help="Common prefix length including warmup"
    )
    args = parser.parse_args()
    traces = [
        json.loads(p.read_text(encoding="utf8")) for p in (args.before, args.after)
    ]
    print(json.dumps(compare(*traces, stop=args.steps), indent=2))
