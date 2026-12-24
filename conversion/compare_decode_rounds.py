"""Audit randomized greedy runs against an independent board trace."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median


def _from_pairs(trace):
    """Adapt verify_decode_plans.measure without trusting pairwise agreement."""
    rows = []
    n = trace["n"]
    for r, pair in enumerate(trace["pairs"]):
        for i, name in enumerate(("original", "scheduled")):
            sample = pair[name]
            if len(sample["tokens"]) != n or sample["ids"] != pair["original"]["ids"]:
                raise ValueError("Mismatched length or prompt in decode pair")
            rows.append(dict(sample, round=r, variant=i))
    return dict(modes=[0, 1], results=rows)


def _rounds(trace):
    modes = trace["modes"]
    if len(modes) < 2 or modes[0] != 0 or len(set(modes)) != len(modes):
        raise ValueError("Expected distinct modes starting with control 0")
    groups = defaultdict(dict)
    for row in trace["results"]:
        group = groups[row["round"]]
        index = row["variant"]
        if type(index) is not int or not 0 <= index < len(modes) or index in group:
            raise ValueError("Invalid or duplicate variant in round")
        n = len(row["tokens"])
        times = row["seconds"]
        if (
            n < 2
            or n != len(times)
            or not row["ids"]
            or not all(isfinite(t) and t > 0 for t in times)
        ):
            raise ValueError("Invalid decode sample")
        if set(row["state"]) != {"history", "state", "keys", "values"} or not all(
            row["state"].values()
        ):
            raise ValueError("Missing cache digests")
        group[index] = row
    if not groups or any(len(g) != len(modes) for g in groups.values()):
        raise ValueError("Expected complete rounds")
    return groups


def _key(row):
    return tuple(row["ids"]), len(row["tokens"])


def audit(trace, reference):
    """Exclude a whole round on any mismatch, retaining all failures in the report."""
    if "pairs" in trace:
        trace = _from_pairs(trace)
    if "pairs" in reference:
        reference = _from_pairs(reference)
    expected = {}
    for rows in _rounds(reference).values():
        for row in rows.values():
            pair = row["tokens"], row["state"]
            if expected.setdefault(_key(row), pair) != pair:
                raise ValueError(
                    "Inconsistent reference for the same prompt and length"
                )

    groups = _rounds(trace)
    failures = []
    clean = []
    for r, rows in groups.items():
        key = _key(rows[0])
        if key not in expected or any(_key(row) != key for row in rows.values()):
            raise ValueError("Different prompt or output length")
        tokens, state = expected[key]
        valid = True
        for i, row in rows.items():
            changed = sorted(k for k in state if state[k] != row["state"][k])
            diff = next(
                (
                    j
                    for j, (x, y) in enumerate(
                        zip(tokens, row["tokens"], strict=True), 1
                    )
                    if x != y
                ),
                None,
            )
            if changed or diff:
                valid = False
                failures.append(
                    dict(
                        round=r,
                        mode=trace["modes"][i],
                        ids=row["ids"],
                        first_token=diff,
                        changed=changed,
                    )
                )
        if valid:
            clean.append(rows)
    stats = []
    if clean:
        count = sum(len(rows[0]["tokens"]) - 1 for rows in clean)
        for i, mode in enumerate(trace["modes"]):
            seconds = [sum(rows[i]["seconds"][1:]) for rows in clean]
            if i == 0:
                base = seconds
            saved = [
                (x - y) * 1e6 / (len(rows[i]["tokens"]) - 1)
                for x, y, rows in zip(base, seconds, clean, strict=True)
            ]
            stats.append(
                dict(
                    mode=mode,
                    tokens_per_second=count / sum(seconds),
                    wins=sum(t > 0 for t in saved),
                    median_saved_us=median(saved),
                )
            )
    return dict(
        rounds=len(groups),
        clean_rounds=len(clean),
        failures=failures,
        clean_stats=stats,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = audit(
        json.loads(args.trace.read_text(encoding="utf8")),
        json.loads(args.reference.read_text(encoding="utf8")),
    )
    print(json.dumps(result, indent=2))
    if result["failures"]:
        raise SystemExit(1)
