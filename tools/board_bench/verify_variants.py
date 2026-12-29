"""Check benchmark coverage and compare paired service runs."""

import argparse
import json
from pathlib import Path
from statistics import median


def check_row(row):
    if (
        row["devices"] != "01"
        or row["workers"] != 8
        or row["spin_ms"] != 0
        or row["rate"] != 200
        or set(row["devices_used"]) != {"0", "1"}
        or row["submitted"] + row["unsent"] != row["rate"] * row["seconds"]
        or row["submitted"] != row["completed"] + row["errors"] + row["timeouts"]
        or row["completed"] != sum(row["devices_used"].values())
        or not 0 <= row["within_33_ms"] <= row["completed"]
        or row["effective_rps"] != row["within_33_ms"] / row["seconds"]
    ):
        raise ValueError("Invalid or unmatched HTTP record")


def summarize(rows):
    expected = ["plain", "async", "async", "plain", "plain", "async"]
    if [r["mode"] for r in rows] != expected:
        raise ValueError("Incomplete paired runs")
    for r in rows:
        check_row(r)
        if r["seconds"] != 20:
            raise ValueError("Unexpected interval")
    groups = {key: [r for r in rows if r["mode"] == key] for key in ("plain", "async")}
    return {
        key: dict(
            effective_rps=median(r["effective_rps"] for r in group),
            p99_ms=median(r["p99_ms"] for r in group),
            completed=sum(r["completed"] for r in group),
            unsent=sum(r["unsent"] for r in group),
        )
        for key, group in groups.items()
    }


def verify(directory):
    def load(stem):
        return list(
            map(json.loads, (directory / (stem + ".jsonl")).read_bytes().splitlines())
        )

    reference = load("plain-full")[0]["ordered_sha256"]
    for stem in ["pick", "reduce", "async", "async-full", "both-full", "plain-full"]:
        check, run = load(stem)
        if (
            check["images"] != 512
            or check["mismatch"]
            or check["ordered_sha256"] != reference
        ):
            raise ValueError(f"Output mismatch for {stem}")
        check_row(run)
    for stem in ["base-long", "reduce-long", "plain-reverse", "async-reverse"]:
        (run,) = load(stem)
        check_row(run)
    return summarize(load("pairs"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    print(json.dumps(verify(p.parse_args().directory), indent=2))
