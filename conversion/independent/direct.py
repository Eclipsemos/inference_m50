"""Check tokens, cache usage and timing in the archived Astra M50 tests."""

import hashlib
import json
from statistics import median

from .summarize import base


def read(name):
    return [json.loads(line) for line in (base / name).read_bytes().splitlines()]


def summary():
    rows = read("direct.jsonl")
    short = [row for row in rows if "round" in row]
    if (
        len(rows) != 40
        or len(short) != 30
        or len({r["sha256"] for r in short}) != 1
        or not all(r["match"] for r in rows)
        or any((r["n"], r["out"], r["cached"]) != (29, 256, 0) for r in short)
    ):
        raise ValueError("Unexpected short workload or different output")
    result = {}
    for mode, first_cpu in [
        ("stock", 0),
        ("fast", 0),
        ("direct", 0),
        ("fast", 4),
        ("direct", 4),
    ]:
        group = [
            r
            for r in short
            if r["mode"] == mode and r["cpus"] == list(range(first_cpu, 8))
        ]
        if [r["round"] for r in group] != list(range(6)):
            raise ValueError("Missing rounds")
        result[f"{mode} {first_cpu}-7"] = {
            key: median(r[key] for r in group[1:])
            for key in ("tps", "ttft_ms", "total_ms")
        }
    for n in (995, 3947, 15323):
        pair = [r for r in rows if r["n"] == n]
        if (
            [r["mode"] for r in pair] != ["stock", "direct"]
            or len({r["sha256"] for r in pair}) != 1
            or any(r["cached"] or r["answer"] != "785143" for r in pair)
        ):
            raise ValueError("Retrieval mismatch")
    sampled = [r for r in rows if r.get("sampled")]
    if (
        [r["cached"] for r in sampled] != [0, 29, 29, 29]
        or [r["mode"] for r in sampled] != ["stock", "direct", "direct", "stock"]
        or len({r["sha256"] for r in sampled}) != 1
    ):
        raise ValueError("Sampled generation or cache mismatch")
    vendor = json.loads((base / "board.json").read_bytes())["astra"]["runs"][0][
        "text_sha256"
    ]
    texts = json.loads((base / "direct-text.json").read_bytes())
    if hashlib.sha256(texts["vendor"].encode()).hexdigest() != vendor:
        raise ValueError("Vendor reference changed")
    expected = hashlib.sha256(texts["project"].encode()).hexdigest()
    for mode in ("fast", "direct"):
        http = read(mode + "-http.jsonl")
        if [r["round"] for r in http] != list(range(5)) or any(
            r["mode"] != mode
            or r["stream"] != (r["round"] == 4)
            or r["sha256"] != expected
            or r["usage"]["prompt_tokens"] != 29
            or r["usage"]["completion_tokens"] != 256
            or r["usage"]["prompt_tokens_details"]["cached_tokens"]
            for r in http
        ):
            raise ValueError("HTTP workload mismatch")
        result[mode + " HTTP"] = dict(
            wall_ms=median(r["wall_ms"] for r in http[1:4]),
            stream_ms=http[-1]["wall_ms"],
        )
    return result


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
