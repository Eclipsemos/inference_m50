"""Verify and summarize the archived M50 comparison with the standard library."""

import hashlib
import json
import math
from collections import Counter
from statistics import median

from inference.compare_30b import timing
from inference.retrieve_30b import cases
from .choices import LETTERS, digest, questions
from .summarize import base, interval


def workload():
    paths = [base.parent / "qwen30b-m35/cases.jsonl", base / "extended.jsonl"]
    return b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in paths)


def quality(name, model):
    raw = workload()
    path = base / f"board-{name}.jsonl"
    header, *rows = map(json.loads, path.read_bytes().splitlines())
    if (
        header
        != dict(
            model=model,
            cases_sha256=hashlib.sha256(raw).hexdigest(),
            case_count=36,
            limit=64,
            rounds=1,
            device=0,
        )
        or len(rows) != len(raw.splitlines())
        or len(rows) != 36
    ):
        raise ValueError("Unexpected scoring workload")
    scores = []
    for index, row in enumerate(rows):
        q = row["quality"]
        n = q["count"]
        if (
            row["case"] != index
            or not 0 <= q["hits"] <= n
            or n <= 0
            or not math.isclose(math.log(q["ppl"]), q["nll"] / n, abs_tol=1e-14)
        ):
            raise ValueError(f"Invalid score for case {index}")
        scores.append(dict(**q, tokens=n, ids=row["ids_sha256"]))
    return scores


def aggregate(rows):
    n = sum(r["tokens"] for r in rows)
    return dict(
        tokens=n,
        hits=sum(r["hits"] for r in rows),
        ppl=math.exp(sum(r["nll"] for r in rows) / n),
    )


def performance(passes):
    expected = [(n, answer) for n, answer, _ in cases()]
    runs = []
    rates = []
    retrieval = []
    for p in passes:
        if p["model"] != passes[0]["model"] or len(p["runs"]) != 5:
            raise ValueError("Mismatched model or run count")
        if [(r["prompt_n"], r["expected"]) for r in p["retrieval"]] != expected:
            raise ValueError("Unexpected retrieval cases")
        retrieval.extend(p["retrieval"])
        rates.append(median(timing(r)["decode_tokens_s"] for r in p["runs"]))
        runs.extend(p["runs"])
    metrics = [timing(r) for r in runs]
    speeds = [r["decode_tokens_s"] for r in metrics]
    devices = [p["device0"] for p in passes]
    samples = sum(d["samples"] for d in devices)
    return dict(
        decode_medians=rates,
        decode_tokens_s=median(speeds),
        decode_range=[min(speeds), max(speeds)],
        prefill_ms=median(r["prefill_ms"] for r in metrics),
        wall_ms=median(r["wall_ms"] for r in runs),
        unique_outputs=len({r["text_sha256"] for r in runs}),
        correct=sum(r["actual"] == r["expected"] for r in retrieval),
        retrieval_prefill_ms={
            n: median(r["prompt_ms"] for r in retrieval if r["prompt_n"] == n)
            for n in sorted({n for n, _ in expected})
        },
        samples=samples,
        power_w=sum(d["samples"] * d["mean_power_w"] for d in devices) / samples,
        additional_gib=max(d["before_mib"] - d["min_free_mib"] for d in devices) / 1024,
    )


def choices(name, model):
    items = list(questions())
    path = base / f"choices-{name}.jsonl"
    header, *rows = map(json.loads, path.read_bytes().splitlines())
    tokens = header["tokens"]
    if (
        header["model"] != model
        or header["questions_sha256"] != digest(items)
        or len(rows) != len(items)
        or len(tokens) != 4
        or len(set(tokens)) != 4
    ):
        raise ValueError("Unexpected choice workload")
    correct = []
    by_task = Counter()
    ties = 0
    for item, row in zip(items, rows):
        x = row["scores"]
        if len(x) != 4 or not all(math.isfinite(v) for v in x):
            raise ValueError("Invalid choice logits")
        ties += x.count(max(x)) > 1
        hit = LETTERS[x.index(max(x))] == item["key"]
        correct.append(hit)
        by_task[item["task"]] += hit
    stats = dict(
        correct=sum(correct),
        by_task=by_task,
        ties=ties,
        top_outside_choices=sum(r["top"] not in tokens for r in rows),
    )
    return stats, correct, (tokens, [r["prompt_sha256"] for r in rows])


def matched_quality():
    """Compare the three deployed packages on identical token IDs."""
    board = json.loads((base / "board.json").read_bytes())
    previous = json.loads((base.parent / "qwen30b-m50/summary.json").read_bytes())
    models = {name: board[name]["model"] for name in ("intel", "astra")}
    models["official"] = previous["official"]["model"]
    scores = {}
    answers = {}
    ids = {}
    result = {}
    for name, model in models.items():
        rows = scores[name] = quality(name, model)
        stats, answers[name], ids[name] = choices(name, model)
        result[name] = dict(
            choices=stats,
            short=aggregate(rows[:20]),
            extended=aggregate(rows[20:]),
            combined=aggregate(rows),
        )
    for left, right in (
        ("astra", "intel"),
        ("astra", "official"),
        ("intel", "official"),
    ):
        a, b = scores[left], scores[right]
        if [r["ids"] for r in a] != [r["ids"] for r in b]:
            raise ValueError("Tokenized cases differ")
        if ids[left] != ids[right]:
            raise ValueError("Tokenized choices differ")
        key = "choice_pairs" if right == "intel" else f"{left}_official_pairs"
        result[key] = Counter(
            "both" if x and y else left if x else right if y else "neither"
            for x, y in zip(answers[left], answers[right])
        )
        result[f"{left}_minus_{right}_95"] = {
            m: interval(a, b, m) for m in ("hits", "log_ppl")
        }
    return result


def report():
    result = matched_quality()
    board = json.loads((base / "board.json").read_bytes())
    for name in ("intel", "astra"):
        result[name]["server"] = performance([board[name], board[name + "2"]])
    return result


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
