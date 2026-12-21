"""Compare all vocabulary scores from a compiled Qwen text tower against CPU."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .qwen35 import TextModel, VOCAB, load, parallel_attention
from .block import launch_groups
from inference import xh2_runtime as rt


def compare(model, source, *, teacher_forcing=False):
    with np.load(source, allow_pickle=False) as ref:
        ids = ref["ids"].tolist()
        expected = ref["generated"].tolist()
        logits = ref["logits"]
    model.reset()
    if (
        not ids
        or not expected
        or logits.shape != (len(expected), VOCAB)
        or not np.isfinite(logits).all()
        or logits.argmax(axis=1).tolist() != expected
    ):
        raise ValueError("Invalid reference dimensions")
    start = perf_counter()
    model.prefill(ids[:-1])
    prompt_time = perf_counter() - start
    token = ids[-1]
    results = []
    for target, want in zip(logits, expected, strict=True):
        start = perf_counter()
        scores = model.forward(token)
        elapsed = perf_counter() - start
        if scores.shape != (VOCAB,) or not np.isfinite(scores).all():
            raise ValueError("Invalid device scores")
        token = int(scores.argmax())
        scores = scores.astype(np.float64)
        target = target.astype(np.float64)
        err = scores - target
        denom = np.linalg.norm(scores) * np.linalg.norm(target)
        if not denom:
            raise ValueError("Cannot compare zero logits")
        results.append(
            dict(
                token=token,
                expected=want,
                seconds=elapsed,
                peak=float(np.abs(err).max()),
                rmse=float(np.sqrt(np.mean(err**2))),
                cosine=float(np.clip(np.dot(scores, target) / denom, -1, 1)),
            )
        )
        print(results[-1], flush=True)
        if teacher_forcing:
            # Compare each candidate on exactly the CPU history, even after a miss.
            token = want
            continue
        if (
            token != want
            or results[-1]["cosine"] < 0.9999
            or results[-1]["rmse"] > 0.03
        ):
            raise ValueError("Model differs from reference")
    return dict(
        ids=ids, prefix_seconds=prompt_time, logits_per_step=VOCAB, results=results
    )


def run(
    path,
    device,
    refs,
    group_size=None,
    chunk_size=1,
    parallel=False,
    *,
    teacher_forcing=False,
):
    programs = load(path)
    if parallel:
        programs = parallel_attention(programs)
    model = TextModel(programs, device, group_size=group_size, chunk_size=chunk_size)
    start = perf_counter()
    model.bind()
    bind_seconds = perf_counter() - start
    p = programs[0].plan
    mods = model.session.pipelines[0].modules
    return dict(
        device=device,
        parallel_attention=parallel,
        chunk_size=chunk_size,
        bind_seconds=bind_seconds,
        chunk_groups=len(model.chunk.groups) if model.chunk else 0,
        group_size=model.group_size,
        groups=len(list(launch_groups(mods, model.group_size))),
        prefix_groups=len(list(launch_groups(mods[: -model.tail], model.group_size))),
        capacity=model.capacity,
        steps=p["steps"],
        cache_bytes=p["cache_bytes"],
        constant_bytes=p["constant_bytes"],
        arena_bytes=p["arena_bytes"],
        samples=[compare(model, ref, teacher_forcing=teacher_forcing) for ref in refs],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("refs", type=Path, nargs="+")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--group-size", type=int)
    parser.add_argument("--parallel-attention", action="store_true")
    parser.add_argument(
        "--teacher-forcing",
        action="store_true",
        help="Report errors on CPU histories without certifying the model",
    )
    parser.add_argument("--chunk-size", type=int, choices=[1, 4, 8, 16], default=1)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    row = run(
        args.model,
        args.device,
        args.refs,
        args.group_size,
        args.chunk_size,
        args.parallel_attention,
        teacher_forcing=args.teacher_forcing,
    )
    if args.teacher_forcing:
        rows = [s for a in row["samples"] for s in a["results"]]
        row.update(
            model=args.model.name,
            package_bytes=args.model.stat().st_size,
            teacher_forcing=True,
            matches=sum(s["token"] == s["expected"] for s in rows),
            within_tolerance=all(
                s["token"] == s["expected"]
                and s["cosine"] >= 0.9999
                and s["rmse"] <= 0.03
                for s in rows
            ),
        )
    row.update(free_before=before, free_after=rt.free_bytes(args.device))
    if row["free_before"] != row["free_after"]:
        raise ValueError("Device memory changed")
    with args.output.open("x") as f:
        print(json.dumps(row), file=f)
