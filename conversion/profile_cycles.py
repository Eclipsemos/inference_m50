"""Profile XH2 greedy decode in place using hart zero's cycle counter."""

import argparse
from collections import Counter
from functools import lru_cache, partial
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import numpy as np

from inference import xh2_runtime as rt
from .compare_m50 import PROMPTS
from .profile_groups import ProfilePlan
from .qwen35 import TextModel, load, parallel_attention
from .qwen35_greedy import Greedy
from .verify_fused import state_digests
from .verify_greedy import sample
from .xh2_link import _section


def costs(labels, cycles):
    """Measure between entries. Skipped bindings and the final exit have no stamp."""
    if not labels or len(labels) != len(cycles) or not cycles[0] or not cycles[-1]:
        raise ValueError("Incomplete trace")
    total = Counter()
    prev = 0
    for i, value in enumerate(cycles[1:], 1):
        if not value:
            continue
        delta = value - cycles[prev]
        if delta <= 0:
            raise ValueError("Non-monotonic cycle trace")
        kind, output = labels[prev]
        if output.startswith("logits"):
            kind = "vocab"
        elif kind in ("qwen35_te_pack", "m64_te_rows_2048", "qwen35_te_reduce"):
            if output.startswith("layers."):
                kind += "." + output.split(".")[2]
        total[kind] += delta
        prev = i
    return total


def profile(
    path,
    device,
    count,
    *,
    early_vp=False,
    ring_conv=False,
    scaled_rows=False,
    scaled_linear=False,
    paired_mlp=None,
    paired_qkv=None,
    combined=None,
):
    ids = PROMPTS[0]
    model = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=4,
        linked=True,
        history=True,
        split_rms=True,
        te_controls=True,
        batched_history=True,
        half_history=True,
        vp_history=True,
        vp_update=True,
        vp_attention=True,
        early_vp=early_vp,
        ring_conv=ring_conv,
        scaled_rows=scaled_rows,
        scaled_linear=scaled_linear,
        paired_mlp=paired_mlp,
        paired_qkv=paired_qkv,
        combined=combined,
        packed_inputs=True,
        overlap=True,
    )
    if not 3 <= count <= model.capacity - len(ids) + 1:
        raise ValueError("Expected at least three steps within model capacity")
    model.bind()
    original = sample(model, ids, count, True)
    greedy = Greedy(
        model.session,
        linker=partial(ProfilePlan, trace_cycles=True),
        dual=True,
        reuse=True,
        staged=True,
        indexed=True,
        stream_projections=True,
        stream_mlp=True,
        trim_mlp=True,
        alternate_reads=model.alternate_reads,
        overlap=True,
    )
    plan = greedy.linked
    name = lru_cache(None)(lambda blob: _section(blob)[0]["name"])
    steps = model.session.variants[0].steps
    labels = [(name(b), steps[j].outputs[0]) for j, b in enumerate(plan.blobs)]
    labels[-1] = (labels[-1][0], "token")
    model.reset()
    model.prefill(ids[:-1])
    token = ids[-1]
    out, times = [], []
    for expected in original["tokens"]:
        model.decode_inputs.upload(token, model.position)
        start = perf_counter_ns()
        token = greedy.run(model.position)
        elapsed = perf_counter_ns() - start
        if token != expected:
            raise RuntimeError(f"Trace changed token at {model.position}")
        model.position += 1
        out.append(token)
        cycles = []
        for part in plan.parts:
            ticks = np.empty(len(part.bindings), dtype="<u8")
            part.cycles.copy_to_host(ticks)
            cycles.extend(ticks.tolist())
        costs(labels, cycles)
        times.append(dict(cycles=cycles, ns=elapsed))
    state = state_digests(model)
    if state != original["state"]:
        raise RuntimeError("Trace changed persistent state")
    return dict(
        original=original,
        profile=dict(tokens=out, times=times, state=state),
        labels=labels,
        segments=[len(x.bindings) for x in plan.parts],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--paired-mlp", type=Path)
    parser.add_argument("--paired-qkv", type=Path)
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--early-vp", action="store_true")
    parser.add_argument("--ring-conv", action="store_true")
    parser.add_argument("--scaled-rows", action="store_true")
    parser.add_argument("--scaled-linear", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    before = rt.free_bytes(args.device)
    weights = {
        name: getattr(args, name)
        for name in ("paired_mlp", "paired_qkv", "combined")
        if getattr(args, name)
    }
    from .compare_m50 import sha

    data = profile(
        args.program,
        args.device,
        args.tokens,
        early_vp=args.early_vp,
        ring_conv=args.ring_conv,
        scaled_rows=args.scaled_rows,
        scaled_linear=args.scaled_linear,
        **weights,
    )
    data.update(
        early_vp=args.early_vp,
        ring_conv=args.ring_conv,
        scaled_rows=args.scaled_rows,
        scaled_linear=args.scaled_linear,
        program_sha256=sha(args.program),
    )
    if weights:
        data["weight_sha256"] = {name: sha(p) for name, p in weights.items()}
    after = rt.free_bytes(args.device)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(dict(free_before=before, free_after=after, **data)), file=f)
    rows = [costs(data["labels"], x["cycles"]) for x in data["profile"]["times"][2:]]
    total = median(sum(r.values()) for r in rows)
    for k, v in sorted(
        ((k, median(r[k] for r in rows)) for k in rows[0]), key=lambda p: -p[1]
    ):
        print(k, round(v), f"{100 * v / total:.2f}%")


if __name__ == "__main__":
    main()
