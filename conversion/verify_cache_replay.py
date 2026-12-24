"""Repeat a fixed 0.8B input history without swapping code on the M50."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .cache_diff import locate
from .compare_m50 import sha
from .qwen35 import TextModel, load, parallel_attention
from .verify_decode_plans import _read
from .verify_fused import state_digests


def snapshot(model):
    return {
        key: _read(model.session.state[key].buffer())
        for key in model.session.variants[0].plan["cache"]
    }


def replay(model, reference, rounds):
    ids, expected = reference["ids"], reference["tokens"]
    length = len(ids) + len(expected) - 1
    if not ids or not expected or rounds < 1 or length > model.capacity:
        raise ValueError("Invalid reference length or rounds")
    inputs = [ids[-1], *expected[:-1]]
    records = []
    baseline = None
    for j in range(rounds):
        model.reset()
        model.prefill(ids[:-1])
        begin = perf_counter()
        tokens = [model.next_token(t) for t in inputs]
        elapsed = perf_counter() - begin
        now = snapshot(model)
        state = state_digests(model)
        match = state == reference["state"]
        if baseline is None and match:
            baseline = now
        # Never use a failed first round as the known-good cache.
        changes = (
            None
            if baseline is None
            else {
                key: locate(key, offsets, length)
                for key in now
                if (offsets := np.flatnonzero(now[key] != baseline[key])).size
            }
        )
        diff = [
            i
            for i, (a, b) in enumerate(zip(tokens, expected, strict=True), 1)
            if a != b
        ]
        print(j, round(elapsed, 3), diff, match, flush=True)
        records.append(
            dict(
                index=j,
                seconds=elapsed,
                tokens=tokens,
                state=state,
                diff=diff,
                changes=changes,
                match=match,
            )
        )
    return dict(ids=ids, records=records)


def benchmark(path, device, reference, rounds):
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
        packed_inputs=True,
        overlap=True,
        early_vp=True,
        ring_conv=True,
        scaled_linear=True,
    )
    if model.capacity != 256:
        raise ValueError("Expected a 256-slot program")
    model.bind()
    model.bind_greedy()
    return replay(model, reference, rounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument(
        "reference", type=Path, help="One JSON record from verify_decode_plans"
    )
    parser.add_argument(
        "--pair", type=int, default=1, help="Zero-based index of the original run"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    pairs = json.loads(args.reference.read_text(encoding="utf8"))["pairs"]
    if not 0 <= args.pair < len(pairs):
        parser.error("Pair index out of range")
    result = benchmark(
        args.program, args.device, pairs[args.pair]["original"], args.rounds
    )
    result.update(
        program=sha(args.program),
        reference=sha(args.reference),
        pair=args.pair,
        device=args.device,
    )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f)
    if any(r["diff"] or not r["match"] for r in result["records"]):
        raise SystemExit("Replay differed from the reference")
