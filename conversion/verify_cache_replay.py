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


def _changes(now, baseline, length):
    if now is baseline:
        return {}
    return {
        key: locate(key, offsets, length)
        for key in now
        if (offsets := np.flatnonzero(now[key] != baseline[key])).size
    }


def replay(model, reference, rounds, *, check_prefill=False):
    ids, expected = reference["ids"], reference["tokens"]
    length = len(ids) + len(expected) - 1
    if not ids or not expected or rounds < 1 or length > model.capacity:
        raise ValueError("Invalid reference length or rounds")
    inputs = [ids[-1], *expected[:-1]]
    records = []
    baseline = None
    pending = None
    prefix = None
    for j in range(rounds):
        model.reset()
        model.prefill(ids[:-1])
        extra = {}
        if check_prefill and len(ids) > 1:
            # No historical prefill digest is required. Compare with round 0
            # to catch drift, without assuming the first prefill was correct.
            before = snapshot(model)
            if prefix is None:
                prefix = before
            extra["prefill_state"] = state_digests(model, captured=before)
            extra["prefill_changes_vs_first"] = _changes(before, prefix, len(ids) - 1)
            del before
        begin = perf_counter()
        tokens = [model.next_token(t) for t in inputs]
        elapsed = perf_counter() - begin
        now = snapshot(model)
        state = state_digests(model, captured=now)
        match = state == reference["state"]
        if baseline is None and match:
            baseline = now
            if pending is not None:
                records[0]["changes"] = _changes(pending, baseline, length)
                pending = None
        elif j == 0:
            # Retain at most one failed snapshot until a verified one arrives.
            pending = now
        changes = None if baseline is None else _changes(now, baseline, length)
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
                **extra,
            )
        )
    return dict(ids=ids, records=records)


def select_reference(trace, pair):
    """Select a paired run or a consistent control from a randomized short test."""
    if "pairs" in trace:
        entries = [p["original"] for p in trace["pairs"]]
    else:
        from .compare_decode_rounds import audit

        # A board trace can include invalid candidates or intermittent cache drift.
        # Refuse any inconsistent reference, including disagreement across rounds.
        audit(trace, trace)
        entries = [r for r in trace["results"] if r["variant"] == 0]
    if not 0 <= pair < len(entries):
        raise ValueError("Pair index out of range")
    return entries[pair]


def failed(result):
    return any(
        r["diff"] or not r["match"] or r.get("prefill_changes_vs_first")
        for r in result["records"]
    )


def benchmark(path, device, reference, rounds, *, check_prefill=False):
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
    return replay(model, reference, rounds, check_prefill=check_prefill)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument(
        "reference", type=Path, help="One paired or randomized board JSON record"
    )
    parser.add_argument(
        "--pair", type=int, default=1, help="Zero-based index of the original run"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument(
        "--check-prefill",
        action="store_true",
        help="Also compare each nonempty prefix cache with round zero before decoding",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    try:
        reference = select_reference(
            json.loads(args.reference.read_text(encoding="utf8")), args.pair
        )
    except ValueError as exc:
        parser.error(str(exc))
    result = benchmark(
        args.program,
        args.device,
        reference,
        args.rounds,
        check_prefill=args.check_prefill,
    )
    result.update(
        program=sha(args.program),
        reference=sha(args.reference),
        pair=args.pair,
        device=args.device,
    )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f)
    if failed(result):
        raise SystemExit("Replay differed from the reference or the first prefill")
