"""Measure XH2 synchronous device calls during one greedy decode on SatHex."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import os
import struct
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from inference import xh2_device as driver, xh2_runtime as rt
from .compare_m50 import PROMPTS
from .qwen35 import TextModel, load, parallel_attention


def _measure(step, position, launches, download_bytes):
    original = driver._io
    counts = Counter()
    elapsed = Counter()
    nodes = set()
    names = {
        driver._CREATE: "create",
        driver._EXECUTE: "execute",
        driver._DESTROY: "destroy",
        driver._LAUNCH: "launch",
        driver._COPY: "copy",
    }

    def timed(fd, op, payload):
        start = perf_counter_ns()
        result = original(fd, op, payload)
        duration = perf_counter_ns() - start
        name = names.get(op, "other")
        counts[name] += 1
        elapsed[name] += duration
        if op == driver._EXECUTE:
            nodes.add(os.readlink(f"/proc/self/fd/{fd}"))
        if op == driver._COPY:
            _, _, size, direction = struct.unpack("<QQQi4x", payload)
            counts[("upload_bytes", "download_bytes", "device_bytes")[direction]] += (
                size
            )
        return result

    with patch.object(driver, "_io", timed):
        cpu = process_time_ns()
        start = perf_counter_ns()
        output = step()
        wall = perf_counter_ns() - start
        cpu = process_time_ns() - cpu
    if (
        counts["execute"] != 1
        or counts["launch"] != launches
        or counts["download_bytes"] != download_bytes
        or len(nodes) != 1
    ):
        raise ValueError("Unexpected decode execution or transfer size")
    return dict(
        position=position,
        token=output,
        wall_ns=wall,
        cpu_ns=cpu,
        node=nodes.pop(),
        counts=counts,
        io_ns=elapsed,
    )


def trace(model, token):
    launches = (
        len(model.greedy.plan(model.position).launches) if model.batched_history else 1
    )
    return _measure(lambda: model.next_token(token), model.position, launches, 4)


def replay_gguf(path, device, source):
    """Feed the same input IDs and positions as the independent trace."""
    from inference.engine import QwenEngine
    from inference.houmo_gguf import HoumoGGUF
    from inference.sampling import greedy
    from .qwen35 import VOCAB

    prompt = source["ids"]
    runs = source["runs"]
    if source["device"] != device or prompt != PROMPTS[0] or len(runs) != 2:
        raise ValueError("Expected a matching two-round reference trace")
    inputs = []
    for run in runs:
        rows = run["samples"]
        if len(rows) != 63 or any(
            row["position"] != pos or row["node"] != f"/dev/xh2a_ipu{device}"
            for pos, row in enumerate(rows, len(prompt))
        ):
            raise ValueError("Invalid reference positions or device")
        ids = [run["first"], *(row["token"] for row in rows)]
        if any(type(i) is not int or not 0 <= i < VOCAB for i in ids):
            raise ValueError("Invalid reference token")
        inputs.append(ids)
    if inputs[0] != inputs[1]:
        raise ValueError("Non-repeatable reference trace")
    engine = QwenEngine(HoumoGGUF(path), device, mtp=False)
    frame = engine.decode_frame
    if frame is None or engine.context < len(prompt) + 63:
        raise ValueError("Expected the single-token 0.8B driver decoder")

    def generate():
        logits, _ = engine._prompt(prompt, False, None)
        first = greedy(logits)
        samples = []
        for pos, token in enumerate(inputs[0][:-1], len(prompt)):
            row = _measure(lambda: greedy(frame.step(token, pos)), pos, 1, VOCAB * 2)
            if row["node"] != f"/dev/xh2a_ipu{device}":
                raise ValueError("Wrong device")
            samples.append(dict(row, input=token))
        return dict(first=first, samples=samples)

    a, b = generate(), generate()
    if a["first"] != b["first"] or [r["token"] for r in a["samples"]] != [
        r["token"] for r in b["samples"]
    ]:
        raise ValueError("Non-repeatable GGUF decode")
    return dict(
        model=path.name, ids=prompt, device=device, runs=[a, b], teacher_forcing=True
    )


def run(
    path,
    device,
    *,
    batched_history=False,
    half_history=False,
    vp_history=False,
    vp_update=False,
    vp_attention=False,
    early_vp=False,
    ring_conv=False,
    row_head=False,
    paired_mlp=None,
    paired_qkv=None,
    combined=None,
):
    vp_update = vp_update or early_vp
    vp_attention = vp_attention or early_vp
    vp_history = vp_history or vp_update or vp_attention
    half_history = half_history or vp_history
    batched_history = batched_history or half_history
    m = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=4,
        linked=True,
        history=True,
        batched_history=batched_history,
        half_history=half_history,
        vp_history=vp_history,
        vp_update=vp_update,
        vp_attention=vp_attention,
        early_vp=early_vp,
        ring_conv=ring_conv,
        row_head=row_head,
        paired_mlp=paired_mlp,
        paired_qkv=paired_qkv,
        combined=combined,
        split_rms=True,
        te_controls=True,
    )
    m.bind()
    m.bind_greedy()
    prompt = PROMPTS[0]

    def generate():
        m.reset()
        m.prefill(prompt[:-1])
        token = m.next_token(prompt[-1])
        first = token
        samples = []
        for _ in range(63):
            row = trace(m, token)
            if row["node"] != f"/dev/xh2a_ipu{device}":
                raise ValueError("Wrong device")
            token = row["token"]
            samples.append(row)
        return dict(first=first, samples=samples)

    a = generate()
    b = generate()
    if a["first"] != b["first"] or [r["token"] for r in a["samples"]] != [
        r["token"] for r in b["samples"]
    ]:
        raise ValueError("Non-repeatable decode")
    return dict(
        model=path.name,
        ids=prompt,
        device=device,
        runs=[a, b],
        batched_history=batched_history,
        half_history=half_history,
        vp_history=vp_history,
        vp_update=vp_update,
        vp_attention=vp_attention,
        early_vp=early_vp,
        ring_conv=ring_conv,
        row_head=row_head,
        paired_mlp=paired_mlp.name if paired_mlp is not None else None,
        paired_qkv=paired_qkv.name if paired_qkv is not None else None,
        combined=combined.name if combined is not None else None,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--batched-history", action="store_true")
    p.add_argument(
        "--early-vp",
        action="store_true",
        help="Use early VP attention and history updates",
    )
    p.add_argument(
        "--ring-conv", action="store_true", help="Use the circular convolution history"
    )
    p.add_argument(
        "--vp-history",
        action="store_true",
        help="Experimental FP16 VP dots, implies half history",
    )
    p.add_argument(
        "--half-history",
        action="store_true",
        help="Store DeltaNet keys and updates in FP16 (implies batched history, changes results)",
    )
    p.add_argument(
        "--replay-trace",
        type=Path,
        help="Measure a GGUF with the token history from an independent .xh2 trace",
    )
    p.add_argument(
        "--vp-attention",
        action="store_true",
        help="Experimental FP16 VP grouped attention, implies VP history, capacity 256",
    )
    p.add_argument(
        "--vp-update",
        action="store_true",
        help="Use VP weighted histories with 256-row capacity",
    )
    p.add_argument(
        "--row-head", action="store_true", help="Use W8A16 for paired vocabulary shards"
    )
    p.add_argument(
        "--combined",
        type=Path,
        help="Experimental calibrated output and down projections, changes scores",
    )
    p.add_argument(
        "--paired-qkv",
        type=Path,
        help="Experimental calibrated QK and value/gate weights, changes scores",
    )
    p.add_argument(
        "--paired-mlp",
        type=Path,
        help="Experimental calibrated gate/up weights, changes scores",
    )
    args = p.parse_args()
    args.vp_history |= args.vp_update or args.vp_attention
    if args.replay_trace and (
        args.paired_mlp is not None
        or args.paired_qkv is not None
        or args.combined is not None
        or args.row_head
        or args.early_vp
        or args.ring_conv
        or args.vp_history
        or args.half_history
        or args.batched_history
    ):
        p.error(
            "History, vocabulary and MLP options only apply to independent packages"
        )
    before = rt.free_bytes(args.device)
    row = (
        replay_gguf(args.path, args.device, json.loads(args.replay_trace.read_text()))
        if args.replay_trace
        else run(
            args.path,
            args.device,
            batched_history=args.batched_history,
            half_history=args.half_history,
            vp_history=args.vp_history,
            vp_update=args.vp_update,
            vp_attention=args.vp_attention,
            early_vp=args.early_vp,
            ring_conv=args.ring_conv,
            row_head=args.row_head,
            paired_mlp=args.paired_mlp,
            paired_qkv=args.paired_qkv,
            combined=args.combined,
        )
    )
    from .compare_m50 import sha

    row["model_sha256"] = sha(args.path)
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(dict(row, free_before=before, free_after=after)), file=f)
