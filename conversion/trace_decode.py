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


def trace(model, token):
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

    position = model.position
    with patch.object(driver, "_io", timed):
        cpu = process_time_ns()
        start = perf_counter_ns()
        output = model.next_token(token)
        wall = perf_counter_ns() - start
        cpu = process_time_ns() - cpu
    if (
        counts["execute"] != 1
        or counts["launch"]
        != (len(model.greedy.linked.launches) if model.batched_history else 1)
        or counts["download_bytes"] != 4
        or len(nodes) != 1
    ):
        raise ValueError("Expected one execution group and one token")
    return dict(
        position=position,
        token=output,
        wall_ns=wall,
        cpu_ns=cpu,
        node=nodes.pop(),
        counts=counts,
        io_ns=elapsed,
    )


def run(path, device, *, batched_history=False, half_history=False):
    batched_history = batched_history or half_history
    m = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=4,
        linked=True,
        history=True,
        batched_history=batched_history,
        half_history=half_history,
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
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--batched-history", action="store_true")
    p.add_argument(
        "--half-history",
        action="store_true",
        help="Store DeltaNet keys and updates in FP16 (implies batched history, changes results)",
    )
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    row = run(
        args.path,
        args.device,
        batched_history=args.batched_history,
        half_history=args.half_history,
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(dict(row, free_before=before, free_after=after)), file=f)
