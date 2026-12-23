"""Diagnostic timings for independent XH2 greedy decode, including launch overhead."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from inference import xh2_runtime as rt
from .compare_m50 import PROMPTS
from .qwen35 import TextModel, load, parallel_attention
from .qwen35_greedy import Greedy
from .qwen35_kernels import Kernel, parallel, tensor
from .verify_fused import state_digests
from .xh2_link import Linked, Segmented, find_pairs, _section


class ProfilePlan(Segmented):
    """Retain the final greedy graph, including the substituted vocabulary kernels."""

    def __init__(self, blobs, modules, **options):
        super().__init__(blobs, modules, **options)
        self.blobs = blobs
        self.modules = modules
        self.options = options

    def groups(self, steps):
        pairs = find_pairs(self.blobs, self.modules, staged=True)
        name = lru_cache(None)(lambda blob: _section(blob)[0]["name"])
        base = 0
        for part in self.parts:
            streams = {**part.streams, **dict.fromkeys(part.pair_streams, 4)}
            for group in ranges(base, len(part.bindings), streams, pairs):
                label = name(self.blobs[group.start])
                if label in ("m64_te_rows_2048", "qwen35_te_pack"):
                    output = steps[group.start].outputs[0].split(".")
                    layer = output[1] if output[0] == "layers" else "vocab"
                    label = ("pack." if label == "qwen35_te_pack" else "te.") + layer
                yield (
                    label,
                    Linked(self.blobs[group], self.modules[group], **self.options),
                )
            base += len(part.bindings)
        if base != len(self.blobs):
            raise ValueError("Incomplete greedy plan")


def ranges(base, count, streams, pairs):
    """Stream offsets are local to a segment, while pair indices are global."""
    i = 0
    while i < count:
        width = streams.get(i, 2 if base + i in pairs else 1)
        if not 1 <= width <= count - i:
            raise ValueError("Invalid projection group")
        yield slice(base + i, base + i + width)
        i += width


def timing(part):
    part.check()
    start = perf_counter_ns()
    part.device.submit_prepared([part.launch])
    return perf_counter_ns() - start


def generate(model, parts=(), empty=None):
    model.reset()
    ids = PROMPTS[0]
    model.prefill(ids[:-1])
    token = ids[-1]
    out, times = [], []
    for i in range(20):
        pos = model.position
        if parts and i >= 8:
            model.decode_inputs.upload(token, pos)
            costs = [timing(part) for _, part in parts]
            token = int(model.greedy.last.get_output("token").numpy()[0])
            if not 0 <= token < 248320:
                raise RuntimeError("Invalid split greedy output")
            model.position += 1
            times.append(
                dict(pos=pos, costs=costs, empty=[timing(empty) for _ in range(20)])
            )
        else:
            start = perf_counter_ns()
            token = model.next_token(token)
            if i >= 8:
                times.append(perf_counter_ns() - start)
        out.append(token)
    return dict(tokens=out, state=state_digests(model), times=times)


def profile(path: Path, device: int):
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
    )
    model.bind()
    model.greedy = Greedy(
        model.session,
        linker=ProfilePlan,
        dual=True,
        reuse=True,
        staged=True,
        indexed=True,
        stream_projections=True,
        stream_mlp=True,
        trim_mlp=True,
    )
    plan = model.greedy.linked
    noop = parallel(Kernel([tensor("x", (1,))], [tensor("y", (1,))]), "qwen35_sum")
    dummy = rt.load_bytes(noop, model.session.option)
    empty = Linked([noop], [dummy], **plan.options)
    for _ in range(5):
        timing(empty)
    parts = list(plan.groups(model.session.variants[0].steps))
    original = generate(model)
    split = generate(model, parts, empty)
    for key in ("tokens", "state"):
        if original[key] != split[key]:
            raise RuntimeError(f"Split plan changed {key}")
    return dict(original=original, split=split, labels=[label for label, _ in parts])


def estimates(data):
    """Noisy diagnostic only. Do not clamp negative estimates or infer speedups."""
    samples = data["split"]["times"]
    baseline = median(x for step in samples for x in step["empty"])
    costs = defaultdict(float)
    for i, label in enumerate(data["labels"]):
        costs[label] += median(step["costs"][i] for step in samples) - baseline
    return baseline, dict(costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    data = profile(args.program, args.device)
    with args.output.open("x", encoding="utf-8") as f:
        print(json.dumps(data), file=f)
    baseline, costs = estimates(data)
    print("whole step ns", median(data["original"]["times"]))
    print("empty ns", baseline, "estimated total ns", sum(costs.values()))
    for label, cost in sorted(costs.items(), key=lambda item: -item[1]):
        print(label, round(cost / 1e6, 3), "ms")


if __name__ == "__main__":
    main()
