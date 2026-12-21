"""Time synchronous Qwen projection, head and remaining launches on one card."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from inference import xh2_runtime as rt
from .qwen35 import TextModel, load

# Include layout conversion, partial results and joins in each projection.
PROJECTIONS = {"qkv", "gate", "ab", "q_pair", "k", "v", "attn", "ff_gate", "up", "down"}


def group(step):
    name = step.outputs[0].split(".")
    if name[0] == "logits":
        return "head"
    if len(name) >= 3 and name[2] in PROJECTIONS:
        # The linear-attention split emits three outputs, not a projection.
        return "projection" if len(step.outputs) == 1 else "other"
    return "other"


class Timed:
    def __init__(self, mod, label, times):
        self.mod = mod
        self.label = label
        self.times = times

    def run(self, *, sync):
        start = perf_counter()
        self.mod.run(sync=sync)
        self.times[self.label] += perf_counter() - start


def profile(path, device):
    programs = load(path)
    p = programs[0]
    # Separate submissions are necessary for per-kernel timing.
    model = TextModel(programs, device, group_size=1)
    pipe = model.session._bind(p)
    model.session.pipelines[0] = pipe
    times = Counter()
    modules = pipe.modules
    te = Counter(
        group(s) for s, m in zip(p.steps, modules, strict=True) if m.generated_te
    )
    pipe.modules = [
        Timed(m, group(s), times) for s, m in zip(p.steps, modules, strict=True)
    ]
    # English prefix, then three complete forwards; all modules warm on first call.
    model.forward(760)
    model.forward(6511, logits=False)
    records = []
    for token in (314, 9338, 369):
        times.clear()
        start = perf_counter()
        scores = model.forward(token)
        total = perf_counter() - start
        records.append(
            dict(token=token, top=int(scores.argmax()), total=total, **times)
        )
    return dict(
        model=path.name, device=device, steps=len(modules), te=dict(te), seconds=records
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("programs", nargs="+", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.o.open("x") as f:
        for path in args.programs:
            before = rt.free_bytes(args.device)
            row = profile(path, args.device)
            if before != rt.free_bytes(args.device):
                raise ValueError("Device memory changed")
            print(json.dumps(row), file=f, flush=True)
