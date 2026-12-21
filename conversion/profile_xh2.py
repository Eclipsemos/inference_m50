"""Profile one compiled Qwen graph with serial and production group sizes."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from inference import xh2_runtime as rt
from .block import launch_groups
from .qwen35 import TextModel, load


def label(step, mod):
    name = step.outputs[0]
    if mod.generated_te:
        return "head_te" if name.startswith("logits.") else "tower_te"
    if "te_padded" in mod.outputs:
        return "pack"
    if any(".te" in x for x in step.inputs):
        return "reduce"
    if name.endswith(".context"):
        return "attention"
    if name.endswith(".delta"):
        return "recurrent"
    return "other"


def timed(model, pipe, groups, token):
    start = perf_counter_ns()
    for name, (mod, arg) in pipe.feeds.items():
        mod.set_input(arg, model._feeds(token, model.position)[name])
    t = perf_counter_ns()
    feed = t - start
    times = Counter()
    for kind, group in groups:
        a = perf_counter_ns()
        rt.run_group(group)
        times[kind] += perf_counter_ns() - a
    b = perf_counter_ns()
    y = pipe.read("logits")[0]
    end = perf_counter_ns()
    model.position += 1
    return dict(
        token=token,
        top=int(y.argmax()),
        sha256=sha256(y).hexdigest(),
        total=end - start,
        feed=feed,
        read=end - b,
        groups=dict(times),
    )


def run(path, device):
    programs = load(path)
    model = TextModel(programs, device)
    model.bind()
    p = programs[0]
    pipe = model.session.pipelines[0]
    labels = {m: label(s, m) for s, m in zip(p.steps, pipe.modules, strict=True)}
    model.forward(760)
    rows = []
    for limit in (1, 8):
        groups = []
        for group in launch_groups(pipe.modules, limit):
            kinds = {labels[m] for m in group}
            groups.append((next(iter(kinds)) if len(kinds) == 1 else "mixed", group))
        model.reset()
        model.forward(760, logits=False)
        model.forward(6511, logits=False)
        samples = [timed(model, pipe, groups, t) for t in (314, 9338, 369)]
        if samples[-1]["top"] != 11751:
            raise ValueError("Unexpected continuation")
        rows.append(dict(limit=limit, submissions=len(groups), samples=samples))
    if [s["sha256"] for s in rows[0]["samples"]] != [
        s["sha256"] for s in rows[1]["samples"]
    ]:
        raise ValueError("Grouping changed output")
    return dict(
        device=device,
        model=path.name,
        counts=dict(Counter(labels.values())),
        constant_bytes=p.plan["constant_bytes"],
        runs=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    row = run(args.model, args.device)
    row.update(free_before=before, free_after=rt.free_bytes(args.device))
    if before != row["free_after"]:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
