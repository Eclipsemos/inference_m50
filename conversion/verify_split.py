"""Verify one sequence across two layer partitions against CPU logits."""

import argparse
import json
from pathlib import Path
from inference import xh2_runtime as rt
from .qwen35 import load, parallel_attention
from .qwen35_split import SplitModel
from .verify_qwen35 import compare


def free(devices):
    return [rt.free_bytes(d) for d in devices]


def run(path, devices, boundary, refs):
    model = SplitModel(parallel_attention(load(path)), devices, boundary)
    samples = [compare(model, r) for r in refs]
    return dict(
        model=path.name,
        devices=devices,
        boundary=boundary,
        free_loaded=free(devices),
        parts=[
            {k: p.plan[k] for k in ("cache_bytes", "constant_bytes", "steps")}
            for p in model.parts
        ],
        samples=samples,
        transfers=model.timings,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("refs", nargs="+", type=Path)
    p.add_argument("--devices", type=int, nargs=2, default=[0, 1])
    p.add_argument("--boundary", type=int, default=12)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = free(args.devices)
    row = run(args.model, args.devices, args.boundary, args.refs)
    row.update(free_before=before, free_after=free(args.devices))
    if before != row["free_after"]:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
