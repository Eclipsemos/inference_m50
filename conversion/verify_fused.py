"""Compare serial, grouped and fused Qwen decoding on a single XH2 card."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from inference import xh2_runtime as rt
from .block import launch_groups
from .qwen35 import TextModel, load


def state_digests(model, *, captured=None):
    """Hash every byte of each persistent tensor, including unused KV positions."""
    hashes = {}
    for key in model.session.variants[0].plan["cache"]:
        value = model.session.state[key]
        if captured is None:
            buf = np.empty(value.info.size, np.uint8)
            value.buffer().copy_to_host(buf)
        else:
            buf = captured[key]
            if buf.dtype != np.uint8 or buf.shape != (value.info.size,):
                raise ValueError(f"Invalid cache snapshot for {key}")
        kind = key.rsplit(".", 1)[1]
        if kind == "history" and getattr(model, "ring_conv", False):
            # Compare the chronological three samples in the canonical channel order.
            slots = buf.view("u4").reshape(-1, 3, 4)
            buf = (
                np.roll(slots, -(model.position % 3), axis=1).transpose(0, 2, 1).copy()
            )
        hashes.setdefault(kind, sha256()).update(buf)
    return {k: h.hexdigest() for k, h in hashes.items()}


def check(path, device):
    programs = load(path)
    p = programs[0]
    model = TextModel(programs, device)
    pipe = model.session._bind(p)
    model.session.pipelines[0] = pipe
    model.forward(760)
    for size in (1, 8):
        model.group_size = size
        model.reset()
        times = []
        scores = sha256()
        for token in (760, 6511, 314, 9338, 369):
            start = perf_counter()
            y = model.forward(token)
            times.append(perf_counter() - start)
            if not np.isfinite(y).all():
                raise ValueError("Invalid logits")
            scores.update(y.tobytes())
        groups = list(launch_groups(pipe.modules, size))
        yield dict(
            program=path.name,
            device=device,
            group_size=size,
            steps=len(pipe.modules),
            te=sum(m.generated_te for m in pipe.modules),
            groups=len(groups),
            prefix_groups=len(list(launch_groups(pipe.modules[: -model.tail], size))),
            seconds=times,
            top=int(y.argmax()),
            logits=scores.hexdigest(),
            state=state_digests(model),
        )


def compare(paths, device):
    reference = None
    rows = []
    for path in paths:
        before = rt.free_bytes(device)
        for row in check(path, device):
            result = row["logits"], row["state"]
            if reference is None:
                reference = result
            if result != reference or row["top"] != 11751:
                raise ValueError(
                    f"Output or state mismatch in {path} with group {row['group_size']}"
                )
            rows.append(row)
            print(json.dumps(row), flush=True)
        if rt.free_bytes(device) != before:
            raise ValueError("Device memory changed")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("fused", type=Path)
    parser.add_argument("--device", default=0, type=int)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    records = compare([args.baseline, args.fused], args.device)
    with args.o.open("x") as f:
        for row in records:
            print(json.dumps(row), file=f)
