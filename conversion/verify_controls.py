"""Check DeltaNet control fusion, then compare greedy generation with BF16 controls."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from inference import xh2_runtime as rt
from .compare_m50 import PROMPTS
from .qwen35 import TextModel, load, parallel_attention, split_ab
from .qwen35_controls import controls
from .pointwise import build_pointwise
from .qwen35_kernels import decay
from .qwen35_te import reduce_tile
from .verify_history import guarded, check_guards
from .verify_qwen35 import compare
from .verify_greedy import sample


def check(device, chunk, row):
    rng = np.random.default_rng(134)
    modules = [
        rt.load_bytes(d, rt.Option(device))
        for d in (
            reduce_tile(32, 1, chunk=chunk, row=row),
            split_ab(),
            build_pointwise("sigmoid", (1, 16)),
            decay(),
            controls(chunk=chunk, row=row),
        )
    ]
    guards = [g for m in modules for g in guarded(m)]
    reduce, split, sig, dec, fused = modules
    for scale in (0, 1, 10, 100):
        for k, t in fused.inputs.items():
            x = rng.normal(size=t.shape)
            if k == "parts":
                x *= scale
            if k == "rate":
                x = -np.abs(x)
            x = x.astype(t.dtype)
            fused.set_input(k, x)
            if k == "parts":
                reduce.set_input("y0", x)
            else:
                dec.set_input("neg_rate" if k == "rate" else k, x)
        rt.run_group([reduce])
        split.set_input("x", reduce.get_output("out").numpy())
        rt.run_group([split])
        sig.set_input("x", split.get_output("b").numpy())
        dec.set_input("a", split.get_output("a").numpy())
        for m in (sig, dec, fused):
            rt.run_group([m])
        for m, key in ((sig, "beta"), (dec, "decay")):
            a = m.get_output("y").numpy()
            b = fused.get_output(key).numpy()
            np.testing.assert_equal(np.isfinite(b).all(), True)
            np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
    check_guards(guards)
    return dict(chunk=chunk, row=row, bitwise=True, guards=True)


def run(path, device, refs, n):
    programs = parallel_attention(load(path))
    models = []
    specs = []
    for flag in (False, True):
        before = rt.free_bytes(device)
        m = TextModel(
            programs,
            device,
            chunk_size=4,
            linked=True,
            history=True,
            split_rms=True,
            te_controls=flag,
        )
        m.bind()
        m.bind_greedy()
        plan = m.session.variants[0].plan
        specs.append(
            dict(
                te_controls=flag,
                steps=plan["steps"],
                constant_bytes=plan["constant_bytes"],
                resident=before - rt.free_bytes(device),
            )
        )
        models.append(m)
        sample(m, PROMPTS[0], 2, True)
    reference = [compare(models[1], ref) for ref in refs]
    pairs = []
    previous = {}
    for r in range(2):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                v = values[i] = sample(models[i], ids, n, True)
                digest = v["tokens"], v["state"]
                if previous.setdefault((i, j), digest) != digest:
                    raise ValueError("Nondeterministic response or cache")
            if values[0]["tokens"] != values[1]["tokens"]:
                raise ValueError("Greedy output changed")
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    return dict(specs=specs, n=n, rounds=2, reference=reference, pairs=pairs)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--refs", type=Path, nargs="+")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("-o", type=Path, required=True)
    a = p.parse_args()
    if bool(a.model) != bool(a.refs) or a.tokens < 2:
        p.error("Supply model and references together and request at least two tokens")
    before = rt.free_bytes(a.device)
    data = (
        run(a.model, a.device, a.refs, a.tokens)
        if a.model
        else dict(
            tests=[
                check(a.device, k, i)
                for k in (1, 4, 8, 16)
                for i in sorted({0, k // 2, k - 1})
            ]
        )
    )
    after = rt.free_bytes(a.device)
    if before != after:
        raise ValueError("Device memory changed")
    with a.o.open("x") as f:
        print(
            json.dumps(
                dict(data, device=a.device, free_before=before, free_after=after)
            ),
            file=f,
        )
