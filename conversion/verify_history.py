"""Validate short-context delta histories against dense state and CPU logits."""

from argparse import ArgumentParser
from pathlib import Path
import json
from inference import xh2_runtime as rt
import numpy as np
from .qwen35_history import history
from .qwen35 import load, parallel_attention, TextModel
from .compare_schedule import sample
from .compare_m50 import PROMPTS
from .verify_qwen35 import compare
from .verify_te import check_guards, FILL, PAD
from .qwen35_kernels import recurrent
from time import perf_counter_ns as now


def guarded(m):
    guards = []
    for out, infos in [(0, m.inputs), (1, m.outputs)]:
        for n, info in infos.items():
            b = m.device.allocate(info.size + 2 * PAD)
            b.copy_from_host(np.full(b.size, FILL, np.uint8))
            guards.append(b)
            (m.set_dev_output if out else m.set_dev_input)(
                n, rt.Tensor(info, b.slice(PAD, info.size))
            )
    return guards


def validate(device):
    cap = 64
    mods = [
        rt.load_bytes(b, rt.Option(device))
        for b in (recurrent(unroll=8, block=4, paired=True), history(cap))
    ]
    guards = [g for m in mods for g in guarded(m)]
    for m in mods:
        m.get_dev_output("delta_state").set_zero()
    rng = np.random.default_rng(118)
    rows = []
    for i in range(cap):
        for name, t in mods[0].inputs.items():
            x = rng.normal(size=t.shape).astype("f")
            if name in ("q", "k"):
                x /= np.linalg.norm(x, axis=1, keepdims=True)
            if name == "decay":
                x[:] = rng.uniform(0.93, 1, x.shape)
                x[0] = 1
                if i == 17:
                    x[1] = 0
            if name == "beta":
                x[:] = rng.uniform(0, 1, x.shape)
            for m in mods:
                m.set_input(name, x)
        mods[1].set_input("position", np.array([i], np.int32))
        elapsed = []
        for m in mods:
            a = now()
            rt.run_group([m], prepared=True)
            elapsed.append((now() - a) / 1e6)
        ref, y = [m.get_output("y").numpy() for m in mods]
        np.testing.assert_allclose(y, ref, atol=1e-6, rtol=0)
        rows.append(
            dict(
                position=i,
                dense_ms=elapsed[0],
                history_ms=elapsed[1],
                peak=float(np.abs(y - ref).max()),
            )
        )
    state = mods[0].get_output("delta_state").numpy().reshape(16, 128, 128)
    cache = mods[1].get_output("delta_state").numpy()
    expanded = np.zeros_like(state)
    for row in cache.transpose(1, 0, 2):
        expanded *= row[:, 256, None, None]
        expanded += row[:, 128:256, None] * row[:, None, :128]
    np.testing.assert_allclose(state, expanded, atol=3e-6, rtol=0)
    for pos in (-1, cap):
        mods[1].set_input("position", np.array([pos], np.int32))
        rt.run_group([mods[1]], prepared=True)
        np.testing.assert_array_equal(cache, mods[1].get_output("delta_state").numpy())
    check_guards(guards)
    return dict(
        device=device,
        rows=rows,
        state_peak=float(np.abs(state - expanded).max()),
        guards=True,
    )


def run(path, device, refs):
    programs = parallel_attention(load(path))
    models = []
    specs = []
    for enabled in (False, True):
        before = rt.free_bytes(device)
        m = TextModel(
            programs,
            device,
            chunk_size=4,
            linked=True,
            history=enabled,
            link_prefill=False,
        )
        m.bind()
        models.append(m)
        specs.append(
            dict(
                name=path.name,
                history=enabled,
                resident=before - rt.free_bytes(device),
                cache_bytes=m.session.variants[0].plan["cache_bytes"],
            )
        )
        sample(m, PROMPTS[0], 2)
    reference = [compare(models[1], ref) for ref in refs]
    pairs = []
    previous = {}
    for r in range(2):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                v = values[i] = sample(models[i], ids, 6)
                summary = (v["tokens"], v["logits"], v["state"])
                if previous.setdefault((i, j), summary) != summary:
                    raise ValueError("Non-deterministic model")
            if values[0]["tokens"] != values[1]["tokens"]:
                raise ValueError("Greedy output changed")
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    return dict(
        device=device,
        chunk=4,
        rounds=2,
        n=6,
        specs=specs,
        pairs=pairs,
        reference=reference,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--refs", nargs="+", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    if bool(args.model) != bool(args.refs):
        p.error("Supply model and CPU references together")
    before = rt.free_bytes(args.device)
    data = (
        run(args.model, args.device, args.refs) if args.model else validate(args.device)
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(dict(data, free_before=before, free_after=after)), file=f)
