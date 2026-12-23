"""Check device greedy selection against CPU and full-vocabulary forward()."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from inference import xh2_runtime as rt
from .compare_m50 import PROMPTS
from .qwen35 import TextModel, load, parallel_attention
from .qwen35_greedy import top, select
from .qwen35_wide import join
from .verify_history import guarded
from .verify_te import check_guards
from .verify_fused import state_digests
from .verify_qwen35 import compare
from .xh2_link import Linked


def kernels(device, sizes, start, *, paired=False, row=False):
    from .qwen35_head import paired_join

    from .qwen35_row import expand

    option = rt.Option(device)
    blobs = [
        expand() if row else paired_join() if paired else join(sizes),
        top(sizes, start, paired=paired, row=row),
        select(1),
    ]
    base, m, s = [rt.load_bytes(blob, option) for blob in blobs]
    guards = [g for mod in [base, m, s] for g in guarded(mod)]
    s.set_dev_input(
        "best", rt.Tensor(s.inputs["best"], m.get_dev_output("best").buffer())
    )
    pair = Linked(blobs[1:], [m, s])
    rng = np.random.default_rng(120)
    cases = {}
    for mode in (
        "random",
        "negative",
        "equal",
        "zeros",
        "tie",
        "nan",
        "-inf",
        "inf",
        "last",
    ):
        for i, (name, info) in enumerate(m.inputs.items()):
            x = rng.normal(size=info.shape).astype(np.float16)
            if mode == "negative":
                x = -np.abs(x)
            if mode == "equal":
                x.fill(-1)
            if mode == "zeros":
                x.fill(0)
            if mode == "tie":
                x.fill(0)
                if i == 0:
                    x[0, 0, -1] = 1
                    if row:
                        x[0, 0, 512] = 1
                if i == 1:
                    x[0, 0, 0] = 1
            if mode in ("nan", "-inf", "inf") and i == 0:
                x[0, 0, 45] = float(mode)
            if mode == "last" and i == len(m.inputs) - 1:
                x[0, 2 if paired else 0, -1] = 1000
            for mod in [base, m]:
                mod.set_input(name, x)
        rt.run_group([base], prepared=True)
        y = base.get_output("out").numpy()
        want = int(y.argmax()) + start if np.isfinite(y).all() else -1
        pair.run()
        got = int(s.get_output("token").numpy()[0])
        if want != got:
            raise ValueError(f"{mode} expected {want}, got {got}")
        cases[mode] = got
    check_guards(guards)
    return cases


def sample(m, ids, n, greedy):
    m.reset()
    token = ids[-1]
    times = []
    tokens = []
    start = perf_counter()
    m.prefill(ids[:-1])
    for _ in range(n):
        if greedy:
            token = m.next_token(token)
        else:
            y = m.forward(token)
            if not np.isfinite(y).all():
                raise ValueError("Invalid scores")
            token = int(y.argmax())
        times.append(perf_counter() - start)
        tokens.append(token)
        start = perf_counter()
    return dict(ids=ids, tokens=tokens, seconds=times, state=state_digests(m))


def run(path, device, refs, history, *, split_rms=False):
    checks = [kernels(device, (2048,) * 8, 0), kernels(device, (2048, 512), 245760)]
    from .qwen35_head import paired_join

    programs = parallel_attention(load(path))
    if any(s.data == paired_join() for s in programs[0].steps):
        checks.append(kernels(device, (2048,) * 8, 131072, paired=True))
    m = TextModel(
        programs,
        device,
        chunk_size=4,
        linked=True,
        history=history,
        split_rms=split_rms,
    )
    m.bind()
    before = rt.free_bytes(device)
    m.bind_greedy()
    extra = before - rt.free_bytes(device)
    for i in [0, 1]:
        sample(m, PROMPTS[0], 2, i)
    pairs = []
    for r in range(2):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                values[i] = sample(m, ids, 6, i)
            if any(values[0][key] != values[1][key] for key in ("tokens", "state")):
                raise ValueError("Greedy mismatch")
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    reference = []
    for ref in refs:
        row = compare(m, ref)
        m.reset()
        row["greedy"] = list(
            m.generate(row["ids"], len(row["results"]), device_greedy=True)
        )
        if row["greedy"] != [x["expected"] for x in row["results"]]:
            raise ValueError("CPU mismatch")
        reference.append(row)
    return dict(
        device=device,
        history=history,
        split_rms=split_rms,
        name=path.name,
        extra_bytes=extra,
        kernels=checks,
        pairs=pairs,
        n=6,
        reference=reference,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--split-rms", action="store_true")
    p.add_argument("--history", action="store_true")
    p.add_argument("--refs", type=Path, nargs="+", required=True)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    row = run(
        args.model, args.device, args.refs, args.history, split_rms=args.split_rms
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(dict(row, free_before=before, free_after=after)), file=f)
