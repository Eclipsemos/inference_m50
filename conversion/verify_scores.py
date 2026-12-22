"""Compare striped attention with the original on the entire KV capacity."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json
from time import perf_counter_ns
import numpy as np
from inference import xh2_runtime as rt
from .qwen35_attention import decode_attention
from .qwen35_scores import scores, values
from .verify_history import guarded
from .verify_te import check_guards, digest
from .xh2_link import Linked


def run(device):
    cap = 256
    opt = rt.Option(device)
    data = [decode_attention(cap), scores(cap), values(cap)]
    a, b, c = [rt.load_bytes(x, opt) for x in data]
    guards = [g for m in (a, b, c) for g in guarded(m)]
    c.set_dev_input("scores", b.get_dev_output("scores"))
    seq = [Linked(data[:1], [a]), Linked(data[1:], [b, c])]
    rng = np.random.default_rng(128)
    rows = []
    k, v = rng.standard_normal((2, cap, 2, 256), dtype=np.float32)
    for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 30, 31, 32, 63, 127, 255):
        q = rng.standard_normal((1, 8, 256), dtype=np.float32)
        for m in (a, b, c):
            for name, x in dict(
                q=q, k=k[i : i + 1], v=v[i : i + 1], position=np.array([i], np.int32)
            ).items():
                if name in m.inputs:
                    m.set_input(name, x)
            for name, x in (("keys", k), ("values", v)):
                if name in m.outputs:
                    initial = x.copy()
                    initial[i:] = 0
                    m.get_dev_output(name).buffer().copy_from_host(initial)
        times = [[], []]
        for r in range(6):
            for j in (r % 2, 1 - r % 2):
                t = perf_counter_ns()
                seq[j].run()
                times[j].append(perf_counter_ns() - t)
            y = a.get_output("y").numpy()
            np.testing.assert_array_equal(
                y.view("u4"), c.get_output("y").numpy().view("u4"), err_msg=str(i)
            )
        for m, name in ((b, "keys"), (c, "values")):
            np.testing.assert_array_equal(
                a.get_output(name).numpy().view("u4"),
                m.get_output(name).numpy().view("u4"),
            )
        rows.append(
            dict(
                length=i + 1,
                median_ns=[median(t[1:]) for t in times],
                output=digest(y.tobytes()),
            )
        )
    for pos in (-1, cap):
        for m in (b, c):
            m.set_input("position", np.array([pos], np.int32))
        seq[1].run()
        for m, name in ((b, "keys"), (c, "values"), (c, "y")):
            np.testing.assert_array_equal(
                a.get_output(name).numpy().view("u4"),
                m.get_output(name).numpy().view("u4"),
            )
    check_guards(guards)
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    rows = run(args.device)
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    free_before=before,
                    free_after=after,
                    results=rows,
                )
            ),
            file=f,
        )
