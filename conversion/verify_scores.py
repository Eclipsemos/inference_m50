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


def run(device, *, grouped=False, tiled=False):
    cap = 256
    opt = rt.Option(device)
    if tiled:
        grouped = True
        data = [scores(cap, grouped=True, tiled=False), values(cap, grouped=True)]
    else:
        data = [scores(cap), values(cap)] if grouped else [decode_attention(cap)]
    data.extend(
        [scores(cap, grouped=grouped, tiled=tiled), values(cap, grouped=grouped)]
    )
    modules = [rt.load_bytes(x, opt) for x in data]
    a, b, c = modules[-3:]
    ref = modules[0]
    guards = [g for m in modules for g in guarded(m)]
    if grouped:
        a.set_dev_input("scores", ref.get_dev_output("scores"))
    c.set_dev_input("scores", b.get_dev_output("scores"))
    repeat = 6 if grouped else 1
    seq = [
        Linked(data[s] * repeat, modules[s] * repeat)
        for s in (slice(None, -2), slice(-2, None))
    ]
    rng = np.random.default_rng(128)
    rows = []
    k, v = rng.standard_normal((2, cap, 2, 256), dtype=np.float32)
    selected = (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 30, 31, 32, 63, 127, 255)
    for i in range(cap) if grouped else selected:
        q = rng.standard_normal((1, 8, 256), dtype=np.float32)
        for m in modules:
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
        for r in range(6 if i in selected else 1):
            for j in (r % 2, 1 - r % 2):
                t = perf_counter_ns()
                seq[j].run()
                times[j].append((perf_counter_ns() - t) // repeat)
            if grouped:
                # Later scores are scratch.
                expected = ref.get_output("scores").numpy()[:, : i + 1]
                actual = b.get_output("scores").numpy()[:, : i + 1]
                np.testing.assert_array_equal(expected.view("u4"), actual.view("u4"))
            y = a.get_output("y").numpy()
            np.testing.assert_array_equal(
                y.view("u4"), c.get_output("y").numpy().view("u4"), err_msg=str(i)
            )
        for m, name in ((b, "keys"), (c, "values")):
            np.testing.assert_array_equal(
                (ref if name == "keys" else a).get_output(name).numpy().view("u4"),
                m.get_output(name).numpy().view("u4"),
            )
        if i not in selected:
            continue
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
                (ref if name == "keys" else a).get_output(name).numpy().view("u4"),
                m.get_output(name).numpy().view("u4"),
            )
    check_guards(guards)
    return rows


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--grouped", action="store_true")
    p.add_argument(
        "--tiled",
        action="store_true",
        help="Compare grouped attention with and without shared K reads",
    )
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    args.grouped |= args.tiled
    rows = run(args.device, grouped=args.grouped, tiled=args.tiled)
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
                    grouped=args.grouped,
                    tiled=args.tiled,
                    lengths_checked=256 if args.grouped else len(rows),
                    repeat=6 if args.grouped else 1,
                    results=rows,
                )
            ),
            file=f,
        )
