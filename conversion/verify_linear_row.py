"""Compare synthetic W4A16, W8A16 and W16A16 probes with CPU and a project W8 projection."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from inference import xh2_runtime as rt
from inference.hmm_executable import inspect_file
from .build_linear_row import K, N, LARGE, pack, sample
from .prepack_te import pack_weight, direct_weight
from .qwen35_layout import format_weight, product
from .qwen35_te import pack as activation, split_weights
from .qwen35_wide import tile, join
from .verify_history import guarded, check_guards
from .xh2_link import Linked
from .trace_decode import _measure


def verify_layout(path, bits, cols=N):
    graph = inspect_file(path, full=True)[path.name]["execution"]
    w, s = sample(bits, cols)
    data = path.read_bytes()
    if (
        graph["name"] != f"row_w{bits}"
        or graph["core_num"] != 2
        or graph["workspace"]["size"]
    ):
        raise ValueError("Expected a dual-core row probe")
    for item, expected in zip(graph["weights"], pack(w, s, bits=bits), strict=True):
        start = item["file_offset"]
        if (
            item["size"] != len(expected)
            or data[start : start + len(expected)] != expected
        ):
            raise ValueError(f"Unexpected weight segment {item['label']}")
    return np.ldexp(w.astype("f"), s).reshape(K, cols), dict(
        sha256=sha256(data).hexdigest(),
        segments=[item["size"] for item in graph["weights"]],
    )


def project(w, opt, guards):
    # Both shapes use the exact W8 values. BF16 carries the source to split_weights.
    cols = w.shape[1]
    count = cols // N
    first = activation(K, 0, chunk=1, sparse_write=True, wide=True)
    mm = product(N, resident=True, strided=True, burst=True)
    last = tile(N, 1) if count == 1 else join((N,) * count)
    data = [first, *([mm] * count), last]
    mods = [rt.load_bytes(d, opt) for d in data]
    for mod in mods:
        guards.extend(guarded(mod))
    a, *products, y = mods
    a.get_dev_output("te_padded").set_zero()
    for i, b in enumerate(products):
        raw = w[:, i * N : (i + 1) * N].T.copy().view("<i2").reshape(N, K, 2)
        if raw[:, :, 0].any():
            raise ValueError("Expected BF16-exact weights")
        b.set_dev_input("a", a.get_dev_output("te_padded"))
        b.set_input(
            "b",
            format_weight(
                direct_weight(pack_weight(split_weights(raw[:, :, 1])), N), N
            ),
        )
        y.set_dev_input(f"y{i}", b.get_dev_output("y"))
    plan = Linked(
        data, mods, reuse=True, staged=True, indexed=True, stream_projections=True
    )
    if plan.streams != ({1: count} if count > 1 else {}):
        raise ValueError("Unexpected stream layout")
    return mods, plan


def compare(y, ref):
    if y.shape != ref.shape or not np.isfinite(y).all() or not np.isfinite(ref).all():
        raise ValueError("Invalid projection output")
    delta = y.astype("d") - ref
    err = float(np.linalg.norm(delta) / max(np.linalg.norm(ref), 1e-30))
    if err > 0.002:
        raise ValueError(f"Relative L2 error {err}")
    return dict(
        relative_l2=err,
        max_error=float(np.max(abs(delta))),
        exact_fp16=int((y.astype("f2") == ref.astype("f2")).sum()),
    )


def measure(root, device, *, large=False, native=False, w4=False, w16=False):
    if w16 and (w4 or large):
        raise ValueError("W16 requires the 2048-column W8 and W16 probes")
    cols = LARGE if large else N
    widths = (4,) if w4 else (8,) if large else (8, 16)
    index = 1 if w16 else 0
    bits = widths[index]
    native = native or w4 or w16
    paths = [root / f"row_w{b}.hmm" for b in widths]
    weights, metadata = zip(
        *(verify_layout(p, b, cols) for p, b in zip(paths, widths, strict=True))
    )
    trace = None
    if native:
        from .trace_linear_row import verify

        trace = verify(paths[index], cols, bits=bits)
    opt = rt.Option(device)
    direct = [rt.load(p, opt) for p in paths]
    labels = [f"w{n}" for n in widths]
    if native:
        from .xh2_row import product as native_product

        if w4:
            direct.append(rt.load_bytes(native_product(cols), opt))
            labels.append("native_w8")
            weights = (*weights, weights[0])
        direct.append(rt.load_bytes(native_product(cols, bits=bits), opt))
        weights = (*weights, weights[index])
        labels.append(f"native_w{bits}")
    guards = [g for m in direct for g in guarded(m)]
    if native:
        w, s = sample(bits, cols)
        direct[-1].set_input(
            "w", np.frombuffer(b"".join(pack(w, s, bits=bits)), dtype="i1").copy()
        )
        if w4:
            # Represent exactly the same values in both physical formats.
            direct[-2].set_input(
                "w", np.frombuffer(b"".join(pack(w << 4, s - 4)), dtype="i1").copy()
            )
    mods, plan = project(weights[0], opt, guards)
    a, y = mods[0], mods[-1]
    inputs = [0, 16, 25, 63, 538, 1023, None]
    results = []
    labels.append("project_w8")
    for i in inputs:
        x = np.zeros((1, 1, K), "f2")
        if i is None:
            x[:] = np.random.default_rng(174).normal(size=x.shape)
        else:
            x[0, 0, i] = 1
        for m in direct:
            m.set_input("x", x)
            m.get_dev_output("y").set_zero()
            m.run(sync=True)
        a.set_input("x", x.reshape(1, K).astype("f"))
        y.get_dev_output("out").set_zero()
        plan.run()
        outputs = [m.get_output("y").numpy().ravel().copy() for m in direct] + [
            y.get_output("out").numpy().ravel().copy()
        ]
        if native:
            np.testing.assert_array_equal(
                outputs[index].view("u2"), outputs[-2].view("u2")
            )
        if w4:
            np.testing.assert_array_equal(outputs[0].view("u2"), outputs[1].view("u2"))
        scores = {}
        for key, arr, w in zip(labels, outputs, (*weights, weights[0]), strict=True):
            ref = x.ravel().astype("d") @ w.astype("d")
            scores[key] = compare(arr, ref)
        # Only the W4/W8 fixture weights are FP16-exact. W16 can round
        # differently from FP64 -> FP16. Require identical device outputs
        # above, and bound the one-hot error by one adjacent FP16 value.
        if i is not None and w16:
            expected = weights[index][i].astype("f2")
            got = outputs[index]
            if np.any(got < np.nextafter(expected, np.float16(-np.inf))) or np.any(
                got > np.nextafter(expected, np.float16(np.inf))
            ):
                raise ValueError("W16 one-hot error exceeds one FP16 step")
        if i is not None and any(
            scores[k]["exact_fp16"] != cols for k in (labels[0], "project_w8")
        ):
            raise ValueError("One-hot projection mismatch")
        results.append(dict(index=i, **scores))
    timings = []
    for count in (1, 8, 16) if large else (1, 16, 64):
        runs = [[] for _ in labels]
        execute = [[] for _ in labels]
        launches = [[m._bound_launch(8_000_000 // count)] * count for m in direct] + [
            [plan.launch] * count
        ]
        for r in range(18):
            for i in range(len(labels)):
                j = (r + i) % len(labels)

                def submit(batch=launches[j]):
                    a.device.submit_prepared(batch)

                timed = _measure(submit, r, count, 0)
                if timed["node"] != f"/dev/xh2a_ipu{device}":
                    raise ValueError("Unexpected M50 device")
                runs[j].append(timed["wall_ns"])
                execute[j].append(timed["io_ns"]["execute"])
        timings.append(
            dict(
                count=count,
                ns=dict(zip(labels, runs, strict=True)),
                execute_ns=dict(zip(labels, execute, strict=True)),
                execute_us={
                    k: median(t[3:]) / count / 1000
                    for k, t in zip(labels, execute, strict=True)
                },
                median_us={
                    k: median(t[3:]) / count / 1000
                    for k, t in zip(labels, runs, strict=True)
                },
            )
        )
        for mod, key, expected in zip(
            [*direct, y], ["y"] * len(direct) + ["out"], outputs, strict=True
        ):
            np.testing.assert_array_equal(mod.get_output(key).numpy().ravel(), expected)
    if native:
        # Exercise linked relocation with distinct outputs and the indexed dispatch.
        data = native_product(cols, bits=bits)
        other = rt.load_bytes(data, opt)
        guards.extend(guarded(other))
        other.set_dev_input("w", direct[-1].get_dev_input("w"))
        other.set_input("x", -x)
        direct[-1].get_dev_output("y").set_zero()
        other.get_dev_output("y").set_zero()
        pair = Linked([data, data], [direct[-1], other], indexed=True)
        pair.run()
        np.testing.assert_array_equal(
            direct[-1].get_output("y").numpy().ravel().view("u2"),
            outputs[index].view("u2"),
        )
        direct[index].set_input("x", -x)
        direct[index].run(sync=True)
        np.testing.assert_array_equal(
            other.get_output("y").numpy().view("u2"),
            direct[index].get_output("y").numpy().view("u2"),
        )
    check_guards(guards)
    return dict(
        trace=trace,
        columns=cols,
        bitwise_native=native,
        metadata=metadata,
        results=results,
        timings=timings,
        guards=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--native",
        action="store_true",
        help="Also check the independently generated single-row W8 projection",
    )
    parser.add_argument(
        "--w4",
        action="store_true",
        help="Compare packed W4 with the same values stored as W8",
    )
    parser.add_argument(
        "--w16",
        action="store_true",
        help="Check the generated single-row 2048-column W16 projection against its W16 probe",
    )
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    before = rt.free_bytes(args.device)
    report = measure(
        args.directory,
        args.device,
        large=args.large,
        native=args.native,
        w4=args.w4,
        w16=args.w16,
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(device=args.device, free_before=before, free_after=after, **report)
            ),
            file=f,
        )
    print(report["results"][-1])
    for timing in report["timings"]:
        print(timing["count"], timing["median_us"], timing["execute_us"])
