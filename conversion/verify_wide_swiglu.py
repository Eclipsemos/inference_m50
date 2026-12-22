"""Compare scalar and four-column SwiGLU on identical device inputs."""

from argparse import ArgumentParser
from pathlib import Path
import json
from inference import xh2_runtime as rt
import numpy as np
from time import perf_counter_ns as now
from .verify_history import guarded, check_guards
from .qwen35_swiglu import swiglu
from .xh2_link import Linked
from statistics import median


def measure(chunk, row, device, *, interleaved=False, gate=None):
    rng = np.random.default_rng(132)
    if gate:
        from .pointwise import gate4, build_pointwise

        data = [build_pointwise(gate, (1, 2048), threaded=True), gate4(gate)]
    else:
        data = [
            swiglu(
                3584,
                chunk=chunk,
                row=row,
                wide=interleaved or i,
                interleaved=interleaved and i,
            )
            for i in (False, True)
        ]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    repeat = 4 if interleaved or gate else 16
    seq = [Linked([d] * repeat, [m] * repeat) for d, m in zip(data, mods)]
    for name, t in mods[0].inputs.items():
        x = rng.normal(size=t.shape).astype("f" if gate else "f2")
        x[..., ::31] = 0
        x[..., 1::31] = -0.0
        x[..., 2::31] = 90.0
        x[..., 3::31] = -90.0
        if gate:
            x[..., 4::31] = 2.0**-24
            x[..., 5::31] = -(2.0**-24)
        for m in mods:
            m.set_input(name, x)
    times = [[], []]
    for r in range(10):
        for j in ((r % 2), 1 - r % 2):
            a = now()
            try:
                seq[j].run()
            except TimeoutError as exc:
                raise TimeoutError(
                    f"chunk={chunk}, row={row}, gate={gate}, variant={j}, round={r}"
                ) from exc
            times[j].append((now() - a) / (repeat * 1e3))
        a, b = [m.get_output("y" if gate else "ff").numpy() for m in mods]
        np.testing.assert_equal(np.isfinite(a).all(), True)
        np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
    check_guards(guards)
    return dict(
        name=gate or "ff",
        repeat=repeat,
        chunk=chunk,
        row=row,
        median_us=[median(t[2:]) for t in times],
        bitwise=True,
        guards=True,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--interleaved", action="store_true")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    measurements = [
        measure(k, i, args.device, interleaved=args.interleaved)
        for k in (1, 4, 8, 16)
        for i in sorted({0, k // 2, k - 1})
    ]
    if args.interleaved:
        from .verify_schedule import compare_conv

        measurements.extend(
            measure(1, 0, args.device, gate=gate) for gate in ("swiglu", "sigmoid_mul")
        )
        measurements.append(compare_conv(args.device, interleaved=True))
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
                    tests=measurements,
                )
            ),
            file=f,
        )
