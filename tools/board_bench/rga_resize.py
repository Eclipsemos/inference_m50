"""Compare CPU and RGA using the same predecoded camera-format frames."""

from contextlib import ExitStack
import ctypes as c
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np


def prepare(path, width, height, library, stack):
    image = cv2.imread(str(path))
    rgb = cv2.resize(image, (width, height))
    data = cv2.cvtColor(rgb, cv2.COLOR_BGR2YUV_I420).ravel()
    y = data[: width * height].reshape(height, width)
    uv = (
        data[width * height :]
        .reshape(2, height // 2, width // 2)
        .transpose(1, 2, 0)
        .copy()
    )
    frame = np.concatenate([y.ravel(), uv.ravel()])
    rh = height * 640 // width
    start = (640 - rh) // 2
    ref = np.empty(640 * 960, np.uint8)
    out = np.empty_like(ref)
    yc = ref[: 640 * 640].reshape(640, 640)[start : start + rh]
    uvc = ref[640 * 640 :].reshape(320, 320, 2)[start // 2 : (start + rh) // 2]

    def pad(x):
        x[: 640 * 640].fill(114)
        x[640 * 640 :].fill(128)

    def cpu():
        pad(ref)
        if width == 640:
            np.copyto(yc, y)
            np.copyto(uvc, uv)
        else:
            cv2.resize(y, (640, rh), dst=yc, interpolation=cv2.INTER_LINEAR)
            cv2.resize(uv, (320, rh // 2), dst=uvc, interpolation=cv2.INTER_LINEAR)

    def register(array):
        handle = library.acquire(array.ctypes.data, array.nbytes)
        if not handle:
            raise RuntimeError("RGA import failed")
        stack.callback(library.drop, handle)
        return handle

    source, target = register(frame), register(out)

    def hardware(cached=False):
        pad(out)
        if library.scale_nv12(
            frame.ctypes.data,
            out.ctypes.data,
            width,
            height,
            rh,
            source if cached else 0,
            target if cached else 0,
        ):
            raise RuntimeError("RGA failed")

    cpu()
    hardware()
    raw = out.copy()
    hardware(True)
    np.testing.assert_array_equal(raw, out)
    diff = cv2.absdiff(ref, out)
    if diff.mean() > 15 or (width == 640 and diff.max() != 0):
        raise ValueError(f"Invalid RGA output: {diff.mean()} {diff.max()}")
    return cpu, hardware, lambda: hardware(True), float(diff.mean()), int(diff.max())


if __name__ == "__main__":
    import sys

    cv2.setNumThreads(1)
    library = c.CDLL("./scale.so")
    library.acquire.argtypes = [c.c_void_p, c.c_int]
    library.acquire.restype = c.c_uint
    library.drop.argtypes = [c.c_uint]
    library.drop.restype = None
    resize = library.scale_nv12
    resize.argtypes = [
        c.c_void_p,
        c.c_void_p,
        c.c_int,
        c.c_int,
        c.c_int,
        c.c_uint,
        c.c_uint,
    ]
    resize.restype = c.c_int
    files = sorted(Path(sys.argv[1]).glob("*.jpg"))[:16]
    if len(files) != 16:
        raise ValueError("Need 16 sample photos")
    for w, h in [(640, 480), (1280, 720), (1920, 1080)]:
        with ExitStack() as stack:
            pairs = [prepare(f, w, h, library, stack) for f in files]
            for r in range(3):
                times = [[], [], []]
                for i in range(160):
                    pair = pairs[i % 16]
                    for offset in range(3):
                        j = (r + i + offset) % 3
                        t = perf_counter_ns()
                        pair[j]()
                        times[j].append((perf_counter_ns() - t) / 1e6)
                print(
                    json.dumps(
                        dict(
                            width=w,
                            height=h,
                            round=r,
                            frames=len(times[0]),
                            p50_ms=np.median(times, axis=1).tolist(),
                            p99_ms=np.percentile(times, 99, axis=1).tolist(),
                            mae=float(np.mean([p[3] for p in pairs])),
                            max_error=max(p[4] for p in pairs),
                        )
                    ),
                    flush=True,
                )
