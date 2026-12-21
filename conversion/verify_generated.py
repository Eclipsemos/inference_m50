"""Run newly generated XH2 control-core code and compare to host arithmetic."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from conversion.build_generated import build
from inference import xh2_runtime as runtime
from inference.xh2_ops import inspect_operator
from inference.xh2_vector import compile_matmul, compile_vector, execute

SEED = 52
VECTORS = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "xor": np.bitwise_xor,
}
LENGTHS = (1, 3, 16, 257, 2047, 2048, 4095, 4096, 65536)
MATRICES = ((1, 1, 1), (2, 3, 5), (3, 7, 1), (1, 9, 4), (17, 31, 13), (64, 64, 64))


def cases():
    rng = np.random.default_rng(SEED)

    def values(shape):
        x = rng.integers(-(2**31), 2**31, size=shape, dtype=np.int32)
        x.flat[: min(5, x.size)] = [-(2**31), 2**31 - 1, -1, 0, 1][: x.size]
        return x

    unit = (1, 1, 1)
    for op in VECTORS:
        for n in LENGTHS:
            yield op, values(n), values(n)[::-1], unit
        for strides in ((2, 3, 4), (16, 1, 16)):
            yield op, values(67), values(67)[::-1], strides
    for m, k, n in MATRICES:
        yield "matmul", values((m, k)), values((n, k)).T, unit


def reference(op, a, b):
    if op == "matmul":
        # Compute with unbounded Python integers before reducing modulo 2**32.
        wide = a.astype(object) @ b.astype(object)
        return (wide & 0xFFFFFFFF).astype("<u4").view("<i4")
    return VECTORS[op](a, b)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def record(op, a, b, strides, y):
    if op == "matmul":
        image = compile_matmul(a.shape[0], a.shape[1], b.shape[1])
    else:
        image = compile_vector(op, a.size, strides=strides)
    return dict(
        op=op,
        inputs=[list(a.shape), list(b.shape)],
        strides=list(strides),
        code_bytes=len(image),
        code_sha256=digest(image),
        elements=y.size,
        output_sha256=digest(y.tobytes()),
    )


def packaged(index, op, a, b, strides, expected_code):
    dims = (a.shape[0], a.shape[1], b.shape[1]) if op == "matmul" else (a.size,)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "generated.hmm"
        data = build(op, *dims, strides=strides)
        path.write_bytes(data)
        if inspect_operator(path)["upload_sha256"] != expected_code:
            raise ValueError("Generated HMM and direct code differ")
        module = runtime.load(path, runtime.Option(index))
        module.set_input("a", a)
        module.set_input("b", b)
        module.run(sync=True)
        return module.get_output("y").numpy(), digest(data)


def verify(device):
    free = device.free_bytes()
    results = []
    for op, a, b, strides in cases():
        got = execute(device, op, a, b, strides=strides)
        target = reference(op, a, b)
        if got.dtype != target.dtype or not np.array_equal(got, target):
            raise ValueError(f"Wrong {op} result for {a.shape}, {b.shape}, {strides}")
        row = record(op, a, b, strides, got)
        via_hmm, row["hmm_sha256"] = packaged(
            device.device, op, a, b, strides, row["code_sha256"]
        )
        if via_hmm.dtype != target.dtype or not np.array_equal(via_hmm, target):
            raise ValueError(
                f"Wrong packaged {op} result for {a.shape}, {b.shape}, {strides}"
            )
        results.append(row)
    return dict(
        device=device.device,
        seed=SEED,
        paths=["direct", "hmm0"],
        free_before=free,
        free_after=device.free_bytes(),
        cases=len(results),
        elements=sum(r["elements"] for r in results),
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(runtime.DevManager([args.device]).device), separators=(",", ":")
        )
    )
