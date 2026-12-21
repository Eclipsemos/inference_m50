"""Compare an existing trusted MatMul graph against an independent Walsh transform."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .verify_upload import readback
from inference import xh2_runtime
from inference.hmm_executable import inspect_file
from inference.xh2_ops import inspect_operator


def inputs(n):
    """Sylvester Hadamard matrix times signed values, exact in FP16 for n<=2048."""
    if not 1 <= n <= 2048 or n & (n - 1):
        raise ValueError("Expected a power of two up to 2048")
    a = np.ones((1, 1), dtype=np.int8)
    b = np.random.default_rng(51).choice(np.array([-1, 1], dtype=np.int8), size=(n, n))
    y = b.astype(np.int16)
    step = 1
    while step < n:
        a = np.block([[a, a], [a, -a]])
        pair = y.reshape(-1, 2, step, n)
        left = pair[:, 0].copy()
        pair[:, 0] = left + pair[:, 1]
        pair[:, 1] = left - pair[:, 1]
        step *= 2
    return tuple(t.astype(np.float16)[None] for t in (a, b, y))


def verify(path, device):
    stats = inspect_operator(path)
    if stats["name"] != "matmul_2048":
        raise ValueError("Expected the trusted matmul_2048 sample")
    image = inspect_file(path, hashes=True)[path.name]
    manager = xh2_runtime.WeightManager(xh2_runtime.DevManager([device]))
    opts = xh2_runtime.Option(manager)
    opts.set_model_offset(image["layout"]["file_offset"], image["layout"]["bytes"])
    module = xh2_runtime.load(path, opts)
    before = readback(module, image["elf"])
    a, b, expected = inputs(2048)
    module.set_input("a", a)
    module.set_input("b", b)
    module.run(sync=True)
    got = module.get_output("y").numpy()
    if before != stats["upload_sha256"] or before != readback(module, image["elf"]):
        raise ValueError("Device code differs from analyzed image")
    if not np.array_equal(got, expected):
        raise ValueError(
            f"Hadamard product differs, max error {np.max(np.abs(got - expected))}"
        )
    return dict(
        file=path.name,
        device=device,
        upload_sha256=before,
        groups=stats["groups"],
        elements=expected.size,
        seed=51,
        result_sha256=hashlib.sha256(got.astype("<f2").tobytes()).hexdigest(),
        max_error=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(verify(args.path, args.device)))
