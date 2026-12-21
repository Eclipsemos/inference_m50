"""Shared SatHex kernel checks. Compare every element and guard every region."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from inference import xh2_runtime as rt
from inference.xh2_ops import inspect_operator


def check(device, data, inputs, expected, *, atol=0, rtol=0):
    """Compare named outputs twice, with canaries around all allocations."""
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "kernel.hmm"
        p.write_bytes(data)
        stats = inspect_operator(p)
    mod = rt.load_bytes(data, rt.Option(device))
    regions = []

    def guarded(n):
        region = mod.device.allocate(n + 512)
        region.copy_from_host(np.full(n + 512, 0xA5, np.uint8))
        regions.append(region)
        return region.slice(256, n)

    if mod.workspace_size:
        mod.manager.workspace = guarded(mod.workspace_size)
    if set(inputs) != set(mod.inputs) or set(expected) != set(mod.outputs):
        raise ValueError("Input/output set mismatch")
    for name, info in mod.inputs.items():
        mod.set_dev_input(name, rt.Tensor(info, guarded(info.size)))
        mod.set_input(name, inputs[name])
    for name, info in mod.outputs.items():
        mod.set_dev_output(name, rt.Tensor(info, guarded(info.size)))
    errors = {}
    for _ in range(2):
        mod.run(sync=True)
        for name, target in expected.items():
            got = mod.get_output(name).numpy()
            if (
                got.shape != target.shape
                or got.dtype != target.dtype
                or not np.isfinite(got).all()
            ):
                raise ValueError(f"Invalid result for {name}")
            np.testing.assert_allclose(
                got, target, atol=atol, rtol=rtol, err_msg=stats["name"]
            )
            errors[name] = float(np.max(np.abs(got.astype(np.float64) - target)))
        for region in regions:
            for offset in (0, region.size - 256):
                pad = np.empty(256, np.uint8)
                region.copy_to_host(pad, offset)
                if not np.all(pad == 0xA5):
                    raise ValueError("Device guard changed")
    for name, value in inputs.items():
        raw = np.empty_like(value, order="C")
        mod.get_dev_input(name).buffer().copy_to_host(raw)
        np.testing.assert_array_equal(raw, value)
    return dict(
        name=stats["name"], hmm=hashlib.sha256(data).hexdigest(), max_error=errors
    )


def report(suite):
    for device in (0, 1):
        before = rt.free_bytes(device)
        rows = list(suite(device))
        after = rt.free_bytes(device)
        if not rows or before != after:
            raise ValueError("No cases or device free memory changed")
        print(
            json.dumps(
                dict(device=device, free_before=before, free_after=after, results=rows),
                separators=(",", ":"),
            ),
            flush=True,
        )
