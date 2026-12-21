"""Validate newly generated tensor code with optional matched M2 comparison."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

from .build_te import build
from .trace_matmul import REFERENCES
from .verify_matmul_ops import inputs
from .verify_upload import readback
from inference import xh2_runtime as rt
from inference.hmm_executable import inspect_file
from inference.xh2_te import N

PAD = 65536
FILL = 0xA5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def samples(with_reference, size=None):
    n = N if size is None else size
    a, b, target = inputs(n)
    yield "hadamard", a, b, target
    rng = np.random.default_rng(53)
    b = rng.integers(-3, 4, size=(1, n, n), dtype=np.int16).astype("<f2")
    yield "identity", np.eye(n, dtype="<f2")[None], b, b
    perm = rng.permutation(n)
    yield "permutation", np.eye(n, dtype="<f2")[perm][None], b, b[:, perm, :]
    # Inexact under BFP. Use the original compiled result as the bitwise oracle.
    if with_reference:
        a, b = rng.standard_normal((2, 1, n, n), dtype=np.float32).astype("<f2")
        yield "fractional", a, b, None


def guarded(module):
    regions = []

    def allocate(n):
        region = module.device.allocate(2 * PAD + n)
        region.copy_from_host(np.full(region.size, FILL, np.uint8))
        regions.append(region)
        return region.slice(PAD, n)

    module.manager.workspace = allocate(module.workspace_size)
    for name, info in [*module.inputs.items(), *module.outputs.items()]:
        tensor = rt.Tensor(info, allocate(info.size))
        (module.set_dev_output if name == "y" else module.set_dev_input)(name, tensor)
    return regions


def check_guards(regions):
    for region in regions:
        for off in (0, region.size - PAD):
            pad = np.empty(PAD, np.uint8)
            region.copy_to_host(pad, off)
            if not np.all(pad == FILL):
                raise ValueError("Tensor or workspace guard changed")


def run(paths, index, rounds, size=N):
    modules = {}
    guards = []
    hashes = {}
    for label, path in paths.items():
        elf = inspect_file(path, hashes=True)[path.name]["elf"]
        module = rt.load(path, rt.Option(index))
        guards.extend(guarded(module))
        modules[label] = module
        hashes[label] = readback(module, elf)
    results = {}
    for name, a, b, target in samples("reference" in paths, size):
        for label, module in modules.items():
            module.set_input("a", a)
            module.set_input("b", b)
            module.run(sync=True)
            output = module.get_output("y").numpy()
            if target is None:
                target = output
            if not np.array_equal(output, target) or not np.isfinite(output).all():
                raise ValueError(f"{label} {name} differs from expected")
            if name == "fractional" and not np.array_equal(
                output.view("<u2"), target.view("<u2")
            ):
                raise ValueError("Fractional result differs at bit level")
        results[name] = dict(
            elements=output.size,
            output_sha256=digest(output.tobytes()),
            oracle="reference" if name == "fractional" else "cpu",
        )
        check_guards(guards)
    # Inputs remain resident. Time individual synchronous submissions only.
    timings = {label: [] for label in paths}
    for module in modules.values():
        for _ in range(3):
            module.run(sync=True)
    for i in range(rounds):
        order = list(modules)
        for label in order[::-1] if i % 2 else order:
            start = perf_counter_ns()
            modules[label].run(sync=True)
            timings[label].append(perf_counter_ns() - start)
    check_guards(guards)
    for label, module in modules.items():
        if not np.array_equal(module.get_output("y").numpy(), target):
            raise ValueError("Repeated submission changed the product")
        elf = inspect_file(paths[label], hashes=True)[paths[label].name]["elf"]
        readback(module, elf)
    return dict(
        device=index,
        upload_sha256=hashes,
        results=results,
        timing_input=next(reversed(results)),
        timings_ns=timings,
        median_ns={k: median(v) for k, v in timings.items()},
    )


def verify(index, reference=None, rounds=21, size=N):
    if rounds < 1:
        raise ValueError("Expected at least one iteration")
    with TemporaryDirectory() as tmp:
        paths = {}
        if reference:
            if digest(reference.read_bytes()) != REFERENCES[size]:
                raise ValueError(f"Expected the M2 MatMul {size} reference")
            paths["reference"] = reference
        generated = Path(tmp) / "generated.hmm"
        data = build(size)
        generated.write_bytes(data)
        paths["generated"] = generated
        before = rt.free_bytes(index)
        result = run(paths, index, rounds, size)
        result.update(
            hmm_sha256=digest(data), free_before=before, free_after=rt.free_bytes(index)
        )
        if result["free_after"] != before:
            raise ValueError("Device free memory changed")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--size", type=int, choices=REFERENCES, default=N)
    args = parser.parse_args()
    print(json.dumps(verify(args.device, args.reference, args.rounds, args.size)))
