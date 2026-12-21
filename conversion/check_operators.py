"""Reproduce the M5.1 operator inventory and compare matched compiler outputs."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from inference.hmm_execution import compare_mlir
from inference.hmm_executable import inspect_file
from inference.xh2_ops import inspect_operator


def matmul_stages(text, execution, n):
    """Read the two observed hmcc parallel regions, checking the fused TE shapes."""
    lines = text.splitlines()
    if not lines:
        raise ValueError("Empty MLIR")
    compare_mlir(execution, lines[0])
    if execution["core_num"] != 2 or any(
        arg["shape"] != [1, n, n]
        for arg in execution["inferred_arguments"]
        if arg["role"] in ("input", "output")
    ):
        raise ValueError("Expected square dual-core MatMul")
    stages = []
    core = None
    shapes = Counter()
    barriers = 0
    for line in lines[1:]:
        if " = hmint.parallel(" in line:
            stages.append({})
        elif match := re.match(r"  \[(\d+)\] \(", line):
            core = match[1]
            if not stages or core in stages[-1]:
                raise ValueError("Unexpected parallel region")
            stages[-1][core] = Counter()
        elif line.startswith("  }"):
            core = None
        elif '"hmint.barrier_all"' in line:
            barriers += 1
        elif match := re.search(r'"((?:hmint|xh2)\.\w+)"', line):
            if core is None:
                raise ValueError("Operation outside parallel region")
            op = match[1]
            stages[-1][core][op] += 1
            if op == "xh2.fused_te":
                tensors = re.findall(r"tensor<([^,]+),", line)
                if len(tensors) != 3 or "sparse_enabled = false" not in line:
                    raise ValueError("Unexpected TE signature")
                shapes[tuple(tensors)] += 1
    if (
        len(stages) != 2
        or barriers != 2
        or any(set(s) != {"0", "1"} or s["0"] != s["1"] for s in stages)
    ):
        raise ValueError("Expected two symmetric dual-core stages")
    if (
        len(shapes) != 1
        or stages[0]["0"]["xh2.fused_te"]
        or not stages[0]["0"]["xh2.bfp_cast"]
    ):
        raise ValueError("Unexpected MatMul decomposition")
    (inputs, weights, output), tiles = next(iter(shapes.items()))
    match = re.fullmatch(r"1x(\d+)x(\d+)xf16", output)
    if not match:
        raise ValueError("Invalid TE output")
    m, k = map(int, match.groups())
    if (
        inputs != f"1x{m}x{n}xsi8"
        or weights != f"1x1x{n}x{k}xsi8"
        or m * k * tiles != n * n
    ):
        raise ValueError("Inconsistent TE dimensions")
    return dict(
        cores=2,
        barriers=barriers,
        per_core=[s["0"] for s in stages],
        fused_te=tiles,
        te_tensors=[inputs, weights, output],
        mlir_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def sparse_delta(dense, sparse):
    if len(dense) != len(sparse) or not dense:
        raise ValueError("Unpaired TE groups")
    pairs = [(a, b) for a, b in zip(dense, sparse) if a is not None and b is not None]
    if not pairs or any(a ^ (1 << 61) != b or a & (1 << 61) for a, b in pairs):
        raise ValueError("Inconsistent dense/sparse operand difference")
    return dict(
        total=len(dense),
        matched=len(pairs),
        unknown=len(dense) - len(pairs),
        xor=hex(1 << 61),
        example=[hex(v) for v in pairs[0]],
    )


def inventory(paths):
    pairs = {}
    rows = []
    for p in sorted(paths, key=lambda p: p.name):
        operands = []

        def observe(pc, key, values):
            if key == 8:
                operands.append(values[4])  # funct7=8, rs1

        row = inspect_operator(p, observe=observe)
        row["file"] = p.name
        row["te_rs1_bit61"] = Counter(
            "unknown" if x is None else str(x >> 61 & 1) for x in operands
        )
        groups = row["groups"]
        if p.stem.startswith(("matmul_", "xh2_conv")):
            meta = json.loads(p.with_suffix(".json").read_text(encoding="utf8"))
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            if sha != meta["sha256"] or p.stem != row["name"]:
                raise ValueError(f"Mismatched compiler record for {p.name}")
            row["sha256"] = sha
            if p.stem.startswith("matmul_"):
                execution = inspect_file(p, full=True)[p.name]["execution"]
                row["mlir"] = matmul_stages(
                    p.with_suffix(".mlir").read_text(encoding="utf8"),
                    execution,
                    meta["n"],
                )
            else:
                calls = meta["primitives"]
                row["compiler"] = {
                    k: meta[k] for k in ("mode", "sparse", "te_only", "primitives")
                }
                if any(
                    groups[key] != factor * calls.get(op, 0)
                    for key, factor, op in (
                        (8, 4, "pipelined_conv2d"),
                        (44, 20, "pipelined_conv2d"),
                        (40, 8, "trans_layout"),
                        (68, 8, "bfp_cast"),
                    )
                ):
                    raise ValueError(f"Unexpected convolution ratios for {p.name}")
                if meta["te_only"] and (groups[0] or groups[4]):
                    raise ValueError("Unexpected I/O groups")
                if meta["mode"] in ("int8", "dense"):
                    pairs[meta["te_only"], meta["sparse"]] = row, operands
        rows.append(row)
    for te_only in (False, True):
        if (te_only, True) in pairs and (te_only, False) in pairs:
            dense, a = pairs[te_only, False]
            sparse, b = pairs[te_only, True]
            if dense["groups"] != sparse["groups"]:
                raise ValueError("Dense and sparse group counts differ")
            sparse["te_delta"] = dict(reference=dense["file"], **sparse_delta(a, b))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for result in inventory(parser.parse_args().paths):
        print(json.dumps(result))
