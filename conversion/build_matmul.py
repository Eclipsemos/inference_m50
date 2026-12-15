"""Compile a two-core XH2 MatMul probe with FP16 I/O and G32E8 operands."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def build(root, n):
    import onnx
    from onnx import helper
    from tcim.builder.api import build_from_hmonnx

    name = f"matmul_{n}"
    work = root / name
    work.mkdir(parents=True)
    tensors = [
        helper.make_tensor_value_info(key, onnx.TensorProto.FLOAT16, [1, n, n])
        for key in ("a", "b", "y")
    ]
    op = helper.make_node("MatMul", ["a", "b"], ["y"], name=name)
    model = helper.make_model(
        helper.make_graph([op], name, tensors[:2], tensors[2:]),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(work / f"{name}.onnx"))
    build_from_hmonnx(
        model,
        output_name=name,
        output_dir=str(root),
        work_dir=str(work),
        target="xh2",
        ncore=2,
        opt_level="O2",
        io_layout="any",
        j=4,
    )
    path = root / f"{name}.hmm"
    graph = json.loads(
        subprocess.check_output(["readhmm", "--input", "--output", "--mem_usage", path])
    )
    perf = json.loads((work / "perf_info.json").read_text())
    ir = (work / "ir_before_convert_to_cmd_ops" / f"{name}.mlir").read_text()
    if graph["info"]["core_num"] != 2 or graph["info"]["target"] != "xh2":
        raise ValueError("Expected a two-core XH2 model")
    for stage in ("post_frontend", "pre_layout"):
        activations = perf[stage]["activations"]
        if activations != {"8-bit": {"count": 2, "size_bytes": 2 * n * n}}:
            raise ValueError(f"Unexpected {stage} precision: {activations}")
    kernels = [line for line in ir.splitlines() if '"xh2.fused_te"' in line]
    if not kernels or any(
        line.count("pack=g32e8") != 2
        or line.count("xsi8,") != 2
        or "sparse_enabled = false" not in line
        for line in kernels
    ):
        raise ValueError("Expected dense tensor engine ops with two G32E8 operands")
    report = dict(
        n=n,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        precision="G32E8",
        perf=perf,
        graph=graph,
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(name, report["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("sizes", nargs="+", type=int, choices=(1024, 2048, 4096, 8192))
    args = parser.parse_args()
    for size in args.sizes:
        build(args.directory, size)
