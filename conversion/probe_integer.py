"""Check XH2 frontend support for integer ONNX operators in isolated builds."""

import argparse
from pathlib import Path
import subprocess
import sys


OPS = ("MatMulInteger", "QLinearMatMul", "ConvInteger")


def make_model(op):
    import onnx
    from onnx import TensorProto as dtype
    from onnx import helper

    shape = [1, 256, 256]
    weights = shape
    output = dtype.INT32
    inputs = ["a", "b"]
    constants = []
    if op == "QLinearMatMul":
        constants = [
            helper.make_tensor("sc", dtype.FLOAT, [], [1.0]),
            helper.make_tensor("z", dtype.INT8, [], [0]),
        ]
        inputs = ["a", "sc", "z", "b", "sc", "z", "sc", "z"]
        output = dtype.INT8
    elif op == "ConvInteger":
        shape = [1, 256, 32, 32]
        weights = [256, 256, 1, 1]
    elif op != "MatMulInteger":
        raise ValueError(op)
    graph = helper.make_graph(
        [helper.make_node(op, inputs, ["y"], name="test")],
        "test",
        [
            helper.make_tensor_value_info("a", dtype.INT8, shape),
            helper.make_tensor_value_info("b", dtype.INT8, weights),
        ],
        [helper.make_tensor_value_info("y", output, shape)],
        initializer=constants,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def build(root, op):
    import onnx
    from tcim.builder.api import build_from_hmonnx

    (root / "tmp").mkdir(parents=True)
    model = make_model(op)
    onnx.save(model, str(root / "test.onnx"))
    build_from_hmonnx(
        model,
        output_name="test",
        output_dir=str(root),
        work_dir=str(root / "tmp"),
        target="xh2",
        ncore=2,
        opt_level="O2",
        io_layout="any",
        j=2,
    )


def probe(root):
    root.mkdir(parents=True)
    errors = []
    for op in OPS:
        log = root / f"{op}.log"
        with log.open("xb") as stream:
            result = subprocess.run(
                [sys.executable, __file__, root, "--op", op],
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        if result.returncode == 0 and (root / op / "test.hmm").is_file():
            print(op, "compiled, inspect precision before benchmarking")
        elif result.returncode and (
            f"NotImplementedError: '{op}' operator is not supported yet."
            in log.read_text(errors="replace")
        ):
            print(op, "unsupported by frontend")
        else:
            errors.append(str(log))
    if errors:
        raise SystemExit(f"Unexpected build errors, inspect {errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--op", choices=OPS)
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.op:
        build(root / args.op, args.op)
    else:
        probe(root)
