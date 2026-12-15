"""Audit ModelZoo computing_perf builds and add a matched dense control."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path


def dense_control(root, te_only):
    """Use the exact same ONNX and shape as the corresponding sparse build."""
    import onnx
    import tcim

    suffix = "_no_load_store" if te_only else ""
    name = "xh2_conv_dense" + suffix
    source = "xh2_conv_int8" + suffix
    work = root / "tcim_temp" / ("dense" + suffix)
    work.mkdir(parents=True)
    extra = {}
    if te_only:
        extra["emit_cpp_extra_args"] = "only-emit-op-list=xh2.te,xh2.pipelined_conv2d"
    tcim.build_from_hmonnx(
        onnx.load(root / f"{source}.onnx"),
        target="xh2",
        output_name=name,
        output_dir=str(root),
        work_dir=str(work),
        ncore=1,
        opt_level="O2",
        io_layout="any",
        enable_xh2_sparse_feature=False,
        codegen_backend="cpp-v1",
        march="v1",
        skip_check=True,
        j=6,
        **extra,
    )
    shutil.copyfile(work / "model.json", root / f"{name}_model.json")
    shutil.copyfile(root / f"{source}_tops.json", root / f"{name}_tops.json")


def check_source(cpp, sparse, te_only):
    calls = re.findall(r"primitive_xh2_(\w+)\(ctx,", cpp)
    conv = calls.count("pipelined_conv2d")
    if not conv or cpp.count(f"/*sparseEnabled=*/{int(sparse)}") != conv:
        raise ValueError("Unexpected convolution sparsity")
    if te_only:
        if len(calls) != conv:
            raise ValueError("Unexpected non-convolution primitive")
    elif not calls.count("bfp_cast") or cpp.count("BfpType=g32e8") != calls.count(
        "bfp_cast"
    ):
        raise ValueError("Expected G32E8 casts in full graph")
    return {name: calls.count(name) for name in sorted(set(calls))}


def audit(root, mode, te_only):
    suffix = "_no_load_store" if te_only else ""
    name = "xh2_conv" + ("" if mode == "bfp16" else "_" + mode) + suffix
    work = root / "tcim_temp" / (mode + suffix)
    path = root / f"{name}.hmm"
    graph = json.loads(
        subprocess.check_output(["readhmm", "--input", "--output", str(path)])
    )
    model = json.loads((root / f"{name}_model.json").read_text())["Model"]
    totals = json.loads((root / f"{name}_tops.json").read_text())
    side = 64 if mode == "bfp16" else 128
    ops = 2 * 64 * side**2 * 256**2 * 3**2
    if (
        graph["info"]["target"] != "xh2"
        or graph["info"]["core_num"] != 1
        or graph["info"]["name"] != name
        or model["ncore"] != 1
        or len(model["kernels"]) != 1
        or model["kernels"][0]["baseline"]["tensor_ops"] != ops
        or totals["num_tops"] != ops / 1e12
    ):
        raise ValueError(f"Unexpected target or operation count for {name}")
    for key in ("input", "output"):
        (tensor,) = graph[key]
        if tensor["shape"] != [1, side, side, 256] or tensor["dtype"] != "FLOAT16":
            raise ValueError(f"Unexpected {key} for {name}")
    sparse = mode == "int8"
    calls = check_source((work / f"{name}.cpp").read_text(), sparse, te_only)
    source = name.replace("_dense", "_int8")
    report = dict(
        name=name,
        mode=mode,
        te_only=te_only,
        sparse=sparse,
        ops=ops,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        onnx_sha256=hashlib.sha256((root / f"{source}.onnx").read_bytes()).hexdigest(),
        primitives=calls,
        graph=graph,
    )
    path.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(name, ops, calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="computing_perf output/xh2")
    parser.add_argument("--build-dense", action="store_true")
    parser.add_argument("--include-dense", action="store_true")
    args = parser.parse_args()
    root = args.directory.resolve()
    for te in (False, True):
        for mode in ("int8", "bfp16"):
            audit(root, mode, te)
        if args.build_dense:
            dense_control(root, te)
        if args.include_dense or args.build_dense:
            audit(root, "dense", te)
