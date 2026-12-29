"""Compile a two-output, per-position class selector using Dadao 1.5."""

from pathlib import Path
import onnx
from onnx import helper as h, TensorProto as T
from tcim.builder.api import build_from_hmonnx
from tcim.hmcc_converter.base_hmonnx import HMOnnxModelVersion


def build(topk):
    source = h.make_tensor_value_info("scores", T.FLOAT16, [1, 80, 8400])
    outputs = [
        h.make_tensor_value_info(name, typ, [1, 1, 8400])
        for name, typ in (("best", T.FLOAT16), ("labels", T.INT32))
    ]
    node = h.make_node(
        "TopK", ["scores"], ["pair"], name="pick", axis=1, k=1, largest=1, sorted=1
    )
    nodes = [node] + [
        h.make_node("TupleGetItem", ["pair"], [v.name], name="out" + str(i), index=i)
        for i, v in enumerate(outputs)
    ]
    if not topk:
        nodes = [
            h.make_node(
                "ReduceMax", ["scores"], ["best"], name="maximum", axes=[1], keepdims=1
            ),
            h.make_node(
                "ArgMax", ["scores"], ["labels"], name="argmax", axis=1, keepdims=1
            ),
        ]
    model = h.make_model(
        h.make_graph(nodes, "pick", [source], outputs),
        opset_imports=[HMOnnxModelVersion.ONNX.get_opset_id()],
    )
    model.ir_version = 10
    onnx.save(model, "pick.onnx")
    dest = Path.cwd()
    (dest / "tmp").mkdir(exist_ok=True)
    build_from_hmonnx(
        model,
        output_name="pick",
        output_dir=str(dest),
        work_dir=str(dest / "tmp"),
        target="xh2",
        ncore=1,
        opt_level="O2",
        io_layout="stdv1",
        j=2,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--topk", action="store_true")
    build(p.parse_args().topk)
