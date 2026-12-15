"""Validate both full HMONNX graphs and audit a rotating expert in every layer."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import onnx

from moe_full import Checkpoint, half, projection, quantize4, quantize8


def region(tensor, path):
    fields = {a.key: a.value for a in tensor.external_data}
    if fields.get("location") != "weights.data" or not (
        path.parent / "weights.data"
    ).samefile(path.parents[2] / "weights.data"):
        raise ValueError(tensor.name)
    offset, n = int(fields["offset"]), int(fields["length"])
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type))
    if offset % 64 or n != np.prod(tensor.dims) * dtype.itemsize or n <= 0:
        raise ValueError(tensor.name)
    return offset, n


def check_graph(path, source, check_payload, head_bits):
    onnx.checker.check_model(str(path))
    m = onnx.load(path, load_external_data=False)
    g = m.graph
    if (
        len(g.input) != 99
        or g.output[0].type.tensor_type.shape.dim[-1].dim_value != 151936
    ):
        raise ValueError("Invalid input count or vocabulary")
    ops = Counter(n.op_type for n in g.node)
    if ops["MoeBlock"] != 48 or ops["Linear"] != 241 or ops["KVcache"] != 96:
        raise ValueError(ops)
    tensors = {p.name: p for p in g.initializer if p.external_data}
    layout = {name: region(p, path) for name, p in tensors.items()}
    cursor = 0
    for start, length in sorted(layout.values()):
        if start != (cursor + 63) // 64 * 64:
            raise ValueError(f"Discontinuous storage at {start}")
        cursor = start + length
    if cursor != (path.parent / "weights.data").stat().st_size:
        raise ValueError("Unexpected weight file size")

    def read(key):
        p = tensors[key]
        dtype = onnx.helper.tensor_dtype_to_np_dtype(p.data_type)
        return np.memmap(
            path.parent / "weights.data",
            mode="r",
            dtype=dtype,
            offset=layout[key][0],
            shape=tuple(p.dims),
        )

    widths = {}
    for n in g.node:
        if n.op_type in ("MoeBlock", "Linear"):
            a = {k.name: onnx.helper.get_attribute_value(k) for k in n.attribute}
            if (
                a["mode"] != b"ssfp"
                or a["hmfp_weight_hidden_bit"] != 0
                or a["hmfp_weight_nshare"] != 64
            ):
                raise ValueError(n.name)
            if n.op_type == "MoeBlock" and a["k"] != 8:
                raise ValueError(n.name)
            for key in n.input:
                if key.endswith("qweight"):
                    bits = a["hmfp_weight_man_bit"]
                    expected = 4 if "expert_" in key else 8
                    if key == "lm_head.qweight":
                        expected = head_bits
                    if bits != expected:
                        raise ValueError(key)
                    widths[key] = bits
    if len(widths) != 385:
        raise ValueError("Missing or duplicate quantized matrices")
    if check_payload:
        gamma = half(source.read("model.norm.weight"))
        head = half(source.read("lm_head.weight"))
        for start in range(0, len(head), 4096):
            sl = slice(start, start + 4096)
            q, s = quantize4(head[sl], gamma) if head_bits == 4 else quantize8(head[sl])
            np.testing.assert_array_equal(q, read("lm_head.qweight")[:, :, sl])
            np.testing.assert_array_equal(s, read("lm_head.scale_or_exp")[:, :, sl])
        del head
        for i in range(48):
            p = f"model.layers.{i}."
            q, s = quantize8(half(source.read(p + "mlp.gate.weight")))
            np.testing.assert_array_equal(q, read(p + "mlp.gate.qweight"))
            np.testing.assert_array_equal(s, read(p + "mlp.gate.scale_or_exp"))
            e = (i * 37) % 128
            kind = ("gate", "down", "up")[i % 3]
            key = p + f"mlp.experts.{e}.{kind}_proj"
            q, s = projection(source, key, Counter())
            base = p + f"mlp.moeblock.expert_{kind}_proj"
            np.testing.assert_array_equal(q, read(base + "_qweight")[e])
            np.testing.assert_array_equal(s, read(base + "_scale_or_exp")[e])
            key = p + "self_attn." + "qkvo"[i % 4] + "_proj"
            q, s = projection(source, key, Counter())
            np.testing.assert_array_equal(q, read(key + ".qweight"))
            np.testing.assert_array_equal(s, read(key + ".scale_or_exp"))
    print(
        path.name,
        dict(
            nodes=len(g.node),
            inputs=len(g.input),
            weight_bytes=cursor,
            widths=Counter(widths.values()),
        ),
        flush=True,
    )
    return layout


def check(directory, source):
    meta = json.loads((directory / "meta.json").read_text())
    scheme = meta["quant_scheme"]["nodes"]["lm_head"]
    head_bits = {"w4a8h0_ssfp": 4, "w8a8h0_ssfp": 8}[scheme]
    a = check_graph(directory / meta["decode_onnx"], source, True, head_bits)
    b = check_graph(directory / meta["prefill_onnx"], source, False, head_bits)
    if a != b:
        raise ValueError("Different shared weights")
    print("Verified 48 gates, 48 expert projections and 48 attention projections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    check(args.directory, Checkpoint(args.source))
