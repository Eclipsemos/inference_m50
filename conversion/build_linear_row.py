"""Synthetic single-row XH2 Linear probes with separate mantissas and exponents."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

K, N, LARGE = 1024, 2048, 16384


def sample(bits, cols=N):
    if (
        type(bits) is not int
        or type(cols) is not int
        or (bits, cols) not in ((4, N), (4, LARGE), (8, N), (16, N), (8, LARGE))
    ):
        raise ValueError("Expected W4/W8 with 2048 or 16384 outputs, or W16 with 2048")
    rng = np.random.default_rng(174)
    high = 1 << (bits - 1)
    w = rng.integers(-high, high, (K // 64, 64, cols), dtype=f"<i{max(1, bits // 8)}")
    # SEFP hidden lanes repeat every 32 values along K.
    lanes = slice(16, 32, 2) if bits <= 8 else slice(24, 32)
    w.reshape(-1, 32, cols)[:, lanes] &= -2
    s = rng.integers(-13, -9, (K // 64, 1, cols), dtype="<i2") - (bits - 8)
    return w, s


def pack(w, s, *, bits=None):
    """Return physical weight segments in core order, with one shared zero bias."""
    bits = w.itemsize * 8 if bits is None else bits
    if (
        type(bits) is not int
        or bits not in (4, 8, 16)
        or w.itemsize != max(1, bits // 8)
        or w.dtype not in (np.dtype("i1"), np.dtype("<i2"))
        or w.shape not in ((16, 64, N), (16, 64, LARGE))
        or (w.itemsize == 2 and w.shape[-1] != N)
    ):
        raise ValueError("Expected 16 groups of 64 signed weights per output")
    n = w.shape[-1] // 2
    if (
        s.dtype != np.dtype("<i2")
        or s.shape != (16, 1, 2 * n)
        or s.min() < -126
        or s.max() > 127
    ):
        raise ValueError("Expected 16 signed exponent groups per output")
    # This probe uses even values on all exponent lanes.
    lanes = slice(16, 32, 2) if w.itemsize == 1 else slice(24, 32)
    if np.any(w.reshape(-1, 32, 2 * n)[:, lanes] & 1):
        raise ValueError("Expected even mantissas on exponent lanes")
    width = 32 // w.itemsize
    segments = []
    for core in range(2):
        cols = slice(core * n, (core + 1) * n)
        data = w[:, :, cols].reshape(16, 64, -1, width).transpose(2, 0, 1, 3)
        exponent = s[:, :, cols].reshape(16, -1, 4, width).transpose(2, 1, 0, 3)
        if bits == 4:
            if w.min() < -8 or w.max() > 7:
                raise ValueError("Expected signed W4 values")
            data = (data[..., ::2] & 15) | (data[..., 1::2] << 4)
        segments.append(data.tobytes())
        if core == 0:
            segments.append(bytes(n * 2))
        segments.append((exponent + 127).astype(f"<u{w.itemsize}").tobytes())
    return segments


def build(root, bits, cols=N):
    import onnx
    from onnx import helper as h
    from tcim.builder.api import build_from_hmonnx

    name = f"row_w{bits}"
    work = root / name
    work.mkdir(parents=True)
    w, s = sample(bits, cols)
    attrs = dict(
        mode="sefp",
        in_features=K,
        out_features=cols,
        have_bias=0,
        output_dtype="float16",
        hmfp_psum_dtype="fp24",
        hmfp_psum_round_mode="trunc",
    )
    for key, n in (("act", 16), ("weight", bits)):
        for field, value in dict(
            exp_bit=5, hidden_bit=1, man_bit=n, nshare=64, rounding="RNE"
        ).items():
            attrs[f"hmfp_{key}_{field}"] = value
    op = h.make_node(
        "Linear", ["x", "w", "s"], ["y"], domain="ai.houmo.xh2a", name=name, **attrs
    )
    x, y = [
        h.make_tensor_value_info(key, onnx.TensorProto.FLOAT16, [1, 1, n])
        for key, n in (("x", K), ("y", cols))
    ]
    init = [onnx.numpy_helper.from_array(a, k) for a, k in ((w, "w"), (s, "s"))]
    model = h.make_model(
        h.make_graph([op], name, [x], [y], init),
        opset_imports=[h.make_opsetid("", 18), h.make_opsetid("ai.houmo.xh2a", 1)],
        ir_version=10,
    )
    h.set_model_props(model, {"hmquant_version": "xh2a_1.5.0"})
    onnx.save(model, str(work / "row.onnx"))
    build_from_hmonnx(
        model,
        output_name=name,
        output_dir=str(root),
        work_dir=str(work),
        target="xh2",
        ncore=2,
        opt_level="O2",
        io_layout="any",
        j=2,
    )
    ir = (work / "ir_before_convert_to_cmd_ops" / f"{name}.mlir").read_text()
    ops = [line for line in ir.splitlines() if '"xh2.pipelined_te"' in line]
    layout = "x16x64x16xsi8," if bits == 4 else f"x16x64x{256 // bits}xsi{bits},"
    if len(ops) != 2 or any(
        "1024xsi16" not in line or layout not in line or "pack=g32e8" not in line
        for line in ops
    ):
        raise ValueError("Expected two pipelined projections with G32E8 16-bit input")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for bits in (4, 8, 16):
        build(args.directory, bits)
    for bits in (4, 8):
        build(args.directory / "large", bits, LARGE)
