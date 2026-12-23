"""Measure Qwen3.5 projection sensitivity without relinking for each layer."""

import argparse
from pathlib import Path
import json

import numpy as np

from inference import xh2_runtime as rt
from .calibrate_head import CALIBRATION
from .compare_m50 import sha
from .g32e8 import encode
from .qwen35 import TextModel, load, parallel_attention
from .qwen35_paired_mlp import pack
from .qwen35_paired_qkv import LAYERS, NAMES
from .qwen35_row import unpack
from .xh2_link import Segmented


def expand_pair(tile):
    """Recover two W8 tiles and supply a zero residual in each W16-style product."""
    if (
        tile.shape not in ((1, 4, 2048, 4, 64), (2, 4, 2048, 4, 64))
        or tile.dtype != np.int8
    ):
        raise ValueError("Expected one or two formatted weight slabs")
    # The inverse permutation expects two slabs. The duplicate is discarded.
    parts = unpack(tile if len(tile) == 2 else np.concatenate([tile, tile]))
    zero = encode(np.zeros_like(parts[0], dtype=np.float16))
    return tuple(pack(v, zero)[: len(tile)].copy() for v in parts)


def pairs(family):
    if family == "qkv":
        return (NAMES[:2], NAMES[2:])
    if family == "mlp":
        return tuple((f"ff_gate.b{i}_0", f"up.b{i}_0") for i in (0, 2048))
    if family not in ("attn", "down"):
        raise ValueError("Unknown projection family")
    return tuple(
        (f"{family}.b0_{i}", f"{family}.b0_{i + 1024}")
        for i in ([0, 2048] if family == "down" else [0])
    )


def replacements(mlp, qkv, combined):
    for family, path in (
        ("qkv", qkv),
        ("mlp", mlp),
        ("down", combined),
        ("attn", combined),
    ):
        with np.load(path, allow_pickle=False) as tiles:
            for layer in LAYERS if family == "qkv" else range(24):
                prefix = f"layers.{layer}."
                yield (
                    family,
                    layer,
                    {
                        prefix + name: v
                        for pair in pairs(family)
                        for name, v in zip(
                            pair, expand_pair(tiles[prefix + pair[0]]), strict=True
                        )
                    },
                )


def copy_constants(model, values):
    """Only update the named weight buffers of the private synchronous session."""
    constants = model.session.variants[0].constants
    for key, value in values.items():
        expected = constants[key]
        buf = model.session.state[key].buffer()
        if (
            value.dtype != np.int8
            or expected.dtype != value.dtype
            or value.shape != expected.shape
            or not value.flags.c_contiguous
            or buf.size != value.nbytes
        ):
            raise ValueError(f"Invalid replacement for {key}")
        buf.copy_from_host(value)


def bind(path, device, **weights):
    model = TextModel(
        parallel_attention(load(path)),
        device,
        chunk_size=4,
        linked=True,
        history=True,
        split_rms=True,
        te_controls=True,
        batched_history=True,
        half_history=True,
        vp_history=True,
        vp_update=True,
        vp_attention=True,
        packed_inputs=True,
        overlap=True,
        early_vp=True,
        ring_conv=True,
        **weights,
    )
    model.bind()
    pipe = model.session.pipelines[0]
    pipe.linked = Segmented(
        [s.data for s in model.session.variants[0].steps],
        pipe.modules,
        dual=True,
        reuse=True,
        staged=True,
        indexed=True,
        stream_projections=True,
        stream_mlp=True,
        trim_mlp=True,
    )
    return model


def scores(model, ids):
    out = []
    for seq in ids:
        model.reset()
        model.prefill(seq[:-1])
        out.append(model.forward(seq[-1]).copy())
    result = np.stack(out)
    if not np.isfinite(result).all():
        raise ValueError("Invalid scores")
    return result


def assess(ref, x):
    return dict(
        rmse=np.sqrt(np.mean((x - ref) ** 2, axis=1)).tolist(),
        top=x.argmax(axis=1).tolist(),
    )


def measure(args, progress):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    ids = [
        tok.encode(CALIBRATION[i], add_special_tokens=False).ids[:5]
        for i in (0, 3, 7, 8, 10, 13, 15, 16)
    ]
    model = bind(args.program, args.device)
    ref = scores(model, ids)
    original = model.session.variants[0].constants
    rows = []
    changed = {}
    for family, layer, values in replacements(
        args.paired_mlp, args.paired_qkv, args.combined
    ):
        copy_constants(model, values)
        row = dict(family=family, layer=layer, **assess(ref, scores(model, ids)))
        print(json.dumps(row), file=progress, flush=True)
        rows.append(row)
        copy_constants(model, {k: original[k] for k in values})
        changed.update(values)
    np.testing.assert_array_equal(scores(model, ids), ref)
    copy_constants(model, changed)
    expanded = scores(model, ids)
    del model, original, changed
    paired = bind(
        args.program,
        args.device,
        paired_mlp=args.paired_mlp,
        paired_qkv=args.paired_qkv,
        combined=args.combined,
    )
    actual = scores(paired, ids)
    return dict(
        ids=ids,
        top=ref.argmax(axis=1).tolist(),
        rows=rows,
        joint=assess(ref, expanded),
        max_abs=float(np.max(abs(actual - expanded))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--device", type=int, default=0)
    for name in ("paired-mlp", "paired-qkv", "combined"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    hashes = {
        k: sha(getattr(args, k))
        for k in ("program", "tokenizer", "paired_mlp", "paired_qkv", "combined")
    }
    before = rt.free_bytes(args.device)
    with args.output.with_suffix(".progress.jsonl").open(
        "x", encoding="utf8"
    ) as progress:
        data = measure(args, progress)
    after = rt.free_bytes(args.device)
    if before != after:
        raise RuntimeError("Device memory changed")
    with args.output.open("x", encoding="utf8") as out:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    sha256=hashes,
                    free_before=before,
                    free_after=after,
                    **data,
                )
            ),
            file=out,
        )
