"""Count B transfers requested by the staged 0.8B device-greedy decoder.

No inference is submitted. Compare descriptor byte counts with physical
weight allocations. GGUF only supplies metadata, not a traffic counter.
"""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

from inference import xh2_runtime as rt
from inference.hmm_execution import inspect_execution
from inference.xh2_te import program
from .qwen35 import TABLE, TextModel, load, parallel_attention
from .qwen35_layout import product
from .xh2_link import find_pairs


@lru_cache(None)
def transfers(width, split):
    """Return requested and distinct B bytes for one physical projection."""
    ranges = []
    for h in range(0, 16 if split else 32, 4):
        for cmd in program(
            h,
            rows=4,
            local_rows=True,
            prepacked=True,
            trim_rows=True,
            direct_cols=width,
            formatted=True,
            burst=True,
            split_cores=split,
            staged=True,
        ):
            if cmd[0] == 4 and cmd[4].index == 1:
                size = (cmd[1] >> 36) + 1
                start = cmd[4].addend * 64
                ranges.append((start, start + size))
    if len(ranges) != (8 if split or width == 32 else 16):
        raise ValueError("Unexpected staged weight loads")
    end = distinct = 0
    for a, b in sorted(ranges):
        distinct += max(0, b - max(end, a))
        end = max(end, b)
    return sum(b - a for a, b in ranges), distinct


def operator_group(output):
    if output.startswith("logits."):
        return "head"
    if not output.startswith("layers.") or output.count(".") < 3:
        raise ValueError("Expected a scheduled projection")
    # A single interval includes all products in a stream or core pair.
    key = output.split(".")[2]
    return {"up": "ff_gate", "gate": "qkv", "v": "k"}.get(key, key)


def projections(model, *, by_operator=False):
    if not (model.staged and model.dual and model.batched_history):
        raise ValueError("Expected staged, paired and segmented decoding")
    p = model.session.variants[0]
    modules = model.session.pipelines[0].modules
    fields = {}
    used = set()
    offset = 0
    for part in model.greedy.linked.parts:
        n = len(part.bindings)
        # Greedy replaces the final three concatenations with one selection.
        steps = p.steps[offset : offset + n]
        blobs = [s.data for s in steps]
        pairs = find_pairs(blobs, modules[offset : offset + n], staged=True)
        if len(pairs) != part.pairs:
            raise ValueError("Unexpected projection pair count")
        streams = {
            j
            for i, count in part.streams.items()
            if i not in part.trimmed
            for j in range(i, i + count)
        }
        for i, (s, (mod, _)) in enumerate(zip(steps, part.bindings, strict=True)):
            if not mod.generated_te:
                continue
            width = mod.outputs["y"].shape[-1]
            if s.data != product(width, resident=True, strided=True, burst=True):
                raise ValueError("Unrecognized projection")
            key = s.inputs[1]
            if key in used:
                raise ValueError("Weight used twice")
            used.add(key)
            group = "head" if s.outputs[0].startswith("logits.") else "tower"
            if by_operator:
                group = operator_group(s.outputs[0])
            split = i in pairs or i - 1 in pairs
            # Only untrimmed streams read all columns in the padded tile.
            effective = 2048 if i in streams else width
            requested, distinct = transfers(effective, split)
            allocated = p.constants[key].nbytes
            if allocated != ((width + 1023) // 1024) * 2097152 or distinct > allocated:
                raise ValueError("Weight tile too small")
            label = (group, width, effective, split)
            fields.setdefault(label, Counter()).update(
                products=1, allocated=allocated, requested=requested, distinct=distinct
            )
        offset += n
    if len(used) != sum(m.generated_te for m in modules):
        raise ValueError("Missing projections")
    return dict(
        constants=p.plan["constant_bytes"],
        embedding=p.constants[TABLE].nbytes,
        groups=[
            dict(group=g, width=w, effective=e, split=s, **v)
            for (g, w, e, s), v in sorted(fields.items())
        ],
    )


def analyze(path, device, *, trim_mlp=True, scaled_linear=False):
    m = TextModel(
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
        trim_mlp=trim_mlp,
        early_vp=scaled_linear,
        ring_conv=scaled_linear,
        scaled_linear=scaled_linear,
    )
    m.bind_greedy()
    return projections(m, by_operator=scaled_linear)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument(
        "--padded-mlp",
        action="store_true",
        help="Count the previous full-width MLP schedule",
    )
    parser.add_argument(
        "--scaled-linear",
        action="store_true",
        help="Use scaled linear attention, early VP and ring convolution and group weights by operator",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    summary = inspect_execution(args.gguf, "decoder.hmm")
    if (
        summary.get("name") != "qwen3.5_decode"
        or sum(w["size"] for w in summary["weights"]) != summary["weight_bytes"]
    ):
        raise ValueError("Expected Qwen3.5 decoder weight metadata")
    before = rt.free_bytes(args.device)
    report = analyze(
        args.model,
        args.device,
        trim_mlp=not args.padded_mlp,
        scaled_linear=args.scaled_linear,
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Unexpected device allocation change")
    result = dict(
        device=args.device,
        free_before=before,
        free_after=after,
        model=args.model.name,
        compiled=report,
        gguf=args.gguf.name,
        decoder_weights=summary["weight_bytes"],
        weight_segments=summary["weight_count"],
        shared_segments=summary["external_count"],
    )
    from .compare_m50 import sha

    result.update(
        program_sha256=sha(args.model),
        scaled_linear=args.scaled_linear,
        trim_mlp=not args.padded_mlp,
    )
    with args.o.open("x") as f:
        print(json.dumps(result), file=f)
