"""Compile the Qwen3.5 0.8B or 2B text tower from the original BF16 checkpoint."""

import argparse
import json
from math import prod
from pathlib import Path
import struct

import numpy as np
from inference.xh2_runtime import MAX_GROUP_SIZE

from . import qwen35_kernels as kernels
from . import qwen35_te, qwen35_fused
from .attention import build_attention
from .block import Step
from .compile_graph import Session, save, load
from .graph import Program, _layout, plan
from .norms import build_rms, rotary_table
from .pointwise import build_pointwise
from .xh2_scalar import Kernel, tensor

VOCAB = 248320
TABLE = "embed_tokens.weight"
TYPES = ["linear_attention"] * 3 + ["full_attention"]


def read_weights(path):
    """Map just the text tensors. Preserve BF16 payload bits for device loads."""
    with path.open("rb") as f:
        prefix_size = f.read(8)
        if len(prefix_size) != 8:
            raise ValueError("Missing safetensors header")
        size = struct.unpack("<Q", prefix_size)[0]
        data_size = path.stat().st_size - 8 - size
        if size > 64 << 20 or data_size < 0:
            raise ValueError("Invalid safetensors header")
        header = json.loads(f.read(size))
    tensors = {}
    prefix = "model.language_model."
    for key, t in header.items():
        if not key.startswith(prefix):
            continue
        dtype = {"BF16": "<i2", "F32": "<f4"}.get(t["dtype"])
        if dtype is None:
            raise ValueError(f"Unsupported weight dtype for {key}")
        start, end = t["data_offsets"]
        shape = tuple(t["shape"])
        if (
            not shape
            or any(type(d) is not int or d < 1 for d in shape)
            or not 0 <= start < end <= data_size
            or end - start != np.dtype(dtype).itemsize * prod(shape)
        ):
            raise ValueError(f"Invalid weight extent {key}")
        tensors[key[len(prefix) :]] = np.memmap(
            path, dtype, mode="r", offset=8 + size + start, shape=shape
        )
    return tensors


def fp32(x):
    if x.dtype == np.float32:
        return np.asarray(x)
    return (x.astype(np.int32) << 16).view(np.float32)


def validate(config):
    if (config.get("hidden_size"), config.get("intermediate_size")) not in (
        (1024, 3584),
        (2048, 6144),
    ):
        raise ValueError("Unsupported Qwen3.5 text dimensions")
    required = dict(
        model_type="qwen3_5_text",
        num_hidden_layers=24,
        head_dim=256,
        num_attention_heads=8,
        num_key_value_heads=2,
        vocab_size=VOCAB,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        linear_conv_kernel_dim=4,
        hidden_act="silu",
        attention_bias=False,
        attn_output_gate=True,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        layer_types=TYPES * 6,
    )
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError("Expected the Qwen3.5 0.8B or 2B text architecture")
    rope = config["rope_parameters"]
    if (rope["rope_theta"], rope["partial_rotary_factor"], rope["rope_type"]) != (
        1e7,
        0.25,
        "default",
    ):
        raise ValueError("Expected default quarter-width rotary embeddings")


def split_ab():
    c = Kernel([tensor("x", (1, 32))], [tensor("a", (1, 16)), tensor("b", (1, 16))])
    with c.loop(7, 16):
        c.load(1, 10)
        c.load(2, 10, 64)
        c.store(1, 11)
        c.store(2, 12)
        for ptr in (10, 11, 12):
            c.add(ptr, 4)
    return c.build("split_ab")


def compile_text(
    root,
    capacity=256,
    *,
    te=False,
    fused=False,
    narrow=False,
    compact=None,
    packed=None,
):
    if compact is not None:
        if compact not in ("w4", "w8", "head8") or packed is None or packed:
            raise ValueError("Expected a compact mode and empty weight map")
        from . import compact_te

        te = fused = True
        narrow = False
    if narrow:
        te = fused = True
    if fused and not te:
        raise ValueError("Fused decoder requires the TE path")
    shared = {} if fused else None
    cfg = json.loads((root / "config.json").read_text(encoding="utf8"))["text_config"]
    validate(cfg)
    width = cfg["hidden_size"]
    intermediate = cfg["intermediate_size"]
    if type(capacity) is not int or not 1 <= capacity <= cfg["max_position_embeddings"]:
        raise ValueError("Invalid context capacity")
    files = list(root.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError("Expected the original unsharded checkpoint")
    raw = read_weights(files[0])
    if raw[TABLE].shape != (VOCAB, width):
        raise ValueError("Embedding width differs from configuration")
    constants = {TABLE: raw[TABLE]}
    steps = []

    def emit(data, args, *outputs):
        steps.append(Step(data, tuple(args), outputs))
        return outputs[0]

    def weight(name, value):
        constants[name] = value
        return name

    def linear(src, key, dst):
        w = raw[key + ".weight"]
        if compact in ("w4", "w8"):
            return compact_te.project(
                emit, weight, src, w, dst, shared, packed, 4 if compact == "w4" else 8
            )
        if te:
            return qwen35_te.project(emit, weight, src, w, dst, shared=shared)
        n, k = w.shape
        return emit(kernels.projection(k, n), (src, weight(key + ".weight", w)), dst)

    def norm(src, key, shape, dst, offset=1):
        return emit(
            qwen35_fused.rms(shape) if fused else build_rms(shape),
            (src, weight(key, fp32(raw[key + ".weight"]) + offset)),
            dst,
        )

    def point(op, size, dst, *args):
        return emit(
            build_pointwise(op, (1, size), threaded=fused and size >= 32), args, dst
        )

    x = emit(kernels.lookup(VOCAB, width), ("token", TABLE), "embedding")
    for index, kind in enumerate(cfg["layer_types"]):
        p = f"layers.{index}."
        z = norm(x, p + "input_layernorm", (1, width), p + "input")
        if kind == "linear_attention":
            a = p + "linear_attn."
            qkv = linear(z, a + "in_proj_qkv", p + "qkv")
            gate = linear(z, a + "in_proj_z", p + "gate")
            ab = weight(
                p + "w_ab",
                np.concatenate(
                    [raw[a + "in_proj_" + s + ".weight"] for s in ("a", "b")]
                ),
            )
            emit(kernels.projection(width, 32), (z, ab), p + "ab")
            emit(split_ab(), (p + "ab",), p + "a", p + "b")
            beta = point("sigmoid", 16, p + "beta", p + "b")
            decay = emit(
                kernels.decay(),
                (
                    p + "a",
                    weight(p + "bias", fp32(raw[a + "dt_bias"])),
                    weight(p + "rate", -np.exp(fp32(raw[a + "A_log"]))),
                ),
                p + "decay",
            )
            conv_weight = raw[a + "conv1d.weight"]
            if conv_weight.shape != (6144, 1, 4):
                raise ValueError("Expected depthwise convolution")
            conv = weight(p + "conv", fp32(conv_weight)[:, 0, :])
            unit = weight("unit", np.full(128, 128**-0.5, np.float32))
            if fused:
                h = emit(
                    kernels.causal_conv(silu=True),
                    (qkv, conv),
                    p + "conv_silu",
                    p + "history",
                )
                emit(qwen35_fused.qkv_norm(), (h, unit), p + "qn", p + "kn", p + "v")
            else:
                h = emit(
                    kernels.causal_conv(), (qkv, conv), p + "convolved", p + "history"
                )
                qkv = point("silu", 6144, p + "activated", h)
                emit(kernels.split_qkv(), (qkv,), p + "q", p + "k", p + "v")
                # RMS with epsilon/d and a constant 1/sqrt(d) is L2 normalization.
                for label in ("q", "k"):
                    emit(
                        build_rms((16, 128), 1e-6 / 128),
                        (p + label, unit),
                        p + label + "n",
                    )
            h = emit(
                kernels.recurrent(unroll=8 if fused else 1),
                (p + "qn", p + "kn", p + "v", decay, beta),
                p + "delta",
                p + "state",
            )
            h = norm(h, a + "norm", (16, 128), p + "out_norm", 0)
            h = point("swiglu", 2048, p + "gated", gate, h)
            out = linear(h, a + "out_proj", p + "attn")
        else:
            a = p + "self_attn."
            q = linear(z, a + "q_proj", p + "q_pair")
            emit(kernels.split_gate(), (q,), p + "q", p + "gate")
            linear(z, a + "k_proj", p + "k")
            v = linear(z, a + "v_proj", p + "v")
            for label, heads in (("q", 8), ("k", 2)):
                u = norm(
                    p + label, a + label + "_norm", (1, heads, 256), p + label + "n"
                )
                emit(kernels.partial_rope(heads), (u, "phase"), p + label + "r")
            h = emit(
                build_attention(1, 8, 2, 256, capacity),
                (p + "qr", p + "kr", v, "position"),
                p + "context",
                p + "keys",
                p + "values",
            )
            gate = point("sigmoid", 2048, p + "sigmoid", p + "gate")
            h = point("mul", 2048, p + "gated", gate, h)
            out = linear(h, a + "o_proj", p + "attn")
        r = point("add", width, p + "skip", x, out)
        h = norm(r, p + "post_attention_layernorm", (1, width), p + "post")
        gate = linear(h, p + "mlp.gate_proj", p + "ff_gate")
        up = linear(h, p + "mlp.up_proj", p + "up")
        h = point("swiglu", intermediate, p + "ff", gate, up)
        h = linear(h, p + "mlp.down_proj", p + "down")
        x = point("add", width, p + "y", r, h)
    final = norm(x, "norm", (1, width), "final")
    if compact:
        compact_te.project(
            emit,
            weight,
            final,
            raw[TABLE],
            "logits",
            shared,
            packed,
            4 if compact == "w4" else 8,
        )
    elif te:
        qwen35_te.project(emit, weight, final, raw[TABLE], "logits", shared=shared)
    else:
        emit(kernels.projection(width, VOCAB), (final, TABLE), "logits")
    outputs = ("logits",)
    programs = {
        0: Program(steps, constants, outputs, plan(steps, constants, outputs), {})
    }
    if compact == "head8":
        return specialize(programs, tower_only=True)
    return specialize(programs) if narrow else programs


def specialize(programs, *, tower_only=False):
    """Replace only the known residual-split projection kernels, sharing weights."""
    if (
        set(programs) != {0}
        or "layers.0.conv_silu" not in programs[0].plan["allocation"]
    ):
        raise ValueError("Expected a fused Qwen3.5 program")
    p = programs[0]
    steps = []
    replaced = 0
    for step in p.steps:
        if ".te" in step.outputs[0]:
            n = _layout(step.data)[1][0][1].shape[-1]
            if step.data != qwen35_te.matmul(n):
                raise ValueError("Unknown projection schedule")
            step = Step(qwen35_te.matmul(n, narrow=True), step.inputs, step.outputs)
            replaced += 1
        steps.append(step)
    expected = {1024: 458, 2048: 916}[p.constants[TABLE].shape[1]]
    if tower_only:
        expected = expected * 336 // 458
    if replaced != expected or plan(steps, p.constants, p.outputs) != p.plan:
        raise ValueError("Unexpected projection count or tensor layout")
    return {0: Program(steps, p.constants, p.outputs, p.plan, p.blocks)}


def optimize(programs):
    """Fuse projection sums with residuals and eliminate temporary sigmoid gates."""
    p = programs[0]
    steps = []
    for step in p.steps:
        dst = step.outputs[0]
        if (
            dst.endswith((".skip", ".y"))
            and len(step.inputs) == 2
            and steps
            and steps[-1].outputs == (step.inputs[1],)
        ):
            prev = steps[-1]
            n = _layout(prev.data)[1][0][1].shape[-1]
            count = len(prev.inputs)
            if (
                all(".te" in src for src in prev.inputs)
                and prev.data == qwen35_te.reduce_tile(n, count)
                and step.data == build_pointwise("add", (1, n), threaded=True)
            ):
                steps[-1] = Step(
                    qwen35_te.reduce_tile(n, count, residual=True),
                    (*prev.inputs, step.inputs[0]),
                    step.outputs,
                )
                continue
        if (
            dst.endswith(".gated")
            and steps
            and steps[-1].outputs == (step.inputs[0],)
            and steps[-1].data == build_pointwise("sigmoid", (1, 2048), threaded=True)
            and step.data == build_pointwise("mul", (1, 2048), threaded=True)
        ):
            steps[-1] = Step(
                build_pointwise("sigmoid_mul", (1, 2048), threaded=True),
                (steps[-1].inputs[0], step.inputs[1]),
                step.outputs,
            )
            continue
        steps.append(step)
    if len(p.steps) - len(steps) != 54:
        raise ValueError("Expected 48 residuals and six gates in a narrow decoder")
    return {
        0: Program(
            steps, p.constants, p.outputs, plan(steps, p.constants, p.outputs), p.blocks
        )
    }


def parallel_attention(programs):
    """Upgrade exactly six known causal attention kernels without repacking weights."""
    from .qwen35_attention import decode_attention

    p = programs[0]
    steps = []
    count = 0
    for s in p.steps:
        if s.outputs[-1].endswith(".values"):
            capacity = _layout(s.data)[1][-1][1].shape[0]
            data = decode_attention(capacity)
            if s.data not in (data, build_attention(1, 8, 2, 256, capacity)):
                raise ValueError("Unknown Qwen GQA layout")
            s = Step(data, s.inputs, s.outputs)
            count += 1
        steps.append(s)
    if (
        count != 6
        or plan(
            steps,
            p.constants,
            p.outputs,
            separate_tiles=p.plan.get("separate_tiles", False),
        )
        != p.plan
    ):
        raise ValueError("Attention layout changed")
    return {0: Program(steps, p.constants, p.outputs, p.plan, p.blocks)}


class _DecodeInputs:
    """One contiguous upload for single-position linked decoding."""

    def __init__(self, device, capacity):
        self.table = rotary_table(capacity, 64, 0, 1e7)
        self.host = np.zeros(384, np.uint8)
        self.words = self.host.view(np.int32)
        self.phase = self.host[128:].view(np.float32).reshape(32, 2)
        self.region = device.allocate(self.host.nbytes)
        self.regions = {
            "token": self.region.slice(0, 4),
            "position": self.region.slice(64, 4),
            "phase": self.region.slice(128, 256),
        }

    def bind(self, pipe):
        if pipe.feeds.keys() != self.regions.keys():
            raise ValueError("Expected token, position and phase feeds")
        self.modules = []
        for name, (mod, arg) in pipe.feeds.items():
            tensor = mod.get_dev_input(arg)
            info = tensor.info
            shape, dtype = (
                ((1, 32, 2), np.float32) if name == "phase" else ((1,), np.int32)
            )
            if (
                tensor.buffer() is not self.regions[name]
                or info.shape != shape
                or info.dtype != dtype
                or not info.is_contiguous()
            ):
                raise ValueError("Unexpected single-position input layout")
            self.modules.append(mod)

    def upload(self, token, position):
        for mod in self.modules:
            mod.sync()
        self.words[0] = token
        self.words[16] = position
        self.phase[:] = self.table[position]
        self.region.copy_from_host(self.host)


class TextModel:
    def __init__(
        self,
        programs,
        device=0,
        *,
        group_size=None,
        chunk_size=1,
        linked=False,
        paired=None,
        wide=None,
        resident=None,
        linear_wide=None,
        history=False,
        link_prefill=None,
        strided=True,
        split_rms=False,
        wide_pack=True,
        shared_scores=True,
        burst=True,
        shared_dots=True,
        history_columns=True,
        wide_swiglu=True,
        wide_norm=True,
        te_controls=False,
        dual=True,
        fused_update=True,
        reuse_code=True,
        paired_conv=False,
        wide_io=True,
        staged=True,
        indexed=True,
        batched_history=False,
        half_history=False,
        vp_history=False,
        vp_update=False,
        vp_attention=False,
        early_vp=False,
        wide_history=True,
        interleaved=True,
        grouped_attention=True,
        tiled_scores=None,
        residual_sums=True,
        grouped_packs=True,
        stream_projections=True,
        stream_mlp=True,
        overlap=True,
        suppress_eos=False,
        trim_mlp=True,
        packed_inputs=True,
        packed_cache=True,
        packed_norm=True,
        final_sums=True,
        normalized_rope=True,
        projected_split=True,
        projected_conv=True,
        packed_gate=True,
        packed_mlp=True,
        row_head=False,
        paired_mlp=None,
        paired_qkv=None,
        combined=None,
        unit_norm=True,
        normalized_conv=True,
        ring_conv=False,
        normalized_gate=True,
        two_rows=False,
        scaled_rows=False,
        scaled_linear=False,
    ):
        if set(programs) != {0} or programs[0].outputs != ("logits",):
            raise ValueError("Expected a Qwen text program")
        if split_rms:
            from .qwen35_rms import upgrade as split_norms

            programs = split_norms(programs)
        keys = [
            info
            for step in programs[0].steps
            if step.outputs[-1].endswith(".values")
            for name, info in _layout(step.data)[1]
            if name == "keys"
        ]
        if len(keys) != 6 or len({info.shape for info in keys}) != 1:
            raise ValueError("Expected all six attention caches")
        self.capacity = keys[0].shape[0]
        if early_vp and not (vp_update and vp_attention):
            raise ValueError("Early VP requires both VP update and VP attention")
        self.shared_scores = False
        if linked and shared_scores:
            from .qwen35_attention import decode_attention
            from .qwen35_scores import upgrade as share_scores

            if any(
                s.data == decode_attention(self.capacity) for s in programs[0].steps
            ):
                programs = share_scores(
                    programs,
                    self.capacity,
                    grouped=grouped_attention,
                    vp_attention=vp_attention,
                    early_vp=early_vp,
                )
                self.shared_scores = True
        if vp_attention and (not self.shared_scores or not vp_history or tiled_scores):
            raise ValueError(
                "VP attention requires linked VP history and replaces tiled scores"
            )
        # The vocabulary projection may span hundreds of steps. Only skip
        # the final norm and its consumers when updating the prefix caches.
        steps = programs[0].steps
        starts = [i for i, s in enumerate(steps) if s.outputs == ("final",)]
        if len(starts) != 1 or not 0 < starts[0] < len(steps) - 1:
            raise ValueError("Missing or ambiguous final norm")
        self.tail = len(steps) - starts[0]
        self.fused = "layers.0.conv_silu" in programs[0].plan["allocation"]
        if (
            type(chunk_size) is not int
            or chunk_size not in (1, *qwen35_te.CHUNKS)
            or (chunk_size > 1 and not self.fused)
        ):
            raise ValueError("Invalid prefill chunk size or program")
        if vp_update and not vp_history:
            raise ValueError("VP update requires VP history")
        if vp_history and not half_history:
            raise ValueError("VP history requires FP16 history")
        if half_history and not (batched_history and wide_history):
            raise ValueError("Half history requires wide batched updates")
        if batched_history and not history:
            raise ValueError("Batched history requires history")
        self.batched_history = batched_history
        self.history = history
        if history:
            from .qwen35_history import upgrade as expand_history

            programs = expand_history(
                programs,
                self.capacity,
                shared=shared_dots,
                columns=shared_dots and history_columns,
                fused=shared_dots and history_columns and fused_update,
                batched=batched_history,
                wide=batched_history and wide_history,
                half=half_history,
                vp=vp_history,
                vp_update=vp_update,
                early_vp=early_vp,
            )
        self.paired = linked if paired is None else paired
        if self.paired:
            from .qwen35_pairs import upgrade

            programs = upgrade(programs, wide_norm=wide_norm, unit_norm=unit_norm)
        self.wide = linked if wide is None else wide
        if self.wide:
            from .qwen35_wide import upgrade as widen

            programs = widen(
                programs,
                wide_pack=wide_pack,
                wide_swiglu=wide_swiglu,
                interleaved=interleaved,
            )
        self.resident = linked if resident is None else resident
        if self.resident:
            from .qwen35_layout import pin_operands

            programs = pin_operands(programs, strided=strided, burst=burst and strided)
        self.linear_wide = linked if linear_wide is None else linear_wide
        if self.linear_wide:
            from .qwen35_wide import upgrade_linear

            programs = upgrade_linear(
                programs,
                paired_conv=paired_conv,
                wide_io=wide_io,
                interleaved=interleaved,
            )
        if projected_split and self.linear_wide and self.wide and wide_io:
            from .qwen35_wide import fuse_split

            programs = fuse_split(programs)
        if (
            normalized_rope
            and self.linear_wide
            and wide_io
            and self.paired
            and wide_norm
        ):
            from .qwen35_rope import fuse as fuse_rope

            programs = fuse_rope(programs)
        if te_controls:
            from .qwen35_controls import upgrade as project_controls

            programs = project_controls(programs)
        if residual_sums and split_rms and self.wide:
            from .qwen35_rms import fuse_residuals

            programs = fuse_residuals(programs, final=final_sums)
        if grouped_packs and self.wide and wide_pack:
            from .qwen35_wide import group_down_packs

            programs = group_down_packs(programs)
        if packed_norm and split_rms and self.wide and wide_pack:
            from .qwen35_rms import fuse_packing

            programs = fuse_packing(programs)
        if projected_conv and self.linear_wide and interleaved and self.wide:
            from .qwen35_conv import fuse as fuse_conv

            programs = fuse_conv(programs)
        if packed_gate and self.linear_wide and interleaved and self.wide and wide_pack:
            from .qwen35_gate import fuse as fuse_gate

            programs = fuse_gate(programs)
        if (
            packed_mlp
            and grouped_packs
            and interleaved
            and self.wide
            and wide_pack
            and wide_swiglu
        ):
            from .qwen35_mlp import fuse as fuse_mlp

            programs = fuse_mlp(programs)
        if paired_mlp is not None:
            from .qwen35_paired_mlp import upgrade as pair_mlp

            if not (linked and packed_mlp and self.resident):
                raise ValueError("Paired MLP requires linked resident packed decoding")
            with np.load(paired_mlp, allow_pickle=False) as tiles:
                programs = pair_mlp(programs, tiles)
        if paired_qkv is not None:
            from .qwen35_paired_qkv import upgrade as pair_qkv

            if not (linked and self.resident and projected_conv and packed_gate):
                raise ValueError(
                    "Paired QKV requires linked resident projected convolution and packed gates"
                )
            with np.load(paired_qkv, allow_pickle=False) as tiles:
                programs = pair_qkv(programs, tiles)
        if combined is not None:
            from .qwen35_combined import upgrade as combine

            with np.load(combined, allow_pickle=False) as tiles:
                programs = combine(programs, tiles)
        if (
            normalized_conv
            and projected_conv
            and unit_norm
            and self.linear_wide
            and interleaved
            and self.wide
        ):
            from .qwen35_conv import fuse_norm

            programs = fuse_norm(programs, ring=ring_conv)
        if (
            normalized_gate
            and packed_gate
            and self.linear_wide
            and interleaved
            and self.wide
            and wide_pack
        ):
            from .qwen35_gate import fuse_norm as fuse_gate_norm

            programs = fuse_gate_norm(programs)
        if row_head:
            from .qwen35_row import upgrade as upgrade_head

            if not (linked and self.wide and self.resident):
                raise ValueError(
                    "Single-row head requires linked wide resident decoding"
                )
            programs = upgrade_head(programs)
            self.tail = len(programs[0].steps) - next(
                i for i, s in enumerate(programs[0].steps) if s.outputs == ("final",)
            )
        self.dual = dual
        self.reuse_code = reuse_code
        self.staged = staged
        self.indexed = indexed and staged
        self.stream_projections = staged and stream_projections
        self.stream_mlp = self.stream_projections and stream_mlp
        self.trim_mlp = self.stream_mlp and trim_mlp
        self.overlap = (
            self.stream_projections and self.resident and burst and strided and overlap
        )
        self.tiled_scores = (
            self.capacity
            if self.shared_scores
            and not vp_attention
            and grouped_attention
            and (vp_history if tiled_scores is None else tiled_scores)
            else None
        )
        self.packed_inputs = linked and packed_inputs
        self.packed_cache = (
            linked and packed_cache and programs[0].constants[TABLE].shape[1] == 1024
        )
        self.ring_conv = False
        if ring_conv:
            from .qwen35_conv import normalized_conv as conv_blob

            rings = {conv_blob(ring=True, paired=b) for b in (False, True)}
            if sum(s.data in rings for s in programs[0].steps) != 18:
                raise ValueError("Expected 18 normalized ring convolutions")
            self.ring_conv = True
        self.decode_inputs = None
        self.greedy = None
        self.suppress_eos = suppress_eos
        self.linked = linked
        self.link_prefill = linked if link_prefill is None else link_prefill
        if self.link_prefill and not linked:
            raise ValueError("Linked prefill requires linked decoding")
        self.chunk_size = chunk_size
        self.chunk = None
        default_group = MAX_GROUP_SIZE if self.fused else 1
        self.group_size = default_group if group_size is None else group_size
        if (
            type(self.group_size) is not int
            or not 1 <= self.group_size <= MAX_GROUP_SIZE
        ):
            raise ValueError("Invalid launch group size")
        self.alternate_reads = scaled_linear and self.trim_mlp
        self.stream_prefill = scaled_linear and self.trim_mlp
        self.prefill_steps = None
        scaled_rows = scaled_rows or scaled_linear
        if two_rows or scaled_rows:
            from .qwen35_two_rows import fold

            if not scaled_rows:
                self.prefill_steps = programs[0].steps
            programs = {
                0: fold(programs[0], scaled_rows=scaled_rows, linear=scaled_linear)
            }
        self.session = Session(programs, device)
        self.position = 0

    def reset(self):
        self.position = 0
        self.session.reset()

    def bind(self, *, chunks=True):
        if 0 not in self.session.pipelines:
            if self.packed_cache:
                self.session.bind_cache()
            inputs = (
                _DecodeInputs(self.session.option.manager.device, self.capacity)
                if self.packed_inputs
                else None
            )
            pipe = self.session._bind(
                self.session.variants[0],
                feed_regions=inputs.regions if inputs else None,
            )
            if inputs is not None:
                inputs.bind(pipe)
            self.decode_inputs = inputs
            self.session.pipelines[0] = pipe
        if chunks and self.chunk_size > 1 and self.chunk is None:
            from .qwen35_prefill import Prefill

            self.chunk = Prefill(
                self.session,
                self.tail,
                self.group_size,
                self.chunk_size,
                linked=self.link_prefill,
                dual=self.dual,
                reuse=self.reuse_code,
                staged=self.staged,
                indexed=self.indexed,
                original_steps=self.prefill_steps,
                stream=self.stream_prefill,
            )

        pipe = self.session.pipelines[0]
        if self.linked and pipe.linked is None:
            from .xh2_link import Linked

            pipe.linked = Linked(
                [s.data for s in self.session.variants[0].steps],
                pipe.modules,
                dual=self.dual,
                reuse=self.reuse_code,
                staged=self.staged,
                indexed=self.indexed,
                stream_projections=self.stream_projections,
                stream_mlp=self.stream_mlp,
                trim_mlp=self.trim_mlp,
            )
        if self.link_prefill and self.tail not in pipe.prefixes:
            from .xh2_link import Linked

            pipe.prefixes[self.tail] = Linked(
                [s.data for s in self.session.variants[0].steps[: -self.tail]],
                pipe.modules[: -self.tail],
                dual=self.dual,
                reuse=self.reuse_code,
                staged=self.staged,
                indexed=self.indexed,
                stream_projections=self.stream_projections,
                stream_mlp=self.stream_mlp,
                trim_mlp=self.trim_mlp,
            )

    @staticmethod
    def _feeds(token, pos):
        return dict(
            token=np.array([token], np.int32),
            position=np.array([pos], np.int32),
            phase=rotary_table(1, 64, pos, 1e7),
        )

    def prefill(self, ids):
        if self.position + len(ids) > self.capacity or any(
            type(t) is not int or not 0 <= t < VOCAB for t in ids
        ):
            raise ValueError("Invalid prefill tokens")
        n = self.chunk_size
        end = len(ids) // n * n if n > 1 else 0
        if n > 1 and len(ids) - end >= qwen35_te.CHUNK:
            end = len(ids)
        if end:
            self.bind()
            for j in range(0, end, n):
                width = min(n, end - j)
                self.chunk.run(
                    [self._feeds(ids[j + i], self.position + i) for i in range(width)]
                )
                self.position += width
        for token in ids[end:]:
            self.forward(token, logits=False)

    def forward(self, token, *, logits=True):
        if (
            type(token) is not int
            or not 0 <= token < VOCAB
            or self.position >= self.capacity
        ):
            raise ValueError("Invalid token or context exhausted")
        self.bind(chunks=False)
        pipe = self.session.pipelines[0]
        feeds = self._feeds(token, self.position)
        pipe.run(
            feeds, skip_tail=0 if logits else self.tail, group_size=self.group_size
        )
        self.position += 1
        return pipe.read("logits")[0] if logits else None

    def bind_greedy(self):
        if not self.linked or not self.wide:
            raise ValueError("Device greedy selection requires linked wide decoding")
        if self.greedy is None:
            from .qwen35_greedy import Greedy
            from .xh2_link import Linked, Segmented

            self.bind(chunks=False)
            self.greedy = Greedy(
                self.session,
                linker=Segmented if self.batched_history else Linked,
                overlap=self.overlap,
                suppress_eos=self.suppress_eos,
                tiled_capacity=self.tiled_scores,
                dual=self.dual,
                reuse=self.reuse_code,
                staged=self.staged,
                indexed=self.indexed,
                stream_projections=self.stream_projections,
                stream_mlp=self.stream_mlp,
                trim_mlp=self.trim_mlp,
                alternate_reads=self.alternate_reads,
            )

    def next_token(self, token):
        if (
            type(token) is not int
            or not 0 <= token < VOCAB
            or self.position >= self.capacity
        ):
            raise ValueError("Invalid token or context exhausted")
        self.bind_greedy()
        if self.decode_inputs is not None:
            self.decode_inputs.upload(token, self.position)
        else:
            pipe = self.session.pipelines[0]
            for name, value in self._feeds(token, self.position).items():
                mod, arg = pipe.feeds[name]
                mod.set_input(arg, value)
        output = self.greedy.run(self.position)
        self.position += 1
        return output

    def generate(self, ids, count, *, device_greedy=False):
        if (
            not ids
            or type(count) is not int
            or count < 1
            or any(type(t) is not int or not 0 <= t < VOCAB for t in ids)
            or self.position + len(ids) + count - 1 > self.capacity
        ):
            raise ValueError("Invalid token count or context exceeded")
        self.prefill(ids[:-1])
        token = ids[-1]
        for _ in range(count):
            token = (
                self.next_token(token)
                if device_greedy
                else int(self.forward(token).argmax())
            )
            yield token
            if token in (248044, 248046):
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    build = subs.add_parser("compile")
    build.add_argument("root", type=Path)
    build.add_argument("-o", type=Path, required=True)
    build.add_argument("--capacity", type=int, default=256)
    build.add_argument(
        "--compact",
        choices=("w4", "w8", "head8"),
        help="Pack all TE weights or only the vocabulary projection",
    )
    build.add_argument(
        "--narrow",
        action="store_true",
        help="Use fused decoder with four-row tensor operations",
    )
    upgrade = subs.add_parser("specialize")
    upgrade.add_argument("path", type=Path)
    upgrade.add_argument("-o", type=Path, required=True)
    fuse = subs.add_parser("optimize")
    fuse.add_argument("path", type=Path)
    fuse.add_argument("-o", type=Path, required=True)
    scheduler = subs.add_parser("schedule")
    scheduler.add_argument("path", type=Path)
    scheduler.add_argument("-o", type=Path, required=True)
    build.add_argument(
        "--te", action="store_true", help="Use residual-split G32E8 projections"
    )
    build.add_argument(
        "--fused",
        action="store_true",
        help="Use fused TE kernels and grouped execution",
    )
    run = subs.add_parser("run")
    run.add_argument("path", type=Path)
    run.add_argument("tokenizer", type=Path)
    run.add_argument("prompt")
    run.add_argument("--device", type=int, default=0)
    run.add_argument(
        "--second-device", type=int, help="Relay the remaining layers to this card"
    )
    run.add_argument("--split-after", type=int, default=12)
    run.add_argument("--count", type=int, default=4)
    run.add_argument("--group-size", type=int)
    run.add_argument(
        "--split-rms",
        action="store_true",
        help="Reduce hidden RMSNorm in stripes (0.8B only, changes FP32 rounding)",
    )
    run.add_argument(
        "--te-controls",
        action="store_true",
        help="Use G32E8 DeltaNet controls (0.8B, changes rounding)",
    )
    run.add_argument(
        "--batched-history",
        action="store_true",
        help="Use FP32 fused multiply-add for short history (changes rounding)",
    )
    run.add_argument("--linked", action="store_true")
    run.add_argument("--row-head", action="store_true")
    run.add_argument(
        "--combined",
        type=Path,
        help="Experimental calibrated output and down projections, changes scores",
    )
    run.add_argument(
        "--paired-qkv",
        type=Path,
        help="Experimental calibrated QK and value/gate weights, changes scores",
    )
    run.add_argument(
        "--paired-mlp",
        type=Path,
        help="Experimental calibrated gate/up weights for this 0.8B model, changes scores",
    )
    run.add_argument(
        "--scaled-linear",
        action="store_true",
        help="Extend scaled rows to the 18 DeltaNet layers (requires ring convolution and TE controls)",
    )
    run.add_argument(
        "--scaled-rows",
        action="store_true",
        help="Fold and rescale 0.8B projections in both prefill and decode (changes rounding)",
    )
    run.add_argument(
        "--two-rows",
        action="store_true",
        help="Fold residual-weight products in the 0.8B decoder (changes rounding)",
    )
    run.add_argument(
        "--ring-conv",
        action="store_true",
        help="Rotate the three convolution history slots on the 0.8B decoder",
    )
    run.add_argument("--device-greedy", action="store_true")
    run.add_argument(
        "--history",
        action="store_true",
        help="Use linked short-context delta history (changes FP32 rounding)",
    )
    run.add_argument("--parallel-attention", action="store_true")
    run.add_argument(
        "--half-history",
        action="store_true",
        help="Store DeltaNet keys and updates in FP16 (implies batched history, changes results)",
    )
    run.add_argument(
        "--vp-history",
        action="store_true",
        help="Use XH2 vector history dots (implies FP16 history, changes rounding, capacity must be a multiple of 16 up to 256)",
    )
    run.add_argument(
        "--vp-attention",
        action="store_true",
        help="Experimental FP16 VP grouped attention, implies VP history, capacity 256",
    )
    run.add_argument(
        "--vp-update",
        action="store_true",
        help="Use VP weighted histories with 256-row capacity",
    )
    run.add_argument(
        "--early-vp",
        action="store_true",
        help="Start VP attention at position 8 and weighted history at 14 (changes rounding)",
    )
    args = parser.parse_args()
    if args.action == "run":
        args.vp_update |= args.early_vp
        args.vp_attention |= args.early_vp
        args.vp_history |= args.vp_update or args.vp_attention
        args.half_history |= args.vp_history
    if args.action == "run" and args.half_history and args.second_device is not None:
        parser.error("--half-history requires a single device")
    if args.action == "compile":
        packed = {}
        if args.compact and args.narrow:
            parser.error("--compact already selects a narrow schedule")
        save(
            compile_text(
                args.root,
                args.capacity,
                te=args.te or args.fused,
                fused=args.fused,
                narrow=args.narrow,
                compact=args.compact,
                packed=packed,
            ),
            args.o,
            packed=packed,
        )
    elif args.action == "specialize":
        save(specialize(load(args.path)), args.o)
    elif args.action == "optimize":
        save(optimize(load(args.path)), args.o)
    elif args.action == "schedule":
        from .qwen35_schedule import schedule

        packed = {}
        save(schedule(load(args.path, packed=packed)), args.o, packed=packed)
    else:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(args.tokenizer))
        programs = load(args.path)
        args.batched_history |= args.half_history
        args.history |= args.batched_history
        args.linked |= (
            args.history
            or args.two_rows
            or args.scaled_rows
            or args.scaled_linear
            or args.ring_conv
            or args.row_head
            or args.paired_mlp is not None
            or args.paired_qkv is not None
            or args.combined is not None
            or args.device_greedy
            or args.split_rms
            or args.te_controls
        )
        if args.parallel_attention or args.linked:
            programs = parallel_attention(programs)
        if args.second_device is None:
            model = TextModel(
                programs,
                args.device,
                group_size=args.group_size,
                linked=args.linked,
                history=args.history,
                batched_history=args.batched_history,
                half_history=args.half_history,
                vp_history=args.vp_history,
                vp_update=args.vp_update,
                vp_attention=args.vp_attention,
                early_vp=args.early_vp,
                ring_conv=args.ring_conv,
                two_rows=args.two_rows,
                scaled_rows=args.scaled_rows,
                scaled_linear=args.scaled_linear,
                row_head=args.row_head,
                paired_mlp=args.paired_mlp,
                paired_qkv=args.paired_qkv,
                combined=args.combined,
                split_rms=args.split_rms,
                te_controls=args.te_controls,
            )
        else:
            from .qwen35_split import SplitModel

            if args.linked:
                parser.error("Linked decoding requires a single device")
            if args.group_size is not None:
                parser.error("Layer split uses the default group size")
            model = SplitModel(
                programs, (args.device, args.second_device), args.split_after
            )
        ids = tok.encode(args.prompt, add_special_tokens=False).ids
        options = {"device_greedy": True} if args.device_greedy else {}
        new = list(model.generate(ids, args.count, **options))
        print(tok.decode(new))
