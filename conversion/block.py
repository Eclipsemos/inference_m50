"""A dense, pre-norm XH2 decoder block. Only endpoints cross the host boundary."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from inference import xh2_runtime as rt
from .attention import build_attention
from .norms import build_rms, build_rope, rotary_table
from .pointwise import build_pointwise
from .quant_linear import Weights, build_linear
from .xh2_scalar import shape_size

FOLDED_PORTS = frozenset(("te_folded", "te_folded_1", "te_folded_2", "te_folded_3"))
PADDED_PORTS = frozenset(("te_padded", "te_padded_1", "te_padded_2", "te_padded_3"))
ZERO_PADDED_PORTS = PADDED_PORTS | FOLDED_PORTS
CACHE_PORTS = frozenset(("keys", "values", "delta_state", "conv_state"))


@dataclass(frozen=True)
class Config:
    heads: int
    kv_heads: int
    dim: int
    intermediate: int
    capacity: int
    bits: int = 4
    group: int = 32
    theta: float = 10000.0
    epsilon: float = 1e-6
    qk_norm: bool = True

    def __post_init__(self):
        for dim in (
            self.heads,
            self.kv_heads,
            self.dim,
            self.intermediate,
            self.capacity,
        ):
            shape_size((dim,))
        if self.heads % self.kv_heads or self.dim % 2 or type(self.qk_norm) is not bool:
            raise ValueError("Invalid attention configuration")
        if (
            type(self.group) is not int
            or not 1 <= self.group <= 1024
            or type(self.bits) is not int
            or self.bits not in (4, 8)
        ):
            raise ValueError("Invalid block quantization")
        if (
            not isfinite(self.theta)
            or self.theta <= 0
            or not 1e-37 <= self.epsilon <= 1
        ):
            raise ValueError("Invalid theta or epsilon")

    @property
    def hidden(self):
        return self.dim * self.heads

    def shapes(self):
        h = self.hidden
        kv = self.dim * self.kv_heads
        ff = self.intermediate
        shapes = dict(
            pre=(h,),
            post=(h,),
            q=(h, h),
            k=(h, kv),
            v=(h, kv),
            o=(h, h),
            gate=(h, ff),
            up=(h, ff),
            down=(ff, h),
        )
        if self.qk_norm:
            shapes.update(q_norm=(self.dim,), k_norm=(self.dim,))
        return shapes

    def pack(self, weights):
        if set(weights) != set(self.shapes()):
            raise ValueError("Missing or extra block weights")
        result = {}
        for name, shape in self.shapes().items():
            value = weights[name]
            if (
                value.shape != shape
                or value.dtype != np.float32
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid weight {name}, expected FP32 {shape}")
            if len(shape) == 1:
                result[name] = value.copy()
            else:
                w = Weights.quantize(value, self.bits, self.group)
                result[name + ".weight"] = w.packed
                result[name + ".scale"] = w.scales
        return result


@dataclass(frozen=True)
class Step:
    data: bytes
    inputs: tuple
    outputs: tuple


def lower_block(cfg, tokens):
    """Emit the ordered HMM kernels for one static chunk length."""
    if type(tokens) is not int or not 1 <= tokens <= cfg.capacity:
        raise ValueError("Invalid token count")
    t, h, d = tokens, cfg.hidden, cfg.dim
    hidden = (t, h)
    shapes = cfg.shapes()
    steps = []

    def emit(data, inputs, *outputs):
        steps.append(Step(data, tuple(inputs), outputs))

    def linear(src, weight, out):
        data = build_linear(t, *shapes[weight], cfg.bits, cfg.group)
        emit(data, (src, weight + ".weight", weight + ".scale"), out)

    emit(build_rms(hidden, cfg.epsilon), ("x", "pre"), "normalized")
    for name, heads in (("q", cfg.heads), ("k", cfg.kv_heads), ("v", cfg.kv_heads)):
        val = name + "_raw"
        linear("normalized", name, val)
        if name == "v":
            continue
        if cfg.qk_norm:
            emit(
                build_rms((t, heads, d), cfg.epsilon),
                (val, name + "_norm"),
                name + "_unit",
            )
            val = name + "_unit"
        emit(build_rope(t, heads, d), (val, "phase"), name + "_rot")
    emit(
        build_attention(t, cfg.heads, cfg.kv_heads, d, cfg.capacity),
        ("q_rot", "k_rot", "v_raw", "position"),
        "context",
        "keys",
        "values",
    )
    linear("context", "o", "projected")
    emit(build_pointwise("add", hidden), ("x", "projected"), "residual")
    emit(build_rms(hidden, cfg.epsilon), ("residual", "post"), "ff")
    linear("ff", "gate", "gated")
    linear("ff", "up", "expanded")
    emit(
        build_pointwise("swiglu", (t, cfg.intermediate)),
        ("gated", "expanded"),
        "activated",
    )
    linear("activated", "down", "contracted")
    emit(build_pointwise("add", hidden), ("residual", "contracted"), "y")
    return steps


def view(tensor, info):
    # Only a contiguous reshape is allowed. Preserve byte size and element type.
    src = tensor.info
    if src == info:
        return tensor
    if not (
        src.is_contiguous()
        and info.is_contiguous()
        and src.dtype == info.dtype
        and src.logical == info.logical == src.size == info.size
    ):
        raise ValueError("Incompatible device view")
    return rt.Tensor(info, tensor.buffer())


class Pipeline:
    """Bind adjacent kernels to shared device tensors and execute synchronously."""

    def __init__(
        self, steps, option, constants, state, *, slots=None, feed_regions=None
    ):
        self.modules = []
        self.prepared = True
        self.linked = None
        self.prefixes = {}
        self.feeds = {}
        self.values = {}
        cleared = set()
        for step in steps:
            mod = rt.load_bytes(step.data, option)
            for (arg, info), name in zip(mod.inputs.items(), step.inputs, strict=True):
                if name in self.values:
                    mod.set_dev_input(arg, view(self.values[name], info))
                    continue
                elif name in state:
                    mod.set_dev_input(arg, view(state[name], info))
                else:
                    if name in constants:
                        mod.set_input(arg, constants[name])
                        state[name] = mod.get_dev_input(arg)
                    else:
                        if feed_regions is not None:
                            mod.set_dev_input(arg, rt.Tensor(info, feed_regions[name]))
                        self.feeds[name] = (mod, arg)
                self.values[name] = mod.get_dev_input(arg)
            for (arg, info), name in zip(
                mod.outputs.items(), step.outputs, strict=True
            ):
                if name in self.values:
                    raise ValueError(f"Redefined tensor {name}")
                if name in state:
                    mod.set_dev_output(arg, view(state[name], info))
                elif slots and name in slots:
                    mod.set_dev_output(arg, rt.Tensor(info, slots[name]))
                self.values[name] = mod.get_dev_output(arg)
                if arg in ZERO_PADDED_PORTS:
                    buf = self.values[name].buffer()
                    if (buf.ipu, buf.size) not in cleared:
                        buf.zero()
                        cleared.add((buf.ipu, buf.size))
                if arg in CACHE_PORTS and name not in state:
                    state[name] = self.values[name]
                    state[name].set_zero()
            self.modules.append(mod)

    def run(self, feeds, *, skip_tail=0, group_size=1):
        if type(skip_tail) is not int or not 0 <= skip_tail < len(self.modules):
            raise ValueError("Invalid execution prefix")
        if type(group_size) is not int or not 1 <= group_size <= rt.MAX_GROUP_SIZE:
            raise ValueError("Invalid launch group size")
        if set(feeds) != set(self.feeds):
            raise ValueError("Missing or extra graph inputs")
        for name, (mod, arg) in self.feeds.items():
            mod.set_input(arg, feeds[name])
        linked = self.prefixes.get(skip_tail) if skip_tail else self.linked
        if linked is not None:
            linked.run()
            return
        active = self.modules[: len(self.modules) - skip_tail]
        if group_size == 1:
            for mod in active:
                mod.run(sync=True)
        else:
            for group in launch_groups(active, group_size):
                rt.run_group(group, prepared=self.prepared)

    def read(self, name):
        value = self.values[name]
        data = value.info.host()
        value.buffer().copy_to_host(data.base)
        return data


def launch_groups(modules, limit):
    """Keep core count and execution engine constant within a bounded group."""
    if type(limit) is not int or not 1 <= limit <= rt.MAX_GROUP_SIZE:
        raise ValueError("Invalid launch group size")
    start = 0
    while start < len(modules):
        end = start + 1
        while (
            end < min(start + limit, len(modules))
            and modules[end].cores == modules[start].cores
            and modules[end].generated_te == modules[start].generated_te
        ):
            end += 1
        yield modules[start:end]
        start = end


class DecoderBlock:
    def __init__(self, config, weights, device=0):
        self.config = config
        self.constants = config.pack(weights)
        self.option = rt.Option(device)
        self.pipelines = {}
        self.state = {}
        self.position = 0

    def reset(self):
        self.position = 0

    def __call__(self, x):
        t = len(x)
        cfg = self.config
        if (
            not 1 <= t <= cfg.capacity - self.position
            or x.shape != (t, cfg.hidden)
            or x.dtype != np.float32
        ):
            raise ValueError("Invalid input or block capacity exceeded")
        if t not in self.pipelines:
            self.pipelines[t] = Pipeline(
                lower_block(cfg, t), self.option, self.constants, self.state
            )
        p = self.pipelines[t]
        p.run(
            dict(
                x=x,
                phase=rotary_table(t, cfg.dim, self.position, cfg.theta),
                position=np.array([self.position], np.int32),
            )
        )
        out = p.read("y")
        self.position += t
        return out
