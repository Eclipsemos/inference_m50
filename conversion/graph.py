"""Static XH2 graph IR, topological lowering, tensor checks and lifetime planning."""

from dataclasses import dataclass
from graphlib import TopologicalSorter, CycleError

import numpy as np

from inference.hmm import _Reader, _graph
from inference.xh2_runtime import Info
from .block import (
    CACHE_PORTS,
    ZERO_PADDED_PORTS,
    FOLDED_PORTS,
    Config,
    Step,
    lower_block,
)
from .build_te import build_shape
from .norms import build_rms, build_rope, build_softmax
from .pointwise import build_pointwise, BINARY, UNARY
from .quant_linear import build_linear, Weights
from .xh2_scalar import shape_size


@dataclass
class Program:
    steps: list
    constants: dict
    outputs: tuple
    plan: dict
    blocks: dict


def _layout(data):
    graph = _graph(_Reader(data, 0, len(data)))
    sizes = iter(graph["mem_usage"]["inout"])
    return [
        [(t["name"], Info.parse(t, next(sizes))) for t in graph[key]]
        for key in ("input", "output")
    ]


def plan(steps, constants, outputs, *, separate_tiles=False):
    """Validate final port types and assign disjoint lifetimes to physical slots."""
    infos = {}
    last = {}
    first = {}
    feeds = set()
    cache = set()
    padded = {}
    for i, step in enumerate(steps):
        inputs, results = _layout(step.data)
        for name, (_, info) in zip(step.inputs, inputs, strict=True):
            if name not in infos:
                infos[name] = info
                if name in constants:
                    value = constants[name]
                    if value.shape != info.shape or value.dtype != info.dtype:
                        raise ValueError(f"Wrong constant {name}")
                else:
                    feeds.add(name)
            prev = infos[name]
            if prev != info and not (
                prev.dtype == info.dtype
                and prev.size == prev.logical == info.logical == info.size
                and info.is_contiguous()
                and prev.is_contiguous()
            ):
                raise ValueError(f"Invalid input layout {name}")
            last[name] = i
        for name, (port, info) in zip(step.outputs, results, strict=True):
            if name in infos or name in constants:
                raise ValueError(f"Redefined output {name}")
            infos[name] = info
            if port in ZERO_PADDED_PORTS:
                padded[name] = "folded" if port in FOLDED_PORTS else "standard"
            if port in CACHE_PORTS:
                cache.add(name)
            else:
                first[name] = last[name] = i
    if (
        not steps
        or not outputs
        or not set(outputs) <= first.keys()
        or not set(constants) <= infos.keys()
    ):
        raise ValueError("Invalid program outputs or unused constants")
    for name in outputs:
        last[name] = len(steps)
    sizes = []
    ends = []
    alloc = {}
    pad_slots = {}
    # Prevent small, long-lived vocabulary shards from pinning entire TE tiles.
    tile_bytes = 8 * 1024 * 1024
    for name, start in first.items():
        n = infos[name].size
        # Keep zero-filled input padding isolated from all other writers.
        free = [
            j
            for j, end in enumerate(ends)
            if end < start
            and pad_slots.get(j) == padded.get(name)
            and (not separate_tiles or (sizes[j] >= tile_bytes) == (n >= tile_bytes))
        ]
        if free:
            slot = min(free, key=lambda j: abs(sizes[j] - n))
            sizes[slot] = max(sizes[slot], n)
            ends[slot] = last[name]
        else:
            slot = len(sizes)
            sizes.append(n)
            ends.append(last[name])
            if name in padded:
                pad_slots[slot] = padded[name]
        alloc[name] = dict(slot=slot, first=start, last=last[name], size=n)
    live = max(
        sum(a["size"] for a in alloc.values() if a["first"] <= i <= a["last"])
        for i in range(len(steps))
    )
    return dict(
        **({"separate_tiles": True} if separate_tiles else {}),
        steps=len(steps),
        feeds=sorted(feeds),
        cache=sorted(cache),
        slots=sizes,
        allocation=alloc,
        naive_bytes=sum(a["size"] for a in alloc.values()),
        arena_bytes=sum((n + 63) & ~63 for n in sizes),
        peak_live_bytes=live,
        cache_bytes=sum(infos[n].size for n in cache),
        constant_bytes=sum(v.nbytes for v in constants.values()),
    )


def _ordered(spec):
    inputs = spec["inputs"]
    nodes = spec["nodes"]
    outputs = spec["outputs"]
    names = [n["out"] for n in nodes]
    if (
        not inputs
        or not outputs
        or len(set(outputs)) != len(outputs)
        or len(set(names)) != len(names)
        or set(inputs) & set(names)
    ):
        raise ValueError("Empty or duplicate graph names")
    for name in [*inputs, *names]:
        if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
            raise ValueError("Expected public tensor identifiers")
    if not set(outputs) <= set(names):
        raise ValueError("Missing output")
    deps = {}
    for node in nodes:
        args = node["args"]
        if (
            not isinstance(args, list)
            or not args
            or not set(args) <= set(inputs) | set(names)
        ):
            raise ValueError("Missing node inputs")
        deps[node["out"]] = list(dict.fromkeys(a for a in args if a not in inputs))
    try:
        order = list(TopologicalSorter(deps).static_order())
    except CycleError as error:
        raise ValueError("Graph cycle") from error
    needed = set(outputs)
    for name in reversed(order):
        if name in needed:
            needed.update(deps[name])
    by_name = dict(zip(names, nodes))
    return [by_name[n] for n in order if n in needed]


def compile_graph(spec, weights):
    """Compile a JSON-compatible DAG with FP32 control and FP16 TE kernels."""
    nodes = _ordered(spec)
    shapes = {n: tuple(s) for n, s in spec["inputs"].items()}
    for shape in shapes.values():
        shape_size(shape)
    steps = []
    constants = {}
    blocks = {}
    for node in nodes:
        op, name, args = node["op"], node["out"], node["args"]
        attrs = node.get("attrs", {})
        inputs = [shapes[n] for n in args]
        x = inputs[0]
        if op == "matmul":
            if (
                len(inputs) != 2
                or any(len(s) != 3 or s[0] != 1 for s in inputs)
                or x[2] != inputs[1][1]
            ):
                raise ValueError("TE expects [1,M,K] and [1,K,N]")
        elif op in BINARY:
            if inputs != [x, x]:
                raise ValueError("Binary operation expects equal shapes")
        elif len(inputs) != 1:
            raise ValueError(f"Expected unary input for {op}")
        shape = x
        allowed = {
            "linear": {"bits", "group"},
            "rms": {"epsilon"},
            "softmax": {"causal"},
            "rope": {"theta", "start"},
            "block": set(Config.__dataclass_fields__),
        }
        if set(attrs) - allowed.get(op, set()):
            raise ValueError(f"Unsupported attributes for {op}")
        if op == "matmul":
            shape = (1, x[1], inputs[1][2])
            data = build_shape(x[1], x[2], shape[2])
        elif op in UNARY + BINARY:
            data = build_pointwise(op, x)
        elif op == "softmax":
            data = build_softmax(x, **attrs)
        elif op == "rms":
            data = build_rms(x, **attrs)
            key = name + ".weight"
            constants[key] = weights[key]
            args = [*args, key]
        elif op == "rope":
            from .norms import rotary_table

            if len(x) != 3:
                raise ValueError("RoPE requires [tokens,heads,dim]")
            data = build_rope(*x)
            key = name + ".phase"
            constants[key] = rotary_table(x[0], x[-1], **attrs)
            args = [*args, key]
        elif op == "linear":
            w = weights[name + ".weight"]
            if len(x) != 2 or w.ndim != 2 or w.shape[0] != x[1]:
                raise ValueError("Linear shapes disagree")
            q = Weights.quantize(w, **attrs)
            shape = (x[0], w.shape[1])
            data = build_linear(x[0], x[1], shape[1], q.bits, q.group)
            constants[name + ".weight"] = q.packed
            constants[name + ".scale"] = q.scales
            args = [*args, name + ".weight", name + ".scale"]
        elif op == "block":
            cfg = Config(**attrs)
            blocks[name] = cfg
            if x != (x[0], cfg.hidden):
                raise ValueError("Block requires [tokens,hidden]")
            prefix = name + "."
            packed = cfg.pack({k: weights[prefix + k] for k in cfg.shapes()})
            constants.update({prefix + k: v for k, v in packed.items()})
            rename = {"x": args[0], "y": name}
            for step in lower_block(cfg, x[0]):
                ports = [
                    tuple(rename.get(v, prefix + v) for v in labels)
                    for labels in (step.inputs, step.outputs)
                ]
                steps.append(Step(step.data, *ports))
            shapes[name] = shape
            continue
        else:
            raise ValueError(f"Unknown operation {op}")
        shapes[name] = shape
        steps.append(Step(data, tuple(args), (name,)))
    outputs = tuple(spec["outputs"])
    if any(not np.isfinite(a).all() for a in constants.values()):
        raise ValueError("Non-finite graph constants")
    assignment = plan(steps, constants, outputs)
    declared = set(spec["inputs"])
    internal = {name + suffix for name in blocks for suffix in (".phase", ".position")}
    if not set(assignment["feeds"]) <= declared | internal:
        raise ValueError("Undeclared graph input")
    return Program(steps, constants, outputs, assignment, blocks)
