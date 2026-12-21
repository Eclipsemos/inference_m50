"""Build two portable graph examples or execute them on SatHex against NumPy."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .block import Config
from .compile_graph import compile_variants, load, save, Session
from .verify_block import example, reference
from .check_kernels import report

CONFIGS = (Config(4, 2, 8, 65, 9, 4, 7), Config(4, 1, 8, 48, 9, 8, 16, qk_norm=False))


def decoder():
    nodes = []
    weights = {}
    for i, cfg in enumerate(CONFIGS):
        name = f"layer{i}"
        w, x = example(cfg, 60 + i)
        weights.update({name + "." + key: value for key, value in w.items()})
        nodes.append(
            dict(
                op="block",
                args=[f"layer{i - 1}" if i else "x"],
                out=name,
                attrs=asdict(cfg),
            )
        )
    return (
        dict(inputs={"x": list(x.shape)}, nodes=nodes[::-1], outputs=["layer1"]),
        weights,
        x,
    )


def branch():
    spec = dict(
        inputs={"x": [5, 13], "b": [5, 13]},
        outputs=["prob", "skip"],
        nodes=[
            dict(op="softmax", args=["out"], out="prob"),
            dict(op="linear", args=["skip"], out="out", attrs=dict(bits=8, group=5)),
            dict(op="add", args=["gate", "x"], out="skip"),
            dict(op="mul", args=["x", "b"], out="unused"),
            dict(op="swiglu", args=["x", "b"], out="gate"),
        ],
    )
    rng = np.random.default_rng(60)
    w = rng.normal(size=(13, 7)).astype(np.float32)
    x, b = rng.normal(size=(2, 5, 13)).astype(np.float32)
    return spec, {"out.weight": w}, x, b


def te():
    spec = dict(
        inputs={"a": [1, 37, 127], "b": [1, 127, 59]},
        outputs=["y"],
        nodes=[dict(op="matmul", args=["a", "b"], out="y")],
    )
    return spec, {}


def generate(path):
    path.mkdir(parents=True, exist_ok=True)
    for name, fn, tokens in (
        ("decoder", decoder, [1, 3, 4]),
        ("branch", branch, []),
        ("te", te, []),
    ):
        spec, w, *_ = fn()
        (path / (name + ".json")).write_text(
            json.dumps(spec, indent=2), encoding="utf8"
        )
        np.savez(path / (name + ".npz"), **w)
        save(compile_variants(spec, w, tokens), path / (name + ".xh2"))


def run(device, filename):
    programs = load(filename)
    model = Session(programs, device)
    errors = {}
    if filename.stem == "decoder":
        _, weights, x = decoder()
        y = x
        for i, cfg in enumerate(CONFIGS):
            w = {k: weights[f"layer{i}." + k] for k in cfg.shapes()}
            y = reference(cfg, w, y)["y"].astype(np.float32)
        for chunks in ([9], [4, 3, 1, 1], [1] * 9):
            model.reset()
            parts = []
            for t in chunks:
                start = model.position
                parts.append(model.run(x=x[start : start + t])["layer1"])
            actual = np.concatenate(parts)
            np.testing.assert_allclose(actual, y, atol=3e-5, rtol=1e-4)
            errors[str(len(chunks))] = float(np.max(np.abs(actual - y)))
        if len(model.state) != len(programs[9].constants) + 4:
            raise ValueError("Expected two persistent KV pairs and shared weights")
        for label in programs[9].plan["cache"]:
            if any(
                pipe.values[label].buffer().ipu != model.state[label].buffer().ipu
                for pipe in model.pipelines.values()
            ):
                raise ValueError("Unshared cache")
    elif filename.stem == "te":
        rng = np.random.default_rng(60)
        a, b = [
            rng.integers(-2, 3, size=shape).astype(np.float16)
            for shape in te()[0]["inputs"].values()
        ]
        np.testing.assert_array_equal(
            model.run(a=a, b=b)["y"], a.astype(np.int32) @ b.astype(np.int32)
        )
        errors["matmul"] = 0
    else:
        _, weights, x, b = branch()
        skip = x + x / (1 + np.exp(-x)) * b
        w = weights["out.weight"]
        blocks = []
        for i in range(0, 13, 5):
            v = w[i : i + 5]
            scale = np.abs(v).max(0) / 127
            blocks.append(np.rint(v / scale) * scale)
        y = skip @ np.concatenate(blocks)
        e = np.exp(y - y.max(-1, keepdims=True))
        for _ in range(2):
            outputs = model.run(x=x, b=b)
            for name, expected in (
                ("skip", skip),
                ("prob", e / e.sum(-1, keepdims=True)),
            ):
                np.testing.assert_allclose(
                    outputs[name], expected, atol=3e-6, rtol=1e-5
                )
                errors[name] = float(np.max(np.abs(outputs[name] - expected)))
    p = programs[max(programs)]
    for t, pipe in model.pipelines.items():
        actual_slots = {
            pipe.values[name].buffer().ipu for name in programs[t].plan["allocation"]
        }
        if len(actual_slots) != len(programs[t].plan["slots"]):
            raise ValueError("Device allocations disagree with planner")
        allocation = programs[t].plan["allocation"]
        base = min(actual_slots)
        offsets = np.cumsum(
            [0] + [(n + 63) & ~63 for n in programs[t].plan["slots"]]
        ).tolist()
        for name, entry in allocation.items():
            buf = pipe.values[name].buffer()
            if buf.ipu != base + offsets[entry["slot"]] or buf.size != entry["size"]:
                raise ValueError("Incorrect activation buffer binding")
    return dict(
        name=filename.stem,
        max_error=errors,
        sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
        **{
            k: p.plan[k]
            for k in (
                "steps",
                "naive_bytes",
                "arena_bytes",
                "peak_live_bytes",
                "cache_bytes",
                "constant_bytes",
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--generate", action="store_true")
    args = parser.parse_args()
    if args.generate:
        generate(args.directory)
    else:
        report(
            lambda d: (
                run(d, args.directory / name)
                for name in ("branch.xh2", "decoder.xh2", "te.xh2")
            )
        )
