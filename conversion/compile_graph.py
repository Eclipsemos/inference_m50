"""Compile JSON and NPZ into a portable XH2 program with generated HMM0 payloads."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

from .block import Config, Step, Pipeline
from .graph import Program, _layout, compile_graph, plan
from .norms import rotary_table
from inference import xh2_runtime as rt


def compile_variants(spec, weights, lengths=()):
    """Optionally specialize the leading token dimension for prefill and decode."""
    main = compile_graph(spec, weights)
    if not main.blocks:
        if lengths:
            raise ValueError("Token specialization requires decoder blocks")
        return {0: main}
    n = next(iter(spec["inputs"].values()))[0]
    if any(shape[0] != n for shape in spec["inputs"].values()):
        raise ValueError("All block graph inputs need the same token count")
    variants = {n: main}
    for t in lengths:
        if type(t) is not int or t < 1:
            raise ValueError("Expected positive integer token counts")
        if t in variants:
            continue
        other = deepcopy(spec)
        other["inputs"] = {k: [t, *s[1:]] for k, s in spec["inputs"].items()}
        variants[t] = compile_graph(other, weights)
    return variants


def _check_family(variants):
    if not variants:
        raise ValueError("Empty program")
    first = next(iter(variants.values()))
    for t, p in variants.items():
        if (
            p.blocks != first.blocks
            or p.outputs != first.outputs
            or bool(t) != bool(p.blocks)
        ):
            raise ValueError("Incompatible programs")
        if p.constants.keys() != first.constants.keys() or any(
            v is not first.constants[k] and not np.array_equal(v, first.constants[k])
            for k, v in p.constants.items()
        ):
            raise ValueError("Incompatible shared constants")
        if p.blocks and any(not 1 <= t <= cfg.capacity for cfg in p.blocks.values()):
            raise ValueError("Invalid block specialization")
        if (
            plan(
                p.steps,
                p.constants,
                p.outputs,
                separate_tiles=p.plan.get("separate_tiles", False),
            )
            != p.plan
        ):
            raise ValueError("Stale execution plan")


def save(variants, path, *, packed=None):
    """Store each distinct HMM or array once. No Python pickle or raw user paths."""
    _check_family(variants)
    first = next(iter(variants.values()))
    files = {}

    def store(data, ext):
        key = sha256(data).hexdigest() + ext
        files[key] = data
        return key

    def array(value):
        f = BytesIO()
        np.save(f, value, allow_pickle=False)
        return store(f.getvalue(), ".npy")

    arrays = {}
    if packed and not packed.keys() <= first.constants.keys():
        raise ValueError("Unknown packed constants")
    for name, value in first.constants.items():
        if packed and name in packed:
            from .compact_te import expand_weight

            w = packed[name]
            if not np.array_equal(value, expand_weight(w)):
                raise ValueError("Packed weight differs from compiled tensor")
            arrays[name] = dict(
                bits=w.bits, k=w.k, packed=array(w.packed), scales=array(w.scales)
            )
        else:
            arrays[name] = array(value)
    programs = {}
    for t, p in variants.items():
        steps = [
            dict(hmm=store(s.data, ".hmm"), inputs=s.inputs, outputs=s.outputs)
            for s in p.steps
        ]
        programs[str(t)] = dict(steps=steps, plan=p.plan)
    metadata = dict(
        format="xh2-graph-wq-v1" if packed else "xh2-graph-v1",
        programs=programs,
        constants=arrays,
        outputs=first.outputs,
        blocks={k: asdict(v) for k, v in first.blocks.items()},
    )
    files["manifest.json"] = json.dumps(
        metadata, sort_keys=True, allow_nan=False
    ).encode()
    with ZipFile(path, "x") as z:
        for name in sorted(files):
            z.writestr(ZipInfo(name), files[name])


def load(path, *, packed=None):
    """Read trusted project programs. Verify payload digests and recompute allocation."""
    with ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        if manifest["format"] not in ("xh2-graph-v1", "xh2-graph-wq-v1"):
            raise ValueError("Unknown XH2 graph format")

        def read(name, ext):
            data = z.read(name)
            if sha256(data).hexdigest() + ext != name:
                raise ValueError("Graph payload digest mismatch")
            return data

        def array(ref):
            return np.load(BytesIO(read(ref, ".npy")), allow_pickle=False)

        def constant(key, ref):
            if isinstance(ref, str):
                return array(ref)
            if manifest["format"] != "xh2-graph-wq-v1":
                raise ValueError("Unexpected packed weight")
            from .compact_te import expand_weight
            from .quant_linear import Weights

            w = Weights(
                array(ref["packed"]),
                array(ref["scales"]),
                ref["k"],
                ref["bits"],
                32,
            )
            if packed is not None:
                packed[key] = w
            return expand_weight(w)

        constants = {
            key: constant(key, ref) for key, ref in manifest["constants"].items()
        }
        blocks = {name: Config(**cfg) for name, cfg in manifest["blocks"].items()}
        result = {}
        for t, row in manifest["programs"].items():
            steps = [
                Step(read(s["hmm"], ".hmm"), tuple(s["inputs"]), tuple(s["outputs"]))
                for s in row["steps"]
            ]
            result[int(t)] = Program(
                steps, constants, tuple(manifest["outputs"]), row["plan"], blocks
            )
    _check_family(result)
    return result


class Session:
    """Bind compiled graphs. Share persistent device weights and KV across token counts."""

    def __init__(self, variants, device=0):
        _check_family(variants)
        self.variants = variants
        self.option = rt.Option(device)
        self.pipelines = {}
        self.state = {}
        self.position = 0
        self.cache_region = None

    def bind_cache(self):
        """Give a single decoder one zeroable allocation for all recurrent state."""
        if self.cache_region is not None:
            return
        if set(self.variants) != {0} or self.pipelines:
            raise ValueError("Expected an unbound single decoder")
        p = self.variants[0]
        names = set(p.plan["cache"])
        if not names or names.intersection(self.state):
            raise ValueError("Expected unbound cache tensors")
        offsets = {}
        size = 0
        for step in p.steps:
            if names.isdisjoint(step.outputs):
                continue
            for name, (_, info) in zip(
                step.outputs, _layout(step.data)[1], strict=True
            ):
                if name in names:
                    offsets[name] = (size, info)
                    size += (info.size + 4095) & ~4095
        if offsets.keys() != names:
            raise ValueError("Missing cache outputs")
        region = self.option.manager.device.allocate(size)
        tensors = {
            key: rt.Tensor(info, region.slice(offset, info.size))
            for key, (offset, info) in offsets.items()
        }
        region.zero()
        self.cache_region = region
        self.state.update(tensors)

    def reset(self):
        self.position = 0
        if self.cache_region is not None:
            self.cache_region.zero()
            return
        for key in next(iter(self.variants.values())).plan["cache"]:
            if key in self.state:
                self.state[key].set_zero()

    def _bind(self, p, *, feed_regions=None):
        # One aligned arena per active variant. Only dead activations can alias.
        sizes = p.plan["slots"]
        offsets = np.cumsum([0] + [(n + 63) & ~63 for n in sizes]).tolist()
        arena = self.option.manager.device.allocate(p.plan["arena_bytes"])
        slots = {
            name: arena.slice(offsets[a["slot"]], a["size"])
            for name, a in p.plan["allocation"].items()
        }
        return Pipeline(
            p.steps,
            self.option,
            p.constants,
            self.state,
            slots=slots,
            feed_regions=feed_regions,
        )

    def run(self, **inputs):
        if not inputs:
            raise ValueError("Missing graph feeds")
        t = 0 if 0 in self.variants else len(next(iter(inputs.values())))
        if t not in self.variants:
            raise ValueError("Token count is not compiled")
        p = self.variants[t]
        for name, cfg in p.blocks.items():
            if self.position + t > cfg.capacity:
                raise ValueError("KV capacity exceeded")
            inputs[name + ".position"] = np.array([self.position], np.int32)
            inputs[name + ".phase"] = rotary_table(t, cfg.dim, self.position, cfg.theta)
        if t not in self.pipelines:
            self.pipelines[t] = self._bind(p)
        pipe = self.pipelines[t]
        pipe.run(inputs)
        out = {name: pipe.read(name) for name in p.outputs}
        self.position += t
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tokens", nargs="+", type=int, default=[])
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    weights = {}
    if args.weights:
        with np.load(args.weights, allow_pickle=False) as w:
            weights = dict(w)
    programs = compile_variants(
        json.loads(args.graph.read_text(encoding="utf8")), weights, args.tokens
    )
    save(programs, args.output)
    for t, p in programs.items():
        print(json.dumps(dict(tokens=t, **p.plan)))


if __name__ == "__main__":
    main()
