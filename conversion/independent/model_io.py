"""Local BF16 safetensors reader, metadata audit and optional portable export."""

import json
from pathlib import Path
import struct
import zipfile

import numpy as np


def expected_shapes(c):
    h, m = c["hidden_size"], c["moe_intermediate_size"]
    d = c["head_dim"]
    q, kv = d * c["num_attention_heads"], d * c["num_key_value_heads"]
    shapes = {
        "model.embed_tokens.weight": (c["vocab_size"], h),
        "lm_head.weight": (c["vocab_size"], h),
        "model.norm.weight": (h,),
    }
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            shapes[p + n + ".weight"] = (h,)
        for n in "qk":
            shapes[p + f"self_attn.{n}_norm.weight"] = (d,)
        for n, size in zip("qkvo", [(q, h), (kv, h), (kv, h), (h, q)]):
            shapes[p + f"self_attn.{n}_proj.weight"] = size
        shapes[p + "mlp.gate.weight"] = (c["num_experts"], h)
        for e in range(c["num_experts"]):
            for n in ("gate", "up", "down"):
                key = p + f"mlp.experts.{e}.{n}_proj.weight"
                shapes[key] = (h, m) if n == "down" else (m, h)
    return shapes


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Model:
    def __init__(self, source):
        self.root = Path(source)
        self.config = _read(self.root / "config.json")
        self.shapes = expected_shapes(self.config)
        index = _read(self.root / "model.safetensors.index.json")
        self.files = index["weight_map"]
        if self.files.keys() != self.shapes.keys():
            raise ValueError("Original index disagrees with config")
        self.total = sum(2 * int(np.prod(s)) for s in self.shapes.values())
        if self.total != index["metadata"]["total_size"]:
            raise ValueError("Unexpected BF16 byte count")
        self.shards = {}
        for name, part in self.files.items():
            if Path(part).name != part or not part.endswith(".safetensors"):
                raise ValueError(f"Invalid shard filename {part}")
            self.shards.setdefault(part, []).append(name)
        self.offsets = {}

    def check_headers(self):
        """Validate every mapped span before starting a long conversion."""
        for part, keys in self.shards.items():
            path = self.root / part
            size = path.stat().st_size
            with path.open("rb") as f:
                (length,) = struct.unpack("<Q", f.read(8))
                if not 0 < length <= min(100_000_000, size - 8):
                    raise ValueError(f"Invalid header in {part}")
                header = json.loads(f.read(length))
            header.pop("__metadata__", None)
            if set(keys) != header.keys():
                raise ValueError(f"Unexpected keys in {part}")
            end = 0
            keys.sort(key=lambda k: header[k]["data_offsets"][0])
            for k in keys:
                v = header[k]
                start, stop = v["data_offsets"]
                if (
                    v["dtype"] != "BF16"
                    or tuple(v["shape"]) != self.shapes[k]
                    or start != end
                    or stop - start != 2 * int(np.prod(self.shapes[k]))
                ):
                    raise ValueError(f"Unexpected BF16 layout for {k}")
                self.offsets[k] = 8 + length + start
                end = stop
            if end + 8 + length != size:
                raise ValueError(f"Incorrect file length for {part}")

    def get(self, name):
        # BF16 is precisely the upper 16 bits of IEEE binary32.
        a = np.memmap(
            self.root / self.files[name],
            dtype="<u2",
            mode="r",
            offset=self.offsets[name],
            shape=self.shapes[name],
        )
        return np.left_shift(a, 16, dtype=np.uint32).view(np.float32)


def inspect_model(source, policy):
    model = Model(source)
    c = model.config
    count = {0: 0, 4: 0, 8: 0}
    params = count.copy()
    for name, shape in model.shapes.items():
        b = policy(name)
        if b and (len(shape) != 2 or shape[1] % 64):
            raise ValueError(name)
        count[b] += 1
        params[b] += int(np.prod(shape))
    kv = (
        2
        * 2
        * 16384
        * c["num_hidden_layers"]
        * c["head_dim"]
        * c["num_key_value_heads"]
    )
    weights = 2 * params[0] + sum(params[b] * b // 8 + params[b] // 32 for b in (4, 8))
    print(
        f"{len(model.files)} tensors, {len(model.shards)} shards, BF16 {model.total} bytes"
    )
    for b in count:
        label = f"SSFP{b}" if b else "FP16"
        print(f"{label}: {count[b]} tensors, {params[b]} elements")
    print(f"Packed weights + scales: {weights} bytes = {weights / 2**30:.6f} GiB")
    print(
        f"16K FP16 KV: {kv / 2**30:.6f} GiB; combined {(kv + weights) / 2**30:.6f} GiB"
    )
    return weights, kv


def _write(z, name, array):
    with z.open(name + ".npy", "w", force_zip64=True) as f:
        np.lib.format.write_array(f, array, allow_pickle=False)


def _export_one(z, name, weight, bits, quantize):
    if not bits:
        if (
            not np.isfinite(weight).all()
            or weight.max() > 65504
            or weight.min() < -65504
        ):
            raise ValueError(f"Outside FP16 range: {name}")
        _write(z, name, weight.astype(np.float16))
        return
    b, q, s = quantize(name, weight)
    if bits != b:
        raise ValueError(f"Inconsistent bit width for {name}")
    if b == 4:
        u = q.view(np.uint8)
        q = (u[:, ::2] & 15) | (u[:, 1::2] << 4)
    _write(z, name + ".codes", q)
    _write(z, name + ".scales", s)


def convert(source, output, policy, quantize):
    model = Model(source)
    model.check_headers()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    manifest = {}
    for i, part in enumerate(sorted(model.shards), 1):
        file = Path(part).stem + ".npz"
        print(f"[{i}/{len(model.shards)}] {file}", flush=True)
        with zipfile.ZipFile(out / file, "x", allowZip64=True) as z:
            for k in model.shards[part]:
                bits = policy(k)
                _export_one(z, k, model.get(k), bits, quantize)
                manifest[k] = dict(file=file, shape=model.shapes[k], bits=bits)
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(dict(group_size=64, tensors=manifest), f, indent=2)
