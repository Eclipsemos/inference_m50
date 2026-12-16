"""Deliver the independent BF16 quantizer's output to the shared M50 exporter."""

from pathlib import Path
import hashlib
import json
import numpy as np
import solution
from moe_full import Checkpoint, export
from check_moe_full import check_graph


class Adapter:
    revision = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"

    def __init__(self, source):
        self.source = source
        self.seen = set()

    def __call__(self, key, stats):
        name = key + ".weight"
        if name in self.seen:
            raise ValueError(name)
        self.seen.add(name)
        weight = (self.source.read(name).astype("<u4") << 16).view("<f4")
        b, q, s = solution.quantize(name, weight)
        if b != (4 if ".experts." in key else 8):
            raise ValueError("Bit width incompatible with this graph")
        rows, cols = weight.shape
        if (
            q.shape != weight.shape
            or q.dtype != np.int8
            or q.min() < -(1 << (b - 1))
            or q.max() >= (1 << (b - 1))
        ):
            raise ValueError(name)
        if (
            s.shape != (rows, cols // 64)
            or s.dtype != np.float16
            or not np.isfinite(s).all()
            or s.min() <= 0
        ):
            raise ValueError(name)
        if key.endswith("_proj"):
            stats.update(projections=1, weights=q.size)
        return q.T.reshape(-1, 64, rows), s.T[:, None, :]


def main():
    src = Path("source")
    out = Path("candidate")
    metadata = json.loads((src / "metadata.json").read_text())
    if (
        metadata["sha"] != Adapter.revision
        or metadata["id"] != "Qwen/Qwen3-30B-A3B-Instruct-2507"
    ):
        raise ValueError("Wrong source")
    files = [x for x in metadata["siblings"] if x["rfilename"].endswith(".safetensors")]
    if len(files) != 16:
        raise ValueError("Incomplete source")
    for f in files:
        with (src / f["rfilename"]).open("rb") as h:
            if hashlib.file_digest(h, "sha256").hexdigest() != f["lfs"]["sha256"]:
                raise ValueError(f["rfilename"])
        print("BF16", f["rfilename"], flush=True)
    source = Checkpoint(src)
    if (
        source.layers
        or len(source.locations) != 18867
        or set(source.shards) != {x["rfilename"] for x in files}
    ):
        raise ValueError("Expected BF16")
    solution.configure(backend="cuda", profile="probe.npz")
    adapter = Adapter(source)
    export(source, Path("graph"), out, quantizer=adapter)
    if (
        adapter.seen != {k for k in source.shapes if solution.bits_for(k)}
        or len(adapter.seen) != 18673
    ):
        raise ValueError("Incomplete conversion")
    info = json.loads((out / "audit.json").read_text())
    info.update(
        independent=True,
        linear_matrices=len(adapter.seen),
        hashes={
            k: hashlib.sha256(Path(k).read_bytes()).hexdigest()
            for k in ("src/solution.py", "src/calibration.py", "probe.npz")
        },
    )
    (out / "audit.json").write_text(json.dumps(info, indent=2))
    a, b = [
        check_graph(out / "hmonnx" / p / (p + ".onnx"), None, False, 8)
        for p in ("decode", "prefill")
    ]
    if a != b:
        raise ValueError("Weights are not shared")
    print("COMPLETE", len(adapter.seen), flush=True)


if __name__ == "__main__":
    main()
