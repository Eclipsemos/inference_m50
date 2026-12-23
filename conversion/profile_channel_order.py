"""Compare G32E8 channel orders on held-out activations without running a decoder."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .compile_graph import load
from .g32e8 import decode, LANES
from .qwen35_calibrated import order
from .qwen35_paired_mlp import quant, weights
from .qwen35_paired_qkv import LAYERS


def orders(train):
    """Build each permutation from training activations alone."""
    global_order = order(train)
    indices = np.arange(1024)
    energy = np.mean(train.astype("d") ** 2, axis=0)
    rank = np.argsort(energy)
    groups = indices.reshape(16, 64)

    def local(e):
        a = np.argsort(e.reshape(16, 64), axis=1)
        b = groups.copy()
        b[:, LANES] = np.take_along_axis(groups, np.sort(a[:, :16]), axis=1)
        b[:, np.setdiff1d(np.arange(64), LANES)] = np.take_along_axis(
            groups, np.sort(a[:, 16:]), axis=1
        )
        return b.ravel()

    return {
        "base": indices,
        "global": global_order,
        "local": local(energy),
        "rank": rank,
        "sorted": rank[local(energy[rank])],
    }


def errors(x, w, split):
    if not 0 < split < len(x):
        raise ValueError("Expected training and held-out rows")
    ref = x @ w.T
    norms = [np.linalg.norm(v) for v in (ref[:split], ref[split:])]
    if not all(np.isfinite(v) and v > 0 for v in norms):
        raise ValueError("Expected finite nonzero projection norms")
    for mode, perm in orders(x[:split]).items():
        xx = np.ascontiguousarray(x[:, perm])
        for damp in (0.15, 1.0):
            q = quant(np.ascontiguousarray(w[:, perm]), xx[:split], damp=damp)
            delta = xx @ decode(q).reshape(w.shape).T - ref
            yield dict(
                mode=mode,
                damp=damp,
                train=float(np.linalg.norm(delta[:split]) / norms[0]),
                test=float(np.linalg.norm(delta[split:]) / norms[1]),
            )


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("model", "qkv", "mlp"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--split", type=int, default=270)
    args = parser.parse_args()
    p = load(args.model)[0]
    out = []
    for path, layers, name in (
        (args.qkv, (0, 9, 22), "qkv"),
        (args.mlp, (0, 14, 23), "ff_gate"),
    ):
        xs = np.load(path, allow_pickle=False)
        expected = len(LAYERS) if name == "qkv" else 24
        if (
            xs.ndim != 3
            or xs.shape[1:] != (expected, 1024)
            or xs.dtype != np.float32
            or not np.isfinite(xs).all()
        ):
            raise ValueError(f"Expected finite calibration rows for {expected} layers")
        for layer in layers:
            key = f"layers.{layer}.{name}.b0_0"
            w = weights(p.constants[key])[:512]
            x = np.ascontiguousarray(
                xs[:, LAYERS.index(layer) if name == "qkv" else layer]
            )
            out.extend(dict(key=key, **row) for row in errors(x, w, args.split))
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
