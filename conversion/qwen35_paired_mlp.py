"""Experimental GPTQ compensation for paired Qwen3.5-0.8B gate and up projections."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .block import Step
from .compile_graph import load
from .g32e8 import decode, LANES
from .graph import plan
from .prepack_te import direct_weight
from .qwen35_layout import format_weight, product
from .qwen35_mlp import mlp_pack
from .qwen35_row import unpack


def weights(data):
    a, b = decode(unpack(data))
    return (a + b / 64).reshape(2048, 1024)


def quant(w, x, damp=0.15):
    """Quantize in decreasing diagonal order, keeping physical G32 groups fixed."""
    if (
        w.ndim != 2
        or w.shape[1] != 1024
        or not len(w)
        or w.dtype != np.float32
        or not np.isfinite(w).all()
    ):
        raise ValueError("Expected finite FP32 rows of 1024 weights")
    if (
        x.ndim != 2
        or x.shape[1] != 1024
        or not len(x)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or not np.any(x)
        or not 0 < damp <= 1
    ):
        raise ValueError("Expected nonzero calibration and positive damping")
    # Cholesky factors of the inverse Hessian propagate rounding errors.
    h = x.T.astype("d") @ x.astype("d") / len(x)
    h.flat[::1025] += damp * np.mean(h.diagonal())
    perm = np.argsort(-h.diagonal())
    h = h[perm][:, perm]
    u = np.linalg.cholesky(np.linalg.inv(h)).T.astype("f")
    w = w.reshape(-1, 16, 64)
    e = np.clip(np.frexp(abs(w).max(axis=2))[1].astype("i4") - 7, -20, 9)
    # Exponent lanes lose one low bit per value. Try one smaller exponent
    # to trade some clipping against better resolution within each group.
    mask = np.ones(64, "f")
    mask[LANES] = 2
    maxq = 128 / mask - 1

    def scale(e):
        return np.exp2(e.astype("f"))[:, :, None] * mask

    def error(e):
        s = scale(e)
        r = (np.clip(np.rint(w / s), -128 / mask, maxq) * s - w) ** 2
        return (r * np.mean(x * x, axis=0).reshape(1, 16, 64)).sum(2)

    e -= (e > -20) & (error(e - 1) < error(e))

    def order(a):
        return np.ascontiguousarray(a.reshape(-1, 1024).T[perm])

    v, s = order(w), order(scale(e))
    lo = np.tile(-128 / mask, 16)[perm, None]
    hi = np.tile(maxq, 16)[perm, None]
    q = np.empty_like(v, "b")
    for i in range(0, 1024, 32):
        j = i + 32
        errors = np.empty_like(v[i:j])
        for k in range(i, j):
            a = q[k] = np.minimum(
                np.maximum(np.rint(v[k] / s[k]), lo[k]), hi[k]
            ).astype("b")
            err = errors[k - i] = (v[k] - a * s[k]) / u[k, k]
            if k + 1 < j:
                v[k + 1 : j] -= u[k, k + 1 : j, None] * err
        if j < 1024:
            v[j:] -= u[i:j, j:].T @ errors
    q = q[np.argsort(perm)].T.reshape(w.shape).copy()
    q[:, :, LANES] *= 2
    q[:, :, LANES] |= (((e[:, :, None] + 127) >> (np.arange(16) % 8)) & 1).astype("b")
    return q


def pack(a, b):
    data = (
        np.concatenate((a, b), axis=1)
        .reshape(2, 1024, 8, 4, 64)
        .transpose(0, 3, 2, 1, 4)
        .copy()
    )
    return format_weight(direct_weight(data, 2048), 2048)


def prepare(p, x, *, damp=0.15):
    if (
        x.ndim != 3
        or x.shape[1:] != (24, 1024)
        or not len(x)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected calibration of all 24 layers")
    for i in range(24):
        for offset in (0, 2048):
            names = [f"layers.{i}.{k}.b{offset}_0" for k in ("ff_gate", "up")]
            w = np.concatenate([weights(p.constants[k]) for k in names])
            q = quant(w, np.ascontiguousarray(x[:, i]), damp=damp)
            yield names[0], pack(*np.split(q, 2))


def upgrade(programs, packed):
    """Accept only a scheduled graph with four private products per layer."""
    if set(programs) != {0}:
        raise ValueError("Expected a single decoder")
    p = programs[0]
    w = p.constants.copy()
    uses = Counter(k for s in p.steps for k in s.inputs)
    uses.update(p.outputs)
    steps = []
    replaced = set()
    layer = 0
    for s in p.steps:
        if s.data == mlp_pack():
            prefix = f"layers.{layer}."
            items = steps[-4:]
            if len(items) != 4 or s.inputs != tuple(t.outputs[0] for t in items):
                raise ValueError("Unexpected feedforward inputs")
            for j, t in enumerate(items):
                off = 2048 * (j % 2)
                name = prefix + ("ff_gate" if j < 2 else "up")
                key = f"{name}.b{off}_0"
                dst = f"{name}.te{off}_0"
                data = product(
                    1536 if off else 2048, resident=True, strided=True, burst=True
                )
                if (
                    t != Step(data, (prefix + "ff_gate.a0", key), (dst,))
                    or key not in w
                    or uses[key] != 1
                    or uses[dst] != 1
                ):
                    raise ValueError("Expected private gate/up tiles")
                if j < 2:
                    if key not in packed:
                        raise ValueError("Missing calibrated gate/up tile")
                    w[key] = packed[key]
                    replaced.add(key)
                else:
                    del w[key]
            del steps[-2:]
            s = Step(mlp_pack(paired=True), s.inputs[:2], s.outputs)
            layer += 1
        steps.append(s)
    if layer != 24 or set(packed) != replaced:
        raise ValueError("Expected exactly 48 calibrated tiles")
    layout = plan(
        steps, w, p.outputs, separate_tiles=p.plan.get("separate_tiles", False)
    )
    if any(layout[k] != p.plan[k] for k in ("cache", "feeds", "cache_bytes")):
        raise ValueError("Changed feedforward graph interface")
    return {0: replace(p, steps=steps, constants=w, plan=layout)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument(
        "--damp", type=float, default=0.15, help="GPTQ damping in (0, 1] (default 0.15)"
    )
    args = parser.parse_args()
    p = load(args.model)[0]
    x = np.load(args.calibration, allow_pickle=False)
    tiles = dict(prepare(p, x, damp=args.damp))
    with args.o.open("xb") as f:
        np.savez(f, **tiles)
