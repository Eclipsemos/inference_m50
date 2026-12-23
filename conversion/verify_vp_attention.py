"""Validate grouped VP attention against FP32 kernels and rounded operands."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from inference import xh2_runtime as rt
from . import qwen35_scores as old, qwen35_vp_gqa as vp
from .verify_history import guarded
from .verify_te import FILL, PAD, check_guards
from .xh2_link import Linked


def unpack(raw, keys):
    """Return FP16 rows from the second half of the original 512 KiB cache."""
    banks = raw[128:].copy().view("f2")
    if keys:
        return (
            banks.reshape(2, 4, 2, 64, 128)
            .transpose(3, 1, 0, 2, 4)
            .reshape(256, 2, 256)
        )
    return banks.reshape(2, 4, 2, 64, 128).transpose(2, 4, 0, 1, 3).reshape(256, 2, 256)


def check_cache(mod, data, pos, keys, *, start=vp.START):
    raw = mod.get_output("keys" if keys else "values").numpy()
    n = pos + 1
    fp = min(n, start)
    np.testing.assert_array_equal(raw[:fp], data[:fp])
    np.testing.assert_array_equal(raw[fp:128], 0)
    rows = unpack(raw, keys)
    np.testing.assert_array_equal(rows[:n], data[:n].astype("f2"))
    np.testing.assert_array_equal(rows[n:], 0)


def check_operands(x, data, y, pos, keys, workspace):
    # Compute the same products independently in float64, with the
    # FP16 inputs read from the host or checked in the device workspace.
    n = pos + 1
    rows = data[:n].astype("f2").astype("d")
    if keys:
        q = x.reshape(2, 4, 256).astype("f2").astype("d")
        expected = np.einsum("hqd,thd->hqt", q, rows) / 16
    else:
        raw = workspace.reshape(8, vp.VALUE_STRIDE)
        packed = raw[:, 4096:6144].copy().view("f2").reshape(2, 4, 2, 4, 128)
        prob = packed.transpose(0, 1, 3, 2, 4).reshape(2, 4, 4, 256)
        np.testing.assert_array_equal(prob[..., n:], 0)
        np.testing.assert_array_equal(prob, np.repeat(prob[:, :1], 4, axis=1))
        x = x[:, :n].astype("d")
        p = np.exp(x - x.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        coeff = prob[:, 0, :, :n].astype("d")
        np.testing.assert_allclose(coeff.reshape(8, n), p, rtol=6e-4, atol=4e-8)
        expected = np.einsum("hqt,thd->hqd", coeff, rows)
    diff = float(np.max(np.abs(y - expected.reshape(y.shape))))
    if not np.isfinite(diff) or diff > 1e-5:
        raise ValueError(f"Unexpected VP error at {pos}: {diff}")
    return diff


def measure(device, keys, *, early=False):
    threshold = vp.EARLY_START if early else vp.START
    data = (
        [old.scores(256, grouped=True, tiled=True), vp.scores(early=early)]
        if keys
        else [old.values(256, grouped=True), vp.values(early=early)]
    )
    mods = [rt.load_bytes(x, rt.Option(device)) for x in data]
    guards = [g for m in mods for g in guarded(m)]
    cache = "keys" if keys else "values"
    out = "scores" if keys else "y"
    for m in mods:
        m.get_dev_output(cache).set_zero()
        if m.workspace_size:
            b = m.device.allocate(m.workspace_size + 2 * PAD)
            b.copy_from_host(np.full(b.size, FILL, "u1"))
            m.manager.workspace = b.slice(PAD, m.workspace_size)
            guards.append(b)
    seq = [Linked([x] * 6, [m] * 6) for x, m in zip(data, mods, strict=True)]
    rng = np.random.default_rng(167)
    values = rng.standard_normal((256, 2, 256), dtype=np.float32)
    raw = np.empty(mods[1].workspace_size, "u1")
    times = []
    peak = vp_peak = 0.0
    for pos in range(256):
        x = rng.standard_normal((8, 256), dtype=np.float32) * 2
        for m in mods:
            m.set_input("k" if keys else "v", values[pos : pos + 1])
            m.set_input("q" if keys else "scores", x.reshape(1, 8, 256) if keys else x)
            m.set_input("position", np.array([pos], np.int32))
            rt.run_group([m], prepared=True)

        def output(m):
            y = m.get_output(out).numpy()
            return y[:, : pos + 1] if keys else y

        a, b = [output(m) for m in mods]
        check_cache(mods[1], values, pos, keys, start=threshold)
        if pos < threshold:
            np.testing.assert_array_equal(a.view("u4"), b.view("u4"))
        else:
            if not keys:
                mods[1].manager.workspace.copy_to_host(raw)
            vp_peak = max(vp_peak, check_operands(x, values, b, pos, keys, raw))
        diff = float(np.max(np.abs(a - b)))
        if not np.isfinite(diff) or diff > 0.005:
            raise ValueError(f"Unexpected FP32 discrepancy at {pos}: {diff}")
        peak = max(peak, diff)
        if pos not in (
            0,
            7,
            8,
            15,
            23,
            24,
            31,
            32,
            63,
            64,
            95,
            127,
            128,
            159,
            191,
            255,
        ):
            continue
        runs = [[], []]
        for j in range(6):
            for i in (j % 2, 1 - j % 2):
                start = perf_counter_ns()
                seq[i].run()
                runs[i].append((perf_counter_ns() - start) / 6e6)
        np.testing.assert_array_equal(output(mods[1]), b)
        times.append(dict(pos=pos, ms=[median(t[1:]) for t in runs]))
        print(cache, times[-1], flush=True)
    for pos in (-1, 256):
        m = mods[1]
        saved = [m.get_output(k).numpy().copy() for k in (out, cache)]
        m.set_input("position", np.array([pos], np.int32))
        seq[1].run()
        for k, want in zip((out, cache), saved):
            np.testing.assert_array_equal(m.get_output(k).numpy(), want)
    check_guards(guards)
    return dict(positions=256, guards=True, peak=peak, vp_peak=vp_peak, times=times)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument("--early-vp", action="store_true")
    args = p.parse_args()
    before = rt.free_bytes(args.device)
    keys = measure(args.device, True, early=args.early_vp)
    values = measure(args.device, False, early=args.early_vp)
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(
            json.dumps(
                dict(
                    device=args.device,
                    free_before=before,
                    free_after=after,
                    keys=keys,
                    values=values,
                    start=vp.EARLY_START if args.early_vp else vp.START,
                )
            ),
            file=f,
        )
