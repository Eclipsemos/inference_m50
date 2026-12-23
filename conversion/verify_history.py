"""Validate short-context delta histories against dense state and CPU logits."""

from argparse import ArgumentParser
from pathlib import Path
import json
from inference import xh2_runtime as rt
import numpy as np
from .qwen35_history import history
from .graph import _layout
from .qwen35 import load, parallel_attention, TextModel
from .compare_schedule import sample
from .compare_m50 import PROMPTS
from .verify_qwen35 import compare
from .verify_te import check_guards, FILL, PAD
from .qwen35_kernels import recurrent
from time import perf_counter_ns as now


def guarded(m):
    guards = []
    for out, infos in [(0, m.inputs), (1, m.outputs)]:
        for n, info in infos.items():
            b = m.device.allocate(info.size + 2 * PAD)
            b.copy_from_host(np.full(b.size, FILL, np.uint8))
            guards.append(b)
            (m.set_dev_output if out else m.set_dev_input)(
                n, rt.Tensor(info, b.slice(PAD, info.size))
            )
    return guards


def validate(device):
    cap = 64
    mods = [
        rt.load_bytes(b, rt.Option(device))
        for b in (recurrent(unroll=8, block=4, paired=True), history(cap))
    ]
    guards = [g for m in mods for g in guarded(m)]
    for m in mods:
        m.get_dev_output("delta_state").set_zero()
    rng = np.random.default_rng(118)
    rows = []
    for i in range(cap):
        for name, t in mods[0].inputs.items():
            x = rng.normal(size=t.shape).astype("f")
            if name in ("q", "k"):
                x /= np.linalg.norm(x, axis=1, keepdims=True)
            if name == "decay":
                x[:] = rng.uniform(0.93, 1, x.shape)
                x[0] = 1
                if i == 17:
                    x[1] = 0
            if name == "beta":
                x[:] = rng.uniform(0, 1, x.shape)
            for m in mods:
                m.set_input(name, x)
        mods[1].set_input("position", np.array([i], np.int32))
        elapsed = []
        for m in mods:
            a = now()
            rt.run_group([m], prepared=True)
            elapsed.append((now() - a) / 1e6)
        ref, y = [m.get_output("y").numpy() for m in mods]
        np.testing.assert_allclose(y, ref, atol=1e-6, rtol=0)
        rows.append(
            dict(
                position=i,
                dense_ms=elapsed[0],
                history_ms=elapsed[1],
                peak=float(np.abs(y - ref).max()),
            )
        )
    state = mods[0].get_output("delta_state").numpy().reshape(16, 128, 128)
    cache = mods[1].get_output("delta_state").numpy()
    expanded = np.zeros_like(state)
    for row in cache.transpose(1, 0, 2):
        expanded *= row[:, 256, None, None]
        expanded += row[:, 128:256, None] * row[:, None, :128]
    np.testing.assert_allclose(state, expanded, atol=3e-6, rtol=0)
    for pos in (-1, cap):
        mods[1].set_input("position", np.array([pos], np.int32))
        rt.run_group([mods[1]], prepared=True)
        np.testing.assert_array_equal(cache, mods[1].get_output("delta_state").numpy())
    check_guards(guards)
    return dict(
        device=device,
        rows=rows,
        state_peak=float(np.abs(state - expanded).max()),
        guards=True,
    )


def unpack_history(bits, *, vp=False, vp_update=False, early_vp=False):
    """Read 128 half keys, 128 half deltas and eight FP32 words per head and row."""
    if bits.dtype != np.int16 or bits.ndim != 3 or bits.shape[-1] != 272:
        raise ValueError("Expected a packed history")
    if vp_update:
        from .qwen35_delta import CAP, PREFIX, EARLY_PREFIX

        prefix = EARLY_PREFIX if early_vp else PREFIX

        if not vp or bits.shape != (16, CAP, 272):
            raise ValueError("Expected 256-row VP history")
        flat = bits.reshape(16, -1)
        keys = flat[:, :32768].reshape(16, CAP, 128)
        delta = (
            flat[:, 32768:65536]
            .reshape(16, 2, 128, 128)
            .transpose(0, 1, 3, 2)
            .reshape(16, CAP, 128)
        )
        np.testing.assert_array_equal(
            delta[:, :prefix], flat[:, 66048:].reshape(16, PREFIX, 128)[:, :prefix]
        )
        tail = np.zeros((16, CAP, 16), np.int16)
        tail[..., :2] = flat[:, 65536:66048].reshape(16, CAP, 2)
        bits = np.concatenate((keys, delta, tail), axis=-1)
    elif vp:
        cap = bits.shape[1]
        flat = bits.reshape(16, -1)
        bits = np.concatenate(
            (
                flat[:, : 128 * cap].reshape(16, cap, 128),
                flat[:, 128 * cap :].reshape(16, cap, 144),
            ),
            axis=-1,
        )
    values = bits[..., :256].view("f2").astype("f")
    decay = bits[..., 256:].copy().view("f")
    return np.concatenate([values, decay], axis=-1)


def check_vp_scores(raw, keys, q, k, pos):
    """Compare unscaled scores for valid rows, excluding padded output lanes."""
    cap = keys.shape[1]
    head = raw.view("u1").reshape(16, 512 + cap * 136)
    current = np.stack((k, q), axis=1).astype("f2")
    np.testing.assert_array_equal(
        head.view("f2")[:, :256].reshape(current.shape), current
    )
    if not pos:
        return 0.0
    dots = head.view("f")[:, 128 : 128 + 32 * pos].reshape(16, pos, 2, 16)[..., 0]
    expected = np.einsum("htd,hkd->htk", keys[:, :pos].astype("d"), current.astype("d"))
    np.testing.assert_allclose(dots, expected, rtol=0, atol=1e-6)
    return float(np.max(np.abs(dots - expected)))


def check_weighted(raw, delta, pos):
    """Check both VP outputs against the stored FP16 operands in each active bank."""
    head = raw.view("u1").reshape(16, -1)
    coeff = (
        head[:, 512 + 32768 : 512 + 32768 + 1024]
        .copy()
        .view("f2")
        .reshape(16, 2, 2, 128)
    )
    ordered = coeff.transpose(0, 2, 1, 3).reshape(16, 2, 256)
    np.testing.assert_array_equal(ordered[..., pos:], 0)
    values = delta.reshape(16, 2, 128, 128)
    expected = np.einsum("hbkt,hbtd->hbdk", coeff.astype("d"), values.astype("d"))
    outputs = (
        head[:, 512 : 512 + 32768].copy().view("f").reshape(16, 2, 128, 2, 16)[..., 0]
    )
    n = (pos + 127) // 128
    a, b = outputs[:, :n], expected[:, :n]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
    return float(np.max(np.abs(a - b)))


def compare_rows(
    device,
    *,
    shared=False,
    columns=False,
    fused=False,
    batched=False,
    wide=False,
    half=False,
    vp=False,
    vp_update=False,
    early_vp=False,
    cap=64,
):
    from statistics import median
    from .xh2_link import Linked

    vp = vp or vp_update
    half = half or vp
    wide = wide or half
    batched = batched or wide
    fused = fused or batched
    data = [
        history(
            cap,
            paired=shared or columns or fused or i,
            shared=columns or fused or (shared and i),
            columns=fused or (columns and i),
            fused=batched or (fused and i),
            batched=wide or (batched and i),
            wide=half or (wide and i),
            half=vp or (half and i),
            vp=vp_update or (vp and i),
            vp_update=vp_update and i,
            early_vp=early_vp and i,
        )
        for i in (False, True)
    ]
    mods = [rt.load_bytes(d, rt.Option(device)) for d in data]
    guards = [g for m in mods for g in guarded(m)]
    for m in mods:
        if not m.workspace_size:
            continue
        b = m.device.allocate(m.workspace_size + 2 * PAD)
        b.copy_from_host(np.full(b.size, FILL, np.uint8))
        m.manager.workspace = b.slice(PAD, m.workspace_size)
        guards.append(b)
    seq = [Linked([d] * 6, [m] * 6) for d, m in zip(data, mods)]
    for m in mods:
        m.get_dev_output("delta_state").set_zero()
    peaks = {}

    def check(name, step):
        a, b = [m.get_output(name).numpy() for m in mods]
        if half and name == "delta_state":
            if vp:
                a = unpack_history(a, vp=vp_update)
            b = unpack_history(b, vp=vp, vp_update=vp_update, early_vp=early_vp)
            np.testing.assert_array_equal(
                a[..., :128].astype("f2").astype("f"), b[..., :128]
            )
            np.testing.assert_array_equal(a[..., 256:], b[..., 256:])
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Nonfinite output at {step} {name}")
        if not half and (not batched or wide):
            np.testing.assert_array_equal(
                a.view("u4"), b.view("u4"), err_msg=f"{step} {name}"
            )
            return
        peak = float(np.max(np.abs(a - b)))
        peaks[name] = max(peaks.get(name, 0.0), peak)
        limit = 1e-6 if name == "y" else 3e-6
        if half:
            limit = 1e-4 if name == "y" else 3e-3
        if peak > limit:
            raise ValueError(f"Excess error {peak} at {step} {name}")
        if not half and name == "delta_state":
            for region in (slice(0, 128), slice(256, None)):
                np.testing.assert_array_equal(
                    a[..., region].view("u4"), b[..., region].view("u4")
                )
        return b

    if vp:
        raw = np.empty(mods[1].workspace_size, np.uint8)
        keys = np.empty((16, cap, 128), np.float16)
        current = {}
    rng = np.random.default_rng(125)
    rows = []
    for i in range(cap):
        for name, t in mods[0].inputs.items():
            x = rng.normal(size=t.shape).astype("f")
            if name in ("q", "k"):
                x /= np.linalg.norm(x, axis=1, keepdims=True)
            if name == "decay":
                x[:] = rng.uniform(0.9, 1, x.shape)
                x[0] = 1
                if i == 17:
                    x[1] = 0
            if name == "beta":
                x[:] = rng.uniform(0, 1, x.shape)
            if vp and name in ("q", "k"):
                current[name] = x
            if name == "position":
                x = np.array([i], np.int32)
            for m in mods:
                m.set_input(name, x)
        if shared or columns or fused:
            # Check the first invocation with fresh inputs before linked repeats.
            for j, m in enumerate(mods):
                try:
                    rt.run_group([m], prepared=True)
                except TimeoutError as e:
                    raise TimeoutError(
                        f"First invocation timed out at position {i}, variant {j}"
                    ) from e
            for name in mods[0].outputs:
                result = check(name, f"first {i}")
                if vp_update and name == "delta_state":
                    delta = result[..., 128:256]
            if vp:
                mods[0 if vp_update else 1].manager.workspace.copy_to_host(raw)
                err = check_vp_scores(raw, keys, current["q"], current["k"], i)
                peaks["dots"] = max(peaks.get("dots", 0.0), err)
                if vp_update:
                    from .qwen35_delta import PREFIX, EARLY_PREFIX

                    mods[1].manager.workspace.copy_to_host(raw)
                    if i >= (EARLY_PREFIX if early_vp else PREFIX):
                        error = check_weighted(raw, delta, i)
                        peaks["weighted"] = max(peaks.get("weighted", 0.0), error)
                    else:
                        check_vp_scores(raw, keys, current["q"], current["k"], i)
                keys[:, i] = current["k"]
        times = [[], []]
        for r in range(
            6
            if i
            in (
                0,
                1,
                2,
                3,
                4,
                6,
                8,
                13,
                14,
                16,
                32,
                63,
                64,
                127,
                128,
                191,
                192,
                254,
                255,
            )
            else 1
        ):
            for j in ((r % 2), 1 - r % 2):
                a = now()
                try:
                    seq[j].run()
                except TimeoutError as e:
                    raise TimeoutError(
                        f"Linked invocation timed out at position {i}, variant {j}, round {r}"
                    ) from e
                times[j].append((now() - a) / 6e6)
        for name in mods[0].outputs:
            check(name, i)
        if len(times[0]) > 1:
            row = dict(pos=i, ms=[median(t[1:]) for t in times])
            rows.append(row)
            print(row, flush=True)
    for i in (-1, cap):
        m = mods[1]
        a = m.get_output("delta_state").numpy().copy()
        m.set_input("position", np.array([i], np.int32))
        seq[1].run()
        np.testing.assert_array_equal(a, m.get_output("delta_state").numpy())
    check_guards(guards)
    return dict(
        capacity=cap,
        device=device,
        times=rows,
        shared_dots=shared or columns or fused,
        history_columns=columns or fused,
        fused_update=fused,
        batched=batched,
        peaks=peaks,
        bitwise=not half and (not batched or wide),
        half=half,
        vp=vp,
        vp_update=vp_update,
        early_vp=early_vp,
        wide=wide,
        guards=True,
    )


def run(path, device, refs, *, paired=False, n=6):
    programs = parallel_attention(load(path))
    models = []
    specs = []
    for enabled in (False, True):
        before = rt.free_bytes(device)
        # Build the original one-row kernel only in the comparison baseline.
        variant = programs
        if paired and not enabled:
            from .qwen35_history import upgrade

            cap = next(
                _layout(s.data)[1][-1][1].shape[0]
                for s in programs[0].steps
                if s.outputs[-1].endswith(".values")
            )
            variant = upgrade(programs, cap, paired=False)
        m = TextModel(
            variant,
            device,
            chunk_size=4,
            linked=True,
            history=enabled,
            shared_dots=False,
            link_prefill=paired,
        )
        m.bind()
        models.append(m)
        specs.append(
            dict(
                name=path.name,
                history=enabled or paired,
                paired_rows=enabled,
                resident=before - rt.free_bytes(device),
                cache_bytes=m.session.variants[0].plan["cache_bytes"],
            )
        )
        sample(m, PROMPTS[0], 2)
    reference = [compare(models[1], ref) for ref in refs]
    pairs = []
    previous = {}
    for r in range(2):
        for j, ids in enumerate(PROMPTS):
            first = (r + j) % 2
            values = [None, None]
            for i in (first, 1 - first):
                v = values[i] = sample(models[i], ids, n)
                summary = (v["tokens"], v["logits"], v["state"])
                if previous.setdefault((i, j), summary) != summary:
                    raise ValueError("Non-deterministic model")
            if values[0]["tokens"] != values[1]["tokens"]:
                raise ValueError("Greedy output changed")
            if paired and any(
                values[0][k] != values[1][k] for k in ("logits", "state")
            ):
                raise ValueError("History bytes changed")
            pairs.append(dict(first=first, original=values[0], scheduled=values[1]))
    return dict(
        device=device,
        chunk=4,
        rounds=2,
        n=n,
        specs=specs,
        pairs=pairs,
        reference=reference,
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?")
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--paired",
        action="store_true",
        help="Compare one and two history rows at a time",
    )
    p.add_argument("--shared-dots", action="store_true")
    p.add_argument("--capacity", type=int, choices=(64, 256), default=64)
    p.add_argument("--half-history", action="store_true")
    p.add_argument("--vp-history", action="store_true")
    p.add_argument("--wide-history", action="store_true")
    p.add_argument("--batched-history", action="store_true")
    p.add_argument("--fused-update", action="store_true")
    p.add_argument("--history-columns", action="store_true")
    p.add_argument("--tokens", type=int, default=6)
    p.add_argument("--refs", nargs="+", type=Path)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--vp-update",
        action="store_true",
        help="Use VP weighted histories with 256-row capacity",
    )
    p.add_argument("--early-vp", action="store_true")
    args = p.parse_args()
    args.vp_update |= args.early_vp
    if args.vp_update and args.capacity != 256:
        p.error("--vp-update requires --capacity 256")
    args.vp_history |= args.vp_update
    if (
        sum(
            (
                args.shared_dots,
                args.history_columns,
                args.fused_update,
                args.batched_history,
                args.wide_history,
                args.half_history,
                args.vp_history,
                bool(args.model or args.paired),
            )
        )
        > 1
    ):
        p.error("Choose one standalone kernel comparison")
    if args.capacity != 64 and not (
        args.fused_update
        or args.batched_history
        or args.wide_history
        or args.half_history
        or args.vp_history
    ):
        p.error(
            "Use --vp-history, --half-history, --fused-update, --wide-history or --batched-history for the 256-position kernel test"
        )
    if bool(args.model) != bool(args.refs):
        p.error("Supply model and CPU references together")
    if args.tokens < 2:
        p.error("Expected at least two tokens")
    before = rt.free_bytes(args.device)
    data = (
        run(args.model, args.device, args.refs, paired=args.paired, n=args.tokens)
        if args.model
        else (
            compare_rows(
                args.device,
                shared=args.shared_dots,
                columns=args.history_columns,
                fused=args.fused_update,
                batched=args.batched_history,
                wide=args.wide_history,
                half=args.half_history,
                vp=args.vp_history,
                vp_update=args.vp_update,
                early_vp=args.early_vp,
                cap=args.capacity,
            )
            if args.paired
            or args.shared_dots
            or args.history_columns
            or args.fused_update
            or args.batched_history
            or args.wide_history
            or args.half_history
            or args.vp_history
            else validate(args.device)
        )
    )
    after = rt.free_bytes(args.device)
    if before != after:
        raise ValueError("Device memory changed")
    with args.o.open("x") as f:
        print(json.dumps(dict(data, free_before=before, free_after=after)), file=f)
