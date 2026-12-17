"""Qwen3-30B-A3B-Instruct-2507, signed SSFP64 weight quantization."""

import argparse
import re

import numpy as np

GROUP = 64
EMBED = "model.embed_tokens.weight"
_EXPERT = re.compile(
    r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight"
)
_DENSE = re.compile(r"model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.gate)\.weight")
_NORM = re.compile(
    r"model\.layers\.\d+\.(input_layernorm|post_attention_layernorm|self_attn\.[qk]_norm)\.weight"
)
_GRID = {
    4: (0.54, 0.64, 0.71, 0.77, 0.82, 0.865, 0.905, 0.94, 0.97, 1.0, 1.04, 1.10, 1.18),
    8: (0.997, 0.999, 1.0, 1.0015, 1.0035, 1.006, 1.01, 1.016),
}
_backend = "auto"
_xp = None
_profile = None
_grids = {}


def bits_for(name):
    """0 denotes FP16 passthrough outside the quantize interface."""
    if _EXPERT.fullmatch(name):
        return 4
    if name == "lm_head.weight" or _DENSE.fullmatch(name):
        return 8
    if name in (EMBED, "model.norm.weight") or _NORM.fullmatch(name):
        return 0
    raise ValueError(f"Unrecognized Qwen3 tensor {name!r}")


def configure(backend="auto", profile=None):
    """Optional, call once before conversion. No source files needed by default."""
    global _backend, _xp, _profile
    if backend not in ("auto", "numpy", "cuda"):
        raise ValueError("backend must be auto, numpy or cuda")
    stats = None
    if profile is not None:
        with np.load(profile, allow_pickle=False) as f:
            version = f["version"].item()
            if version not in (1, 2):
                raise ValueError("Unknown calibration version")
            stats = (f["hidden"], f["intermediate"])
        shape_hidden = (48, 2048) if version == 1 else (48, 128, 2048)
        for a, shape in zip(stats, [shape_hidden, (48, 128, 768)]):
            if (
                a.shape != shape
                or a.dtype != np.float32
                or not np.isfinite(a).all()
                or a.min() <= 0
            ):
                raise ValueError("Invalid calibration data")
    _backend, _xp, _profile = backend, None, stats
    _grids.clear()


def _library():
    global _xp
    if _xp is None:
        if _backend != "numpy":
            try:
                import torch

                if torch.cuda.is_available():
                    _xp = torch
            except ImportError:
                pass
        if _xp is None:
            if _backend == "cuda":
                raise RuntimeError("CUDA PyTorch unavailable")
            _xp = np
    return _xp


def _importance(name):
    m = _EXPERT.fullmatch(name)
    if _profile is None or not m:
        return None
    layer, expert, op = m.groups()
    if op == "down":
        return _profile[1][int(layer), int(expert)]
    hidden = _profile[0][int(layer)]
    return hidden if hidden.ndim == 1 else hidden[int(expert)]


def _snap(s, xp):
    # Evaluate candidates on the actual scale lattice, including subnormals.
    s = s.clip(2.0**-24, 65504.0)
    if xp is np:
        return s.astype(np.float16).astype(np.float32)
    return s.half().float()


def _search(x, bits, importance, xp):
    """x is [groups,1,64]. The middle dimension enumerates initial scales."""
    hi = (1 << (bits - 1)) - 1
    lo = -hi - 1
    if bits not in _grids:
        grid = np.array(_GRID[bits], np.float32).reshape(1, -1, 1)
        _grids[bits] = grid if xp is np else xp.as_tensor(grid, device="cuda")
    pos = xp.amax(x, -1)[..., None]
    neg = xp.amax(-x, -1)[..., None]
    peak = xp.maximum(pos / hi, neg / -lo)
    symmetric = xp.maximum(pos, neg) / hi
    cat = np.concatenate if xp is np else xp.cat
    seeds = cat((peak * _grids[bits], symmetric), 1)

    def encode(s):
        return xp.round(x / s).clip(lo, hi)

    def fit(q):
        wq = q if importance is None else importance * q
        numer = (x * wq).sum(-1)
        denom = (q * wq).sum(-1).clip(1.0e-10, None)
        return _snap((numer / denom)[..., None], xp)

    def loss(q, s):
        d = x - q * s
        sq = d * d
        return (sq if importance is None else importance * sq).sum(-1)

    # Each initial code vector defines a quadratic with a closed-form minimum.
    # Reassign after snapping. Include both absmax baselines without fitting.
    s = fit(encode(_snap(seeds, xp)))
    s = cat((s, _snap(peak, xp), _snap(symmetric, xp)), 1)
    errors = loss(encode(s), s)
    i = xp.argmin(errors, 1)
    if xp is np:
        best = s[np.arange(len(s)), i][:, None, :]
    else:
        best = s.gather(1, i[:, None, None])
    q = encode(best)
    # Keep the incumbent if finite-precision reductions make a step worse.
    err = loss(q, best)
    for _ in range(2):
        t = fit(q)
        r = encode(t)
        e = loss(r, t)
        use = (e < err)[..., None]
        best = xp.where(use, t, best)
        q = xp.where(use, r, q)
        err = xp.minimum(e, err)
    return q, best


def quantize(name, weight):
    """Return (bits, int8[out,in], float16[out,in//64]) for one linear."""
    bits = bits_for(name)
    if not bits:
        raise ValueError("Embedding and RMSNorm must bypass quantize; cast to float16")
    if not isinstance(weight, np.ndarray) or weight.dtype != np.float32:
        raise TypeError("Expected a float32 NumPy array")
    if weight.ndim != 2 or not weight.size or weight.shape[1] % GROUP:
        raise ValueError("Expected nonempty [out, in] with in divisible by 64")
    rows, width = weight.shape
    xp = _library()
    imp = _importance(name)
    if imp is not None:
        if imp.size != width:
            raise ValueError("Calibration width mismatch")
        imp = imp.reshape(1, -1, 1, GROUP)
        if xp is not np:
            imp = xp.as_tensor(imp, device="cuda")
    codes = np.empty(weight.shape, np.int8)
    scales = np.empty((rows, width // GROUP), np.float16)
    # Limit the search workspace even for the untied vocabulary projection.
    step = max(1, (262144 if xp is np else 2097152) // width)
    for start in range(0, rows, step):
        sl = slice(start, start + step)
        a = np.ascontiguousarray(weight[sl])
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite weights in {name}")
        # Far beyond the SSFP range the largest scale is always preferable.
        # Bound magnitudes to avoid overflowing squared residuals on stress inputs.
        if a.max() > 2.0**32 or a.min() < -(2.0**32):
            a = a.clip(-(2.0**32), 2.0**32)
        x = a if xp is np else xp.as_tensor(a, device="cuda")
        w = None
        if imp is not None:
            shape = (len(a), width // GROUP, 1, GROUP)
            w = np.broadcast_to(imp, shape) if xp is np else imp.expand(shape)
            w = w.reshape(-1, 1, GROUP)
        q, s = _search(x.reshape(-1, 1, GROUP), bits, w, xp)
        if xp is not np:
            q = q.to(xp.int8).cpu().numpy()
            s = s.half().cpu().numpy()
        codes[sl] = q.reshape(-1, width)
        scales[sl] = s.reshape(-1, width // GROUP)
    return bits, codes, scales


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="source")
    p.add_argument("--backend", choices=["auto", "cuda", "numpy"], default="auto")
    p.add_argument("--profile", help="optional calibration npz")
    cmd = p.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--inspect", action="store_true", help="audit original metadata")
    cmd.add_argument("--self-test", action="store_true")
    cmd.add_argument("--calibrate", metavar="OUT.npz", help="build a synthetic profile")
    cmd.add_argument("--output", metavar="DIR", help="write packed NumPy shards")
    args = p.parse_args()
    if args.self_test:
        import test_solution

        test_solution.run(args.source)
        return
    from model_io import inspect_model, convert

    if args.inspect:
        inspect_model(args.source, bits_for)
        return
    configure(args.backend, args.profile)
    if args.calibrate:
        from calibration import calibrate

        calibrate(args.source, args.calibrate, _library())
    else:
        convert(args.source, args.output, bits_for, quantize)


if __name__ == "__main__":
    main()
