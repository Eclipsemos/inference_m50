"""Compare a complete generated decoder layer with a separate NumPy model."""

import hashlib
import numpy as np

from .block import Config, DecoderBlock, lower_block
from .check_kernels import report
from .verify_attention import reference as attention


CONFIGS = (
    Config(4, 2, 8, 65, 11, 4, 7, 1e6),
    Config(2, 1, 16, 48, 7, 8, 16, qk_norm=False),
    Config(4, 4, 16, 128, 8, 4, 32),
)


def example(cfg, seed=59):
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in cfg.shapes().items():
        arr = rng.standard_normal(shape)
        weights[name] = (
            1 + arr * 0.1 if len(shape) == 1 else arr / np.sqrt(shape[0])
        ).astype(np.float32)
    x = rng.normal(size=(cfg.capacity, cfg.hidden)).astype(np.float32)
    return weights, x


def reference(cfg, weights, x):
    """Quantize independently, then use float64 for dense calculations."""

    def rms(a, name):
        return (
            a * weights[name] / np.sqrt((a * a).mean(-1, keepdims=True) + cfg.epsilon)
        )

    def project(a, name):
        w = weights[name]
        pieces = []
        limit = 2 ** (cfg.bits - 1) - 1
        for i in range(0, len(w), cfg.group):
            part = w[i : i + cfg.group]
            scale = np.abs(part).max(0) / limit
            scale[scale == 0] = 1
            pieces.append(np.rint(part / scale).clip(-limit, limit) * scale)
        return a @ np.concatenate(pieces)

    t = len(x)
    x = x.astype(np.float64)
    states = {}
    z = states["normalized"] = rms(x, "pre")
    for name in ("q", "k", "v"):
        a = states[name + "_raw"] = project(z, name)
        if name == "v":
            continue
        a = a.reshape(t, -1, cfg.dim)
        if cfg.qk_norm:
            a = states[name + "_unit"] = rms(a, name + "_norm")
        left, right = np.split(a, 2, axis=-1)
        angles = np.arange(t)[:, None, None] / cfg.theta ** (
            np.arange(cfg.dim // 2) * 2 / cfg.dim
        )
        rot = (left + 1j * right) * np.exp(1j * angles)
        states[name + "_rot"] = np.concatenate([rot.real, rot.imag], -1)
    v = states["v_raw"].reshape(t, -1, cfg.dim)
    ctx = states["context"] = attention(states["q_rot"], states["k_rot"], v)
    p = states["projected"] = project(ctx.reshape(t, -1).astype(np.float64), "o")
    r = states["residual"] = x + p
    z = states["ff"] = rms(r, "post")
    gate = states["gated"] = project(z, "gate")
    up = states["expanded"] = project(z, "up")
    a = states["activated"] = gate * up / (1 + np.exp(-gate))
    states["contracted"] = project(a, "down")
    states["y"] = r + states["contracted"]
    return states


def run(cfg, device):
    weights, x = example(cfg)
    target = reference(cfg, weights, x)
    block = DecoderBlock(cfg, weights, device)
    t = cfg.capacity
    block(x)
    p = block.pipelines[t]
    errors = {}
    for name, value in target.items():
        got = p.read(name)
        np.testing.assert_allclose(got, value, rtol=1e-4, atol=2e-5, err_msg=name)
        errors[name] = float(np.max(np.abs(got - value)))
    for i, chunks in enumerate(([3, t - 5, 1, 1], [1] * t)):
        block.reset()
        outputs = []
        for length in chunks:
            start = block.position
            outputs.append(block(x[start : start + length]))
        got = np.concatenate(outputs)
        np.testing.assert_allclose(got, target["y"], atol=2e-5, rtol=1e-4)
        errors[f"incremental_{i}"] = float(np.max(np.abs(got - target["y"])))
        for name, want in (
            ("keys", target["k_rot"]),
            ("values", target["v_raw"].reshape(t, cfg.kv_heads, cfg.dim)),
        ):
            np.testing.assert_allclose(p.read(name), want, atol=2e-5, rtol=1e-4)
    data = b"".join(step.data for step in lower_block(cfg, t))
    return dict(
        hmm=hashlib.sha256(data).hexdigest(),
        max_error=errors,
        bits=cfg.bits,
        steps=len(p.modules),
        tokens=t,
    )


def cases(device):
    for cfg in CONFIGS:
        yield run(cfg, device)


if __name__ == "__main__":
    report(cases)
