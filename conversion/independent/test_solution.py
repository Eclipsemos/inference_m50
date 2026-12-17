"""Offline tests. Only the real config and weight index are read from source/."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

import calibration
import corpus
import model_io
import solution as sol

EXPERT = "model.layers.0.mlp.experts.3.gate_proj.weight"
DOWN = "model.layers.0.mlp.experts.3.down_proj.weight"
ROUTER = "model.layers.0.mlp.gate.weight"


def synthetic_model(root):
    """Write a complete small Qwen3-like model, split across two BF16 files."""
    c = dict(
        hidden_size=128,
        moe_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        num_hidden_layers=2,
        vocab_size=160,
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1.0e-6,
        hidden_act="silu",
        rope_theta=1.0e7,
        norm_topk_prob=True,
        rope_scaling=None,
    )
    shapes = model_io.expected_shapes(c)
    rng = np.random.default_rng(52)
    original = {}
    index = {}
    size = 0
    for i in range(2):
        part = f"part{i}.safetensors"
        header = {"__metadata__": {"format": "pt"}}
        data = bytearray()
        for key in list(shapes)[i::2]:
            shape = shapes[key]
            x = rng.normal(float(len(shape) == 1), 0.05, shape).astype("f")
            if "post_attention_layernorm" in key:
                x[0] = 6.0
            x.view("u4")[:] &= 0xFFFF0000
            original[key] = x
            index[key] = part
            start = len(data)
            data.extend((x.view("u4") >> 16).astype("<u2").tobytes())
            header[key] = dict(
                shape=shape, dtype="BF16", data_offsets=[start, len(data)]
            )
        size += len(data)
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        (root / part).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (root / "config.json").write_text(json.dumps(c))
    idx = dict(metadata=dict(total_size=size), weight_map=index)
    (root / "model.safetensors.index.json").write_text(json.dumps(idx))
    model = model_io.Model(root)
    model.check_headers()
    return model, original


def decode(q, s):
    return q.astype("f") * np.repeat(s.astype("f"), 64, axis=1)


def baseline(w, bits):
    x = w.reshape(-1, 64)
    hi = 2 ** (bits - 1) - 1
    s = np.maximum(x.max(1) / hi, -x.min(1) / (hi + 1))
    s = s.clip(2.0**-24, 65504).astype("e").astype("f")[:, None]
    return (np.rint(x / s).clip(-hi - 1, hi) * s).reshape(w.shape)


class Tests(unittest.TestCase):
    def setUp(self):
        sol.configure("numpy")
        self.rng = np.random.default_rng(418)

    def tearDown(self):
        sol.configure()

    def test_metadata(self):
        source = Path(getattr(self, "source", "source"))
        nbytes, kv = model_io.inspect_model(source, sol.bits_for)
        self.assertEqual((nbytes, kv), (17292382208, 1610612736))
        model = model_io.Model(source)
        self.assertEqual(len(model.files), 18867)
        ids = calibration.probe_ids(model.config)
        self.assertTrue(ids.min() >= 0 and ids.max() < model.config["vocab_size"])
        for i in range(48):
            for op in ("gate", "up", "down"):
                keys = (
                    f"model.layers.{i}.mlp.experts.{j}.{op}_proj.weight"
                    for j in range(128)
                )
                self.assertEqual({sol.bits_for(k) for k in keys}, {4})

    def check_contract(self, name, w, bits):
        b, q, s = sol.quantize(name, w)
        self.assertEqual(b, bits)
        self.assertEqual((w.shape, np.int8), (q.shape, q.dtype))
        self.assertEqual(((len(w), w.shape[1] // 64), np.float16), (s.shape, s.dtype))
        self.assertTrue(np.isfinite(s).all() and s.min() > 0)
        self.assertTrue(
            -(1 << (bits - 1)) <= int(q.min()) <= int(q.max()) < 1 << (bits - 1)
        )
        return q, s

    def test_extremes(self):
        for key, bits in [(EXPERT, 4), (ROUTER, 8)]:
            hi = 2 ** (bits - 1) - 1
            x = np.zeros((6, 128), np.float32)
            x[1, :2] = [hi, -hi - 1]
            x[1, 64:66] = [hi / 128, (-hi - 1) / 128]
            x[2] = 1.0e-23
            x[3, :2] = [1.0e30, -1.0e30]
            x[4] = -1.5
            x[5, 64] = 2.0**-24
            q, s = self.check_contract(key, x, bits)
            np.testing.assert_array_equal(decode(q, s)[[0, 1, 5]], x[[0, 1, 5]])
            self.assertEqual((int(q.min()), int(q.max())), (-hi - 1, hi))
            self.assertEqual(s[3, 0], 65504.0)

    def test_reject(self):
        for k, x in [
            (sol.EMBED, np.ones((1, 64), "f")),
            ("unknown", None),
            (EXPERT, np.ones((1, 63), "f")),
            (EXPERT, np.zeros((0, 64), "f")),
            (DOWN, np.ones((1, 64), "e")),
            (DOWN, np.full((2, 64), np.nan, "f")),
        ]:
            with self.assertRaises((ValueError, TypeError)):
                sol.quantize(k, x)

    def test_error(self):
        # Includes non-contiguous input, a partial final chunk, and isolated outliers.
        w = self.rng.normal(0, 0.02, (2048, 131)).astype("f").T
        w[::2, ::173] *= 6.0
        w.view("u4")[:] &= 0xFFFF0000
        saved = w.copy()
        for key, bits in [(EXPERT, 4), ("lm_head.weight", 8)]:
            q, s = self.check_contract(key, w, bits)
            err = (w - decode(q, s)) ** 2
            ref = (w - baseline(w, bits)) ** 2
            self.assertTrue(
                np.all(
                    err.reshape(-1, 64).sum(1)
                    <= ref.reshape(-1, 64).sum(1) * 1.00001 + 1.0e-15
                )
            )
            ratio = err.sum() / ref.sum()
            print(f"W{bits} synthetic MSE / signed absmax MSE = {ratio:.6f}")
            self.assertLess(ratio, 0.99)
            np.testing.assert_array_equal(w, saved)

    def test_profile(self):
        hidden = np.ones((48, 2048), "f")
        down = np.ones((48, 128, 768), "f")
        hidden[0, ::11] = 14.0
        down[0, 3, ::7] = 10.0
        with tempfile.TemporaryDirectory(dir=".") as root:
            profile = Path(root) / "probe.npz"
            np.savez(profile, version=1, hidden=hidden, intermediate=down)
            for name, v in [(EXPERT, hidden[0]), (DOWN, down[0, 3])]:
                w = self.rng.normal(0, 0.02, (48, len(v))).astype("f")
                sol.configure("numpy")
                a = decode(*sol.quantize(name, w)[1:])
                sol.configure("numpy", profile)
                b = decode(*self.check_contract(name, w, 4))
                ratio = ((w - b) ** 2 * v).sum() / ((w - a) ** 2 * v).sum()
                print(f"{name} synthetic weighted MSE ratio = {ratio:.6f}")
                self.assertLess(ratio, 0.95)

    def test_disjoint_windows(self):
        lines = [json.dumps({"text": str(i) * 24}) for i in range(8)]
        a = corpus.windows(lines + lines, list, 8, 8, 2507)
        self.assertEqual(len(set(map(tuple, a))), 8)
        np.testing.assert_array_equal(
            a, corpus.windows(lines + lines, list, 8, 8, 2507)
        )
        with self.assertRaises(ValueError):
            corpus.windows(lines + lines, list, 9, 8, 2507)

    def test_routed_profile(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            model, _ = synthetic_model(Path(tmp))
            ids = self.rng.integers(0, 160, (4, 24))
            h, m = calibration.collect(model, ids, routed=True)
            self.assertEqual(h.shape, (2, 4, 128))
            self.assertFalse(np.array_equal(h[:, 0], h[:, 3]))
            self.assertTrue(h.min() > 0 and m.min() > 0)
            profile = Path(tmp) / "routed.npz"
            np.savez(
                profile,
                version=2,
                hidden=np.tile(h, (24, 32, 16)),
                intermediate=np.tile(m, (24, 32, 12)),
            )
            sol.configure("numpy", profile)
            np.testing.assert_array_equal(sol._importance(EXPERT)[:128], h[0, 3])
            np.testing.assert_array_equal(sol._importance(DOWN)[:64], m[0, 3])
            self.assertIsNone(sol._importance(ROUTER))

    def test_expert_output(self):
        # Exercise the real expert dimensions and measure the whole gated MLP.
        x = self.rng.standard_normal((24, 2048)).astype("f")
        matrices = [[], [], []]
        for op, shape in [
            ("gate", (768, 2048)),
            ("up", (768, 2048)),
            ("down", (2048, 768)),
        ]:
            key = f"model.layers.12.mlp.experts.85.{op}_proj.weight"
            w = self.rng.normal(0.0, 0.02, shape).astype("f")
            w.view("u4")[:] &= 0xFFFF0000
            matrices[0].append(w)
            matrices[1].append(baseline(w, 4))
            matrices[2].append(decode(*self.check_contract(key, w, 4)))

        def forward(gate, up, down):
            a = x @ gate.T
            return ((a / (1.0 + np.exp(-a))) * (x @ up.T)) @ down.T

        ref, base, output = (forward(*weights) for weights in matrices)
        ratio = np.mean((output - ref) ** 2) / np.mean((base - ref) ** 2)
        print(f"Synthetic full-size expert output MSE ratio = {ratio:.6f}")
        self.assertLess(ratio, 1.0)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            model, original = synthetic_model(root)
            for k, x in original.items():
                np.testing.assert_array_equal(x, model.get(k))
            ids = self.rng.integers(0, 160, (4, 24))
            h, m = calibration.collect(model, ids)
            self.assertEqual((h.shape, m.shape), ((2, 128), (2, 4, 64)))
            self.assertTrue(h[0, 0] > h[0, 1:].mean() and m.std() > 0 and m.min() > 0)
            out = root / "export"
            model_io.convert(root, out, sol.bits_for, sol.quantize)
            info = json.loads((out / "manifest.json").read_text())["tensors"]
            self.assertEqual(info.keys(), original.keys())
            for k, item in info.items():
                b = item["bits"]
                with np.load(out / item["file"], allow_pickle=False) as f:
                    x = original[k]
                    if b == 0:
                        np.testing.assert_array_equal(f[k], x.astype("e"))
                        continue
                    q = f[k + ".codes"]
                    if b == 4:
                        u = np.stack((q & 15, q >> 4), axis=-1).reshape(x.shape)
                        q = (u.astype("i1") ^ 8) - 8
                    _, expected, scales = sol.quantize(k, x)
                    np.testing.assert_array_equal(q, expected)
                    np.testing.assert_array_equal(f[k + ".scales"], scales)

    def test_cuda(self):
        sol.configure("auto")
        xp = sol._library()
        if xp is np:
            self.skipTest("CUDA PyTorch unavailable")
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            model, _ = synthetic_model(Path(tmp))
            ids = self.rng.integers(0, 160, (4, 24))
            h, m = calibration.collect(model, ids, xp)
            self.assertTrue(h.min() > 0 and m.min() > 0)
            profile = Path(tmp) / "gpu.npz"
            np.savez(
                profile,
                version=1,
                hidden=np.tile(h, (24, 16)),
                intermediate=np.tile(m, (24, 32, 12)),
            )
            for key, bits in [(EXPERT, 4), (ROUTER, 8)]:
                x = self.rng.normal(0, 0.03, (17, 2048)).astype("f")
                q, s = self.check_contract(key, x, bits)
                self.assertLess(
                    np.linalg.norm(x - decode(q, s)),
                    np.linalg.norm(x - baseline(x, bits)),
                )
            sol.configure("cuda", profile)
            self.check_contract(EXPERT, x, 4)
            self.check_contract(DOWN, x[:, :768], 4)


def run(source="source"):
    Tests.source = source
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
    )
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    run()
