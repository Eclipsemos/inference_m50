"""CPU-only differential tests. No TCIM installation required."""

import sys
from unittest.mock import patch
import unittest
from types import SimpleNamespace

import numpy as np

from inference import mtp, sampling
from inference.sampling import Sampling
from inference.score_30b import forced

with patch.dict(
    sys.modules, mtp=mtp, sampling=sampling, tcim_lite=SimpleNamespace(runtime=None)
):
    from inference import engine

    with patch.dict(sys.modules, engine=engine):
        from inference.astra import Astra, DirectIO, greedy


class Module:
    def __init__(self):
        self.inputs = {}
        self.busy = False
        self.trace = []

    def get_input_info(self, name):
        return SimpleNamespace(shape=(1, 1, 4))

    def get_dev_input(self, key):
        shape, dtype = {
            "input_1": ((1, 1, 4), np.float16),
            "valid_length": ((1,), np.int32),
        }[key]
        return SimpleNamespace(
            info=SimpleNamespace(shape=shape, dtype=dtype, is_contiguous=lambda: True),
            buffer=lambda: SimpleNamespace(
                copy_from_host=lambda x: self.set_input(key, x.reshape(shape))
            ),
        )

    def get_dev_output(self, key):
        assert key == "logits"
        return SimpleNamespace(
            info=SimpleNamespace(
                shape=(1, 1, 32), dtype=np.float16, is_contiguous=lambda: True
            ),
            buffer=lambda: SimpleNamespace(
                copy_to_host=lambda dst: np.copyto(dst, self.values[0])
            ),
        )

    def set_input(self, key, value):
        assert not self.busy
        self.inputs[key] = value

    def run(self, sync):
        assert not self.busy
        self.busy = True
        if sync:
            self.sync()

    def sync(self):
        assert self.busy
        self.busy = False
        pos = int(self.inputs["valid_length"][0])
        assert self.inputs["current_length"].tolist() == [1]
        row = self.inputs["input_1"].flatten()
        self.trace.append((pos, row.tobytes()))
        self.values = (
            np.random.default_rng(int(row[0]) + pos).normal(size=(1, 32)).astype("f2")
        )

    def get_output(self, key):
        assert key == "logits" and not self.busy
        return SimpleNamespace(numpy=lambda: self.values)


def make(mode):
    engine = Astra.__new__(Astra)
    engine.supported = True
    engine.mode = mode
    engine.direct = None
    engine.decode_frame = None
    engine.decode = Module()
    engine.embedding = np.arange(128, dtype="f2").reshape(32, 4)
    engine.block = 1
    engine.context = 16384
    engine.has_vision = engine.has_positions = engine.has_mask = False
    engine._prompt = lambda *args: (np.arange(32, dtype="f2"), None)
    engine.frame = np.empty((1, 1, 4), dtype="f2")
    engine.positions = np.arange(16384, dtype="i4")
    engine.one = np.ones(1, dtype="i4")
    return engine


class Tests(unittest.TestCase):
    def test_forced_reference(self):
        class Reference:
            def _prompt(self, ids, cache, visual):
                self.decode = self
                self.values = np.zeros(151936, dtype="f2")
                self.values[3] = 12
                return self.values, None

            def _run(self, module, tokens, pos):
                self.last = (tokens, pos)
                self.values[3] = 0
                self.values[5] = 12

            def get_output(self, key):
                return SimpleNamespace(numpy=lambda: self.values[None, :])

        device = Reference()
        result = forced(device, [1, 2, 3], [4, 5])
        self.assertEqual(device.last, ([4], 3))
        self.assertEqual((result["hits"], result["count"]), (1, 2))
        self.assertAlmostEqual(result["nll"], 12 + 2 * np.log1p(151935 * np.exp(-12)))

    def test_bits(self):
        for chunk in np.arange(65536, dtype="u2").view("f2").reshape(-1, 32):
            for tail in ([1, 1], [-1], [-0.0, 0.0], [np.inf]):
                x = np.append(chunk, np.array(tail, dtype="f2"))
                self.assertEqual(greedy(x), int(x.astype("f4").argmax()))

    def test_sampler_fast_path(self):
        for cfg in [Sampling(), Sampling(temperature=0.8, top_k=1)]:
            sampler = sampling.Sampler(cfg)
            cases = [
                [-5, -2, -4],
                [-0.0, 0.0, -1],
                [0, 3, 3],
                [1, np.nan, 2],
                [np.inf, 1, 0],
                [2, 1, -np.nan],
            ]
            for values in cases:
                x = np.array(values, dtype="f2")
                self.assertEqual(sampler.sample(x), int(x.astype("f4").argmax()))
            self.assertEqual(sum(sampler.counts.values()), len(cases))
        x = np.array([2, 1.5], dtype="f2")
        sampler = sampling.Sampler(Sampling(repeat_penalty=2))
        self.assertEqual([sampler.sample(x), sampler.sample(x)], [0, 1])
        np.testing.assert_array_equal(x, [2, 1.5])

    def test_random(self):
        rng = np.random.default_rng(93)
        for dtype in ("f2", "f4", "f8"):
            for n in (1, 9, 151936):
                for _ in range(16):
                    x = rng.normal(size=n).astype(dtype)
                    self.assertEqual(greedy(x), int(x.astype("f4").argmax()))

    def test_sequence(self):
        for cfg in (
            Sampling(),
            Sampling(repeat_penalty=1.2, frequency_penalty=0.2),
            Sampling(temperature=0.7, top_k=9, top_p=0.85, seed=22),
        ):
            for stop in (set(), {31}, {3, 8}):
                results = []
                for mode in ("stock", "fast", "overlap", "direct"):
                    engine = make(mode)
                    tokens = list(engine.generate([2] * 16320, stop, 64, settings=cfg))
                    results.append((tokens, engine.decode.trace))
                    self.assertFalse(engine.decode.busy)
                    with self.assertRaises(ValueError):
                        list(engine.generate([2] * 16320, stop, 65))
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0], results[2])
                self.assertEqual(results[0], results[3])

    def test_direct_layout(self):
        e = make("direct")
        for embedding in (e.embedding.astype("f4"), e.embedding[::-1], e.embedding[:8]):
            with self.assertRaises(ValueError):
                DirectIO(e.decode, embedding)
        output = e.decode.get_dev_output("logits")
        output.info.is_contiguous = lambda: False
        with patch.object(e.decode, "get_dev_output", return_value=output):
            with self.assertRaisesRegex(ValueError, "logits"):
                list(e.generate([1], set(), 3))
        self.assertFalse(e.decode.trace)

    def test_direct_reuse(self):
        e = make("direct")
        tokens = list(e.generate([1], set(), 32))
        buf = e.direct.logits
        stream = e.generate([1, 2], set(), 3)
        next(stream)
        stream.close()
        self.assertEqual(tokens, list(e.generate([1], set(), 32)))
        self.assertIs(buf, e.direct.logits)

    def test_close(self):
        engine = make("overlap")
        stream = engine.generate([1], set(), 5)
        next(stream)
        next(stream)
        self.assertTrue(engine.decode.busy)
        stream.close()
        self.assertFalse(engine.decode.busy)
        self.assertEqual(list(engine.generate([1], set(), 1)), [31])
