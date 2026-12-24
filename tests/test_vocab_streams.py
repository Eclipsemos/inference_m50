"""Check streamed paired vocabulary bindings and the generated IO lookups."""

import unittest
from types import SimpleNamespace
import numpy as np

from conversion import xh2_link as lk
from conversion.qwen35_overlap import SIZES, schedule, top, vocabulary_pairs, workers
from conversion.qwen35_layout import product
from inference import xh2_te_codegen as cg
from tests.test_xh2_operands import replay


def tensor(addr):
    return SimpleNamespace(
        buffer=lambda: SimpleNamespace(ipu=addr), info=SimpleNamespace(size=64)
    )


def module(inputs, name, output):
    return SimpleNamespace(
        inputs=inputs,
        outputs=[name],
        get_dev_input=inputs.__getitem__,
        get_dev_output={name: tensor(output)}.__getitem__,
    )


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        full = product(2048, resident=True, strided=True, burst=True)
        self.blobs = []
        self.mods = []
        self.streams = {}
        for i in range(15):
            if i:
                self.streams[len(self.blobs)] = 4
            inputs = {}
            for j in range(4 if i else 8):
                addr = 0x10000 + i * 1024 + j * 64
                inputs[f"y{j}"] = tensor(addr)
                if i:
                    self.blobs.append(full)
                    self.mods.append(
                        module(
                            {"a": tensor(64), "b": tensor(0x20000 + addr)}, "y", addr
                        )
                    )
            self.blobs.append(top(SIZES, i * 16384, paired=bool(i)))
            m = module(inputs, "best", 0x80000 + i * 64)
            m._previous_top = (i * 16384, bool(i))
            self.mods.append(m)
        self.jobs = schedule(self.blobs, self.mods, self.streams)

    def pairs(self):
        return vocabulary_pairs(self.blobs, self.mods, self.streams, self.jobs)

    def test_lifetimes(self):
        self.assertEqual(self.pairs(), tuple(range(6, 60, 10)))
        # The second quartet must not overwrite the delayed first top's inputs.
        m = self.mods[11]
        m.get_dev_output = self.mods[6].get_dev_output
        self.mods[15].inputs["y0"] = m.get_dev_output("y")
        self.assertFalse(self.pairs())

    def test_binding_mismatch(self):
        m = self.mods[11]
        m.inputs["a"] = tensor(0)
        self.assertFalse(self.pairs())
        m.inputs["a"] = tensor(64)
        self.mods[15].inputs["y0"] = tensor(0)
        self.assertFalse(self.pairs())

    def test_descriptors(self):
        starts = self.pairs()
        skip = set()
        jobs, widths = lk._combine_vocab(self.streams, self.jobs, starts, skip, True)
        self.assertEqual(skip, {i + 5 for i in starts})
        self.assertEqual(len(self.jobs), 14)
        for i in starts:
            self.assertEqual(widths[i], 8)
            first = self.jobs[i + 5]
            follow = jobs[i + 10]
            load = cg.decode(follow[0])
            self.assertEqual(
                load,
                cg.Instruction(
                    "ld",
                    6,
                    3,
                    None,
                    lk._io_offset(i + 4, True) - lk._io_offset(i + 10, True),
                ),
            )
            self.assertEqual(follow[1:], first[1:] + self.jobs[i + 10])
        # Verify the loads in the linked image including the crossing at
        # descriptor 64. Each full projection uses eight issuing harts.
        image = lk.link(
            self.blobs,
            streams=self.streams,
            workers=self.jobs,
            staged=True,
            indexed=True,
            stagger=True,
            alternate_reads=True,
            reuse=True,
            vocab_pairs=starts,
        )
        words = np.frombuffer(image, "<u4")
        counts = [
            np.count_nonzero(words == cg._emit(cg.Instruction("ld", 4, 3, None, 8 * j)))
            for j in range(1, 9)
        ]
        self.assertEqual(counts, [64, 64, 64, 0, 48, 48, 48, 48])

    def test_projection_packets(self):
        # Leave the fifth descriptor unmapped in the test IO table. Every
        # packet must still match the contiguous eight-product schedule.
        opts = dict(
            rows=4,
            local_rows=True,
            trim_rows=True,
            prepacked=True,
            direct_cols=2048,
            formatted=True,
            burst=True,
            staged=True,
        )
        plans = [list(cg.program(h, **opts)) for h in range(32)]
        pool = cg._strided_pool(plans + list(cg._stream_constants()))
        for h, plan in enumerate(plans):
            a, b = [], []
            for words, skip in [(a, False), (b, True)]:
                cg._stream_projection(
                    words, plan, pool, h, 8, skip_top=skip, alternate_reads=True
                )
            self.assertEqual(replay(a, pool, 8), replay(b, pool, 8, skip_top=True))

    def test_invalid(self):
        self.jobs.pop(11)
        self.assertFalse(self.pairs())
        with self.assertRaises(ValueError):
            lk._combine_vocab(self.streams, self.jobs, [6], set(), True)
        with self.assertRaises(ValueError):
            cg.assemble(2048, skip_top=True, worker=workers(0, True))
