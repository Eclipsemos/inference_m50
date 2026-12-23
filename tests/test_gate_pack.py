"""Gate fusion preserves the private padded slots and prefill product rows."""

import unittest

from conversion.block import Step
from conversion.graph import Program, plan, _layout
from conversion.pointwise import gate4
from conversion.qwen35_gate import fuse, gate_pack
from conversion.qwen35_layout import product
from conversion.qwen35_prefill import expand
from conversion.qwen35_te import pack
from conversion.qwen35_wide import tile
from conversion.xh2_link import link


def program(op, *, export=(), order=(0, 1024), projected=True):
    steps = []
    if op == "swiglu" and projected:
        steps += [
            Step(product(2048), ("a", "w"), ("gate.te0",)),
            Step(tile(2048, 1), ("gate.te0",), ("gate",)),
        ]
    steps.append(Step(gate4(op), ("gate", "context"), ("gated",)))
    for k in order:
        data = pack(2048, k, wide=True, chunk=1, sparse_write=True)
        steps.append(Step(data, ("gated",), (f"attn.a{k}",)))
    outputs = ("attn.a0", "attn.a1024", *export)
    return {0: Program(steps, {}, outputs, plan(steps, {}, outputs), {})}


class PackedGateTests(unittest.TestCase):
    def test_pack(self):
        for op in ("swiglu", "sigmoid_mul"):
            p = program(op)
            q = fuse(p)
            self.assertIs(fuse(q), q)
            step = q[0].steps[-1]
            self.assertEqual(step.data, gate_pack(op))
            self.assertEqual(step.outputs, p[0].outputs)
            self.assertEqual(
                step.inputs, ("gate.te0" if op == "swiglu" else "gate", "context")
            )
            self.assertEqual(len(q[0].steps), 1 + int(op == "swiglu"))
            slots = {q[0].plan["allocation"][k]["slot"] for k in step.outputs}
            self.assertEqual(len(slots), 2)
            self.assertTrue(link([step.data] * 2))
            for other in (program(op, export=("gated",)), program(op, order=(1024, 0))):
                self.assertIs(fuse(other), other)
        for p in (
            program("swiglu", export=("gate",)),
            program("swiglu", projected=False),
        ):
            self.assertIs(fuse(p), p)

    def test_prefill(self):
        for op in ("swiglu", "sigmoid_mul"):
            p = fuse(program(op))[0]
            for chunk in (4, 8, 16):
                seq = expand(p.steps, chunk)
                if op == "swiglu":
                    self.assertIsNone(next(seq)[1])
                for row in range(chunk):
                    opts = dict(row=row, chunk=chunk)
                    data = gate_pack(op, **opts)
                    self.assertEqual(next(seq), (p.steps[-1], row, data))
                    self.assertEqual(len(_layout(data)[1]), 2)
                    if op == "swiglu":
                        self.assertEqual(
                            _layout(data)[0][0], _layout(tile(2048, 1, **opts))[0][0]
                        )
                with self.assertRaises(ValueError):
                    gate_pack(op, row=chunk, chunk=chunk)
        with self.assertRaises(ValueError):
            gate_pack("silu")

    def test_fuse_head_norm(self):
        from conversion.qwen35_fused import rms
        from conversion.qwen35_gate import fuse_norm, normalized_gate

        def graph(*, shared=False, wide=True):
            p = fuse(program("swiglu"))[0]
            scale = rms((16, 128), paired=True, wide=wide)
            steps = [
                p.steps[0],
                Step(scale, ("delta", "scale"), ("context",)),
                p.steps[1],
            ]
            outputs = p.outputs + (("context",) if shared else ())
            return {0: Program(steps, {}, outputs, plan(steps, {}, outputs), {})}

        for original in (graph(shared=True), graph(wide=False)):
            self.assertIs(fuse_norm(original), original)
        p = graph()
        q = fuse_norm(p)
        self.assertIs(fuse_norm(q), q)
        new = q[0].steps[-1]
        self.assertEqual(
            new, Step(normalized_gate(), ("gate.te0", "delta", "scale"), p[0].outputs)
        )
        self.assertTrue(link([new.data] * 2, indexed=True))
        for k in (4, 8, 16):
            seq = expand(q[0].steps, k)
            self.assertIsNone(next(seq)[1])
            for i in range(k):
                self.assertEqual(next(seq), (new, i, normalized_gate(chunk=k, row=i)))

    def test_prefetch_matches_first_prefill_position(self):
        """Compare all per-hart accesses, including the padded MLP tail."""
        import struct
        from collections import Counter
        from conversion.qwen35_gate import normalized_gate
        from conversion.qwen35_mlp import mlp_pack
        from conversion.trace_matmul import walk, BASE, PARAM, IO, SCHED
        from conversion.xh2_link import _section
        from inference.xh2_packet import parameters

        def accesses(blob):
            image = _section(blob)[1].tobytes()
            ins, outs = _layout(blob)
            n = len(ins) + len(outs)
            table = [0x1100000000 + j * (1 << 24) for j in range(n)]
            segments = [
                (PARAM, parameters(SCHED, 0, IO, n)),
                (IO, struct.pack(f"<{n}Q", *table)),
                (BASE, image),
            ]
            events = Counter()

            def record(addr, size, write):
                events[hart, addr, size, write] += 1
                return 0

            for hart in range(32):
                list(walk(image, hart, segments, access=record))
            return events

        for builder, count in ((mlp_pack, 12288), (normalized_gate, 8192)):
            for paired in (False, True):
                with self.subTest(kernel=builder.__name__, paired=paired):
                    opts = dict(paired=paired, combine=paired)
                    actual = accesses(builder(**opts))
                    self.assertEqual(sum(actual.values()), 6144 if paired else count)
                    self.assertEqual(actual, accesses(builder(chunk=4, row=0, **opts)))
