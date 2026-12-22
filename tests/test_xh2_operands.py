"""Check all packet operands after register allocation, including dynamic IO."""

import unittest
from inference import xh2_te_codegen as cg
from inference.xh2_te_codegen import PAGE_REGS, PACKETS, Address
from conversion.qwen35_layout import product
from conversion.graph import _layout


def replay(words, const):
    mem = {v: k for k, v in const.items()}
    regs = {0: 0, 14: 123456, 15: 654321, 16: 111111, 17: 222222}
    for j in range((len(mem) + 255) // 256):
        regs[PAGE_REGS[j]] = j * 2048
    result = []
    args = []
    for w in words:
        op, d, a, b, i = cg.decode(w)
        if op == "ld":
            regs[d] = mem[regs[a] + i]
        elif op == "addi":
            regs[d] = regs[a] + i
        elif op == "add":
            regs[d] = regs[a] + regs[b]
        elif op == "custom":
            args.append(regs[a])
            if b is not None:
                args.append(regs[b])
            if i in PACKETS:
                result.append((i, *args))
                args = []
        elif op == "system_ext":
            result.append((i,))
        else:
            raise ValueError(op)
    return result


class OperandTests(unittest.TestCase):
    def test_dynamic_operands(self):
        for n in (1, 257, 1024, 1025, 1536, 2048):
            for chunk in (1, 4, 8, 16):
                plans = [
                    list(
                        cg.program(
                            h,
                            2048,
                            rows=4 * chunk,
                            local_rows=True,
                            trim_rows=True,
                            prepacked=True,
                            direct_cols=n,
                            formatted=True,
                        )
                    )
                    for h in range(32)
                ]
                const = cg._strided_pool(plans)
                for p in plans:
                    words = []
                    cg._strided(words, p, const)
                    expected = [
                        tuple(
                            v.addend + (123456, 654321, 111111, 222222)[v.index]
                            if isinstance(v, Address)
                            else v
                            for v in row
                        )
                        for row in p
                    ]
                    actual = [
                        tuple(v % (1 << 64) for v in row)
                        for row in replay(words, const)
                    ]
                    self.assertEqual(expected, actual)
                if n == 2048 and chunk == 1:
                    before, after = [], []
                    cg._resident(before, plans[0], cg._pool(plans))
                    cg._strided(after, plans[0], const)

                    def loads(seq):
                        return sum(cg.decode(i).op == "ld" for i in seq)

                    self.assertLess(loads(after), loads(before) // 2)

    def test_distribution_batches(self):
        from inference.xh2_te import _prepare, _burst

        for core in (0, 1):
            for tile in range(4):
                for half in (0, 1):
                    for block in range(4):
                        for parity in (0, 1):
                            src = list(
                                _prepare(
                                    core, tile, half, block, parity, formatted=True
                                )
                            )
                            dst = list(_burst(src))
                            if tile // 2 != parity:
                                self.assertEqual(src, dst)
                                continue
                            self.assertEqual(src[:-24], dst[:-24])
                            for i in range(12):
                                self.assertEqual(dst[-24 + i], src[-24 + 2 * i])
                                self.assertEqual(dst[-12 + i], src[-23 + 2 * i])
                                self.assertEqual(
                                    dst[-12 + i], (60, dst[-24 + i][-1] & 255)
                                )
        with self.assertRaises(ValueError):
            list(_burst([(44, 1), (60, 1)] * 12))
        with self.assertRaises(ValueError):
            list(cg.program(0, burst=True))

    def test_options(self):
        with self.assertRaises(ValueError):
            product(2048, strided=True)
        for n in (512, 2048):
            old = product(n, resident=True)
            new = product(n, resident=True, strided=True)
            self.assertEqual(_layout(old), _layout(new))
            self.assertNotEqual(old, new)
