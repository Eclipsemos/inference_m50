"""Fuse greedy selection into the linked 0.8B vocabulary projection."""

from functools import lru_cache
from inference import xh2_runtime as rt
from .xh2_link import Linked
from .qwen35_wide import join
from .qwen35_head import paired_join, reduce2, stripe, SIZES
from .qwen35_te import concatenate
from .qwen35_row import expand, LARGE
from .xh2_row import _row
from .graph import _layout
from .qwen35_wide import reduce4
from .qwen35_te import _rows, N
from .qwen35_kernels import partition, parallel, Kernel, tensor
from inference.xh2_vector import _branch


EOS = (248044, 248046)


def _branch_if(c, a, b, off, kind="bge"):
    kind = {"bne": 1, "blt": 4, "bge": 5}[kind]
    c.words.append((_branch(a, b, off) & ~(7 << 12)) | (kind << 12))


@lru_cache(None, typed=True)
def top(sizes, start, *, paired=False, row=False, suppress_eos=False):
    """Keep one ordered FP32 key and absolute token ID per hart."""
    if (
        type(start) is not int
        or start < 0
        or not 1 <= len(sizes) <= 8
        or any(type(n) is not int or n <= 0 or n > N or n % 128 for n in sizes)
        or start + sum(sizes) > 248320
    ):
        raise ValueError("Invalid vocabulary shard")
    if paired and sizes != SIZES:
        raise ValueError("Expected a full paired shard")
    if row and (paired or sizes != SIZES):
        raise ValueError("Expected one complete single-row shard")
    if suppress_eos and (paired or row or start % 4):
        raise ValueError("EOS selection requires aligned wide scores")
    if row:
        return _row_top(start)
    return parallel(_top_kernel(sizes, start, paired, suppress_eos), "qwen35_top")


def _worker_input(c, i, paired):
    # x28 is tile * 4 + lane (0..2). Cover 256 columns per tile using
    # 88 columns each at offsets 0, 84 and 168. Adjacent lanes overlap
    # by four columns, which is harmless for max with a stable ID tie break.
    ptr = 10 + (i // 2 if paired else i)
    if paired and i % 2:
        c.li(7, 4 * N - 2 * 88)
        c.r("add", ptr, ptr, 7)
    else:
        # x29 = 2 * (84 * x28 - 80 * tile), retained for the ID.
        c.i("srli", 29, 28, 2)
        c.li(6, 160)
        c.r("mul", 29, 29, 6)
        c.li(6, 168)
        c.r("mul", 6, 28, 6)
        c.r("sub", 29, 6, 29)
        c.r("add", ptr, ptr, 29)
    return ptr


def _top_kernel(
    sizes, start, paired, suppress_eos=False, *, worker=False, relative=False
):
    if worker and (sizes != SIZES or suppress_eos):
        raise ValueError("Expected a complete overlapped shard")
    if relative and not (worker and paired and start == 0):
        raise ValueError("Expected a paired worker with a relative ID")
    ports = sizes[::2] if paired else sizes
    c = Kernel(
        [_rows(f"y{i}", n, 0, 1) for i, n in enumerate(ports)],
        [tensor("best", (32, 2), "int32")],
    )
    out = 10 + len(ports)
    partition(c, out, 8)
    c.const(6, 1 / 64)
    c.li(22, 2 * N)
    # Map negative bit patterns b to INT_MIN - b. Both zeroes map
    # to zero. Non-finite keys outrank every finite key for validation.
    c.li(30, -2147483648)
    c.li(8, -2139095039)
    c.li(9, 2139095040)
    c.add(21, 0, 30)
    for i, n in enumerate(sizes):
        if worker:
            ptr = _worker_input(c, i, paired)
        elif paired:
            ptr = stripe(c, i)
        else:
            ptr = 10 + i
            partition(c, ptr, n // 32 * 2)
        # partition left the FP16 byte offset in x29.
        c.i("srli", 19, 29, 1)
        c.li(7, start)
        c.r("add", 19, 19, 7)
        with c.loop(6, 22 if worker else n // 128):
            if paired:
                reduce2(c, ptr, fused=True)
            else:
                reduce4(c, ptr)
            for j in range(4):
                c.word(112 << 25 | (11 + 4 * j) << 15 | (23 + j) << 7 | 83, "fp_raw")
            for j in range(4):
                r = 23 + j
                _branch_if(c, r, 0, 8)
                c.r("sub", r, 30, r)
                _branch_if(c, r, 8, 8)
                c.add(r, 0, 9)
                if suppress_eos:
                    # x19 is the absolute ID of lane zero. Preserve invalid
                    # scores even on excluded lanes for the final check.
                    for token in EOS:
                        if start <= token < start + n and token % 4 == j:
                            c.li(7, token - j)
                            _branch_if(c, 19, 7, 8, "bne")
                            _branch_if(c, r, 9, 16, "bne")
                _branch_if(c, 21, r, 12)
                c.add(21, 0, r)
                c.add(27, j, 19)
            c.add(19, 4)
        start += n
    c.store_word(21, out)
    c.add(out, 4)
    if relative:
        c.r("add", 27, 27, 17)
    c.store_word(27, out)
    if worker:
        # Preserve the 32-slot interface. The first lane also fills slot 3.
        c.i("andi", 6, 28, 3)
        _branch_if(c, 6, 0, 20, "bne")
        c.add(out, 20)
        c.store_word(21, out)
        c.add(out, 4)
        c.store_word(27, out)
    return c


def _row_top(start):
    """Compare signed FP16 keys, widening only the winning value on each hart."""
    c = Kernel([_row("y", LARGE)], [tensor("best", (32, 2), "int32")])
    partition(c, 11, 8)
    partition(c, 10, LARGE // 16)
    c.i("srli", 19, 29, 1)
    c.li(7, start)
    c.r("add", 19, 19, 7)
    c.li(30, -32768)
    c.li(8, -31743)
    c.li(9, 31744)
    c.add(21, 0, 30)
    with c.loop(6, LARGE // 256):
        regs = (*range(12, 19), 20)
        for j, r in enumerate(regs):
            c.word((2 * j) << 20 | 10 << 15 | 1 << 12 | r << 7 | 3, "lh")
        c.add(10, 16)
        for j, r in enumerate(regs):
            _branch_if(c, r, 0, 8)
            c.r("sub", r, 30, r)
            _branch_if(c, r, 8, 8)
            c.add(r, 0, 9)
            _branch_if(c, 21, r, 12)
            c.add(21, 0, r)
            c.add(27, j, 19)
        c.add(19, 8)
    # Non-finite keys (including positive NaNs) must propagate to select.
    _branch_if(c, 21, 9, 8, "blt")
    c.add(21, 0, 9)
    _branch_if(c, 21, 0, 8)
    c.r("sub", 21, 30, 21)
    c.word(122 << 25 | 21 << 15 | 11 << 7 | 83, "fp_raw")
    c.word(32 << 25 | 2 << 20 | 11 << 15 | 7 << 12 | 11 << 7 | 83, "fp_raw")
    c.word(112 << 25 | 11 << 15 | 21 << 7 | 83, "fp_raw")
    c.li(30, -2147483648)
    _branch_if(c, 21, 0, 8)
    c.r("sub", 21, 30, 21)
    c.store_word(21, 11)
    c.add(11, 4)
    c.store_word(27, 11)
    return parallel(c, "qwen35_top")


def select(groups):
    """Reduce stripes in arbitrary order, breaking ties by smaller ID."""
    if type(groups) is not int or not 1 <= groups <= 16:
        raise ValueError("Invalid shard count")
    c = Kernel(
        [tensor("best", (groups, 32, 2), "int32")], [tensor("token", (1,), "int32")]
    )
    c.li(21, -2147483648)
    c.li(9, 2139095040)
    # Each aligned pair holds a signed score key below a nonnegative ID.
    # Shift the key into the high word for signed comparison. Only extract
    # an ID when the key can win, including ties across different stripes.
    for reg in (9, 21):
        c.word(32 << 20 | reg << 15 | 1 << 12 | reg << 7 | 19, "slli")
    with c.loop(6, groups * 4):
        for j in range(8):
            c.i("ld", 12 + j, 10, 8 * j)
        c.add(10, 64)
        for j in range(8):
            c.word(32 << 20 | (12 + j) << 15 | 1 << 12 | (22 + j) << 7 | 19, "slli")
        for j in range(8):
            key = 22 + j
            _branch_if(c, key, 21, 24, "blt")
            c.i("srli", 20, 12 + j, 32)
            _branch_if(c, 21, key, 8, "blt")
            _branch_if(c, 20, 30, 12)
            c.add(21, 0, key)
            c.add(30, 0, 20)
    _branch_if(c, 21, 9, 8, "blt")
    c.li(30, -1)
    c.store_word(30, 11)
    return c.build("qwen35_select")


def shards(steps):
    """Require the exact concatenation tree and the original vocabulary order."""
    leaves = {}
    merges = []
    for i, s in enumerate(steps):
        if s.outputs[0].startswith("logits.y"):
            sizes = tuple(info.shape[-1] for _, info in _layout(s.data)[0])
            if s.data in (paired_join(), expand()):
                sizes = SIZES
            elif s.data != join(sizes):
                raise ValueError("Expected wide projection joins")
            leaves[s.outputs[0]] = (i, s, sizes)
        if s.outputs[0].startswith("logits.join") or s.outputs == ("logits",):
            merges.append((i, s))
    if len(leaves) != 16 or [i for i, _ in merges] != list(
        range(len(steps) - 3, len(steps))
    ):
        raise ValueError("Expected the scheduled 0.8B vocabulary head")
    widths = {name: sum(item[2]) for name, item in leaves.items()}
    expected = list(leaves)
    for k, (_, s) in enumerate(merges):
        names = (
            expected[k * 10 : k * 10 + 10]
            if k < 2
            else [m.outputs[0] for _, m in merges[:2]]
        )
        sizes = tuple(widths[n] for n in names)
        if s.inputs != tuple(names) or s.data != concatenate(sizes):
            raise ValueError("Unexpected vocabulary order")
        widths[s.outputs[0]] = sum(sizes)
    if widths.get("logits") != 248320:
        raise ValueError("Incomplete vocabulary")
    return list(leaves.values())


@lru_cache(None)
def _vp_history(
    packed, *, local_v=False, local_gate=False, local_k=False, dot_ready=False
):
    from .qwen35_history import history

    return history(
        256,
        shared=True,
        columns=True,
        fused=True,
        batched=True,
        wide=True,
        half=True,
        vp=True,
        vp_update=True,
        early_vp=True,
        packed_qk=packed,
        local_v=local_v,
        local_k=local_k,
        dot_ready=dot_ready,
        local_gate=local_gate,
    )


def pack_queries(steps, blobs):
    """Specialize matched producer/consumer pairs in the private greedy code."""
    from .qwen35_conv import normalized_conv
    from .qwen35_controls import controls
    from .qwen35_layout import product

    from collections import Counter

    uses = Counter(key for s in steps for key in s.inputs)
    original = {normalized_conv(ring=True, paired=p): p for p in (False, True)}
    folded = normalized_conv(ring=True, folded=True)
    original[folded] = False
    changed = 0
    for i, step in enumerate(steps[: len(blobs) - 3]):
        if blobs[i] not in original:
            continue
        # The only intervening kernels are a local-row prepacked TE product
        # and scalar controls. Neither accesses the shared VP workspace.
        if (
            blobs[i + 1] != product(32, resident=True, strided=True, burst=True)
            or blobs[i + 2] != controls(folded=blobs[i] == folded)
            or blobs[i + 3] != _vp_history(False)
            or steps[i + 3].inputs[:3] != step.outputs[:3]
            or uses[step.outputs[2]] != 1
        ):
            continue
        blobs[i] = normalized_conv(
            ring=True,
            paired=original[blobs[i]],
            packed_qk=True,
            folded=blobs[i] == folded,
        )
        blobs[i + 3] = _vp_history(True)
        changed += 1
    return changed


class Greedy:
    def __init__(
        self,
        session,
        *,
        linker=Linked,
        tiled_capacity=None,
        dual=False,
        reuse=False,
        staged=False,
        indexed=False,
        stream_projections=False,
        stream_mlp=False,
        trim_mlp=False,
        overlap=False,
        suppress_eos=False,
        split_attention=True,
        packed_qk=True,
        alternate_reads=False,
    ):
        steps = session.variants[0].steps
        parts = shards(steps)
        modules = session.pipelines[0].modules[:-3]
        blobs = [s.data for s in steps[:-3]]
        if staged and packed_qk:
            pack_queries(steps, blobs)
        if staged and split_attention:
            from .qwen35_combined import split_attention as split_outputs

            for idx, data in split_outputs(session.variants[0]).items():
                blobs[idx] = data
        final = select(len(parts))
        self.last = rt.load_bytes(final, session.option)
        buf = self.last.get_dev_input("best").buffer()
        start = 0
        for j, (i, s, sizes) in enumerate(parts):
            blobs[i] = top(
                sizes,
                start,
                paired=s.data == paired_join(),
                row=s.data == expand(),
                suppress_eos=suppress_eos
                and any(start <= token < start + sum(sizes) for token in EOS),
            )
            mod = rt.load_bytes(blobs[i], session.option)
            for arg in mod.inputs:
                mod.set_dev_input(arg, modules[i].get_dev_input(arg))
            info = mod.outputs["best"]
            mod.set_dev_output(
                "best", rt.Tensor(info, buf.slice(j * info.size, info.size))
            )
            if overlap and sizes == SIZES and s.data != expand():
                from .qwen35_layout import product

                # The greedy plan extends the lifetime of each physical score
                # tile. Keep the original session's arena and bindings intact.
                for k, arg in enumerate(mod.inputs):
                    idx = i - len(mod.inputs) + k
                    prev = modules[idx]
                    if (
                        blobs[idx]
                        != product(N, resident=True, strided=True, burst=True)
                        or prev.get_dev_output("y").buffer().ipu
                        != mod.get_dev_input(arg).buffer().ipu
                    ):
                        raise ValueError("Expected contiguous vocabulary products")
                    clone = prev.new_binding()
                    for name in prev.inputs:
                        clone.set_dev_input(name, prev.get_dev_input(name))
                    mod.set_dev_input(arg, clone.get_dev_output("y"))
                    modules[idx] = clone
                mod._previous_top = (start, s.data == paired_join())
            modules[i] = mod
            start += sum(sizes)

        from .qwen35_two_rows import compact_tails_ready

        compact = trim_mlp and stream_mlp and compact_tails_ready(session.variants[0])

        def bind(code):
            return linker(
                [*code, final],
                [*modules, self.last],
                **({"dual": True} if dual else {}),
                **({"reuse": True} if reuse else {}),
                **({"staged": True} if staged else {}),
                **({"indexed": True} if indexed else {}),
                **({"stream_projections": True} if stream_projections else {}),
                **({"stream_mlp": True} if stream_mlp else {}),
                **({"trim_mlp": True} if trim_mlp else {}),
                **({"compact_mlp": True} if compact else {}),
                **({"alternate_reads": True} if compact and alternate_reads else {}),
            )

        self.linked = bind(blobs)
        self.tiled = None
        if tiled_capacity is not None:
            from .qwen35_scores import scores, TILE_POSITION

            if tiled_capacity > TILE_POSITION:
                # Only the instructions change. Both plans bind the same
                # modules, including their persistent caches and output.
                original = scores(tiled_capacity, grouped=True)
                if blobs.count(original) != 6:
                    raise ValueError("Expected six grouped attention kernels")
                new = scores(tiled_capacity, grouped=True, tiled=True)
                self.tiled = bind([new if x == original else x for x in blobs])

    def plan(self, position):
        from .qwen35_scores import TILE_POSITION

        return (
            self.tiled
            if self.tiled is not None and position >= TILE_POSITION
            else self.linked
        )

    def run(self, position=0):
        self.plan(position).run()
        token = int(self.last.get_output("token").numpy()[0])
        if not 0 <= token < 248320:
            raise RuntimeError("Invalid model scores")
        return token
