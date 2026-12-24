"""Up to 16 consecutive positions per product, ordered state updates."""

from functools import lru_cache

from inference import xh2_runtime as rt
from .block import launch_groups, view, ZERO_PADDED_PORTS
from . import compact_te
from .build_te import build_shape
from .graph import _layout
from .qwen35_prepack import product as prepacked_product
from .qwen35_tiles import product as direct_product
from .qwen35_swiglu import swiglu
from .qwen35_controls import controls
from .qwen35_rms import scale_pack
from .qwen35_conv import projected_conv, normalized_conv
from .qwen35_gate import gate_pack, normalized_gate
from .qwen35_mlp import mlp_pack
from .qwen35_layout import product as formatted_product
from . import qwen35_wide as wide
from .qwen35_te import (
    pack_down,
    CHUNK,
    CHUNKS,
    ROWS,
    N,
    pack,
    matmul,
    reduce_join,
    reduce_tile,
)


@lru_cache(None)
def _product(n, chunk):
    return build_shape(chunk * ROWS, N, n, narrow=True)


def expand(steps, chunk=CHUNK):
    """Emit a shared product or one ordered call per position."""
    if type(chunk) is not int or chunk not in CHUNKS:
        raise ValueError("Invalid batch of positions")
    products = set()
    paired_products = set()
    paired_values = set()
    compact = set()
    folded = {
        scale_pack(two_rows=True, scaled_rows=True): (scale_pack, ()),
        mlp_pack(two_rows=True, scaled_rows=True): (mlp_pack, ()),
        normalized_gate(two_rows=True, scaled_rows=True): (normalized_gate, ()),
        normalized_gate(two_rows=True, scaled_rows=True, folded=True): (
            normalized_gate,
            (),
        ),
        gate_pack("sigmoid_mul", two_rows=True, scaled_rows=True): (
            gate_pack,
            ("sigmoid_mul",),
        ),
    }
    for s in steps:
        ins, outs = _layout(s.data)
        dst = s.outputs[0]
        if ".ct" in dst:
            k, n = ins[1][1].shape[1:]
            if s.data != compact_te.product(k, n):
                raise ValueError("Unrecognized compact product")
            compact.add(dst)
            yield s, None, compact_te.product(k, n, chunk)
            continue
        if ".te" in dst:
            n = outs[0][1].shape[-1]
            if s.data == matmul(n, narrow=True):
                data = _product(n, chunk)
            elif s.data == prepacked_product(n):
                data = prepacked_product(n, chunk)
            elif s.data == formatted_product(
                n, resident=True, strided=True, burst=True
            ):
                data = formatted_product(
                    n, chunk, resident=True, strided=True, burst=True
                )
            elif s.data == formatted_product(n, resident=True, strided=True):
                data = formatted_product(n, chunk, resident=True, strided=True)
            elif s.data == formatted_product(n, resident=True):
                data = formatted_product(n, chunk, resident=True)
            elif s.data == formatted_product(n):
                data = formatted_product(n, chunk)
            elif s.data == direct_product(n):
                data = direct_product(n, chunk)
            else:
                raise ValueError("Prefill requires the M6.5 narrow program")
            products.add(dst)
            yield s, None, data
            continue
        builder = None
        options = {}
        if outs[0][0] == "te_folded":
            if s.data not in folded:
                raise ValueError("Expected a folded projection with rescaled weights")
            builder, args = folded[s.data]
            if builder is mlp_pack and not products.issuperset(s.inputs):
                raise ValueError("Unexpected folded MLP inputs")
            if builder is normalized_gate and s.inputs[0] not in products:
                raise ValueError("Unexpected folded gate input")
            options.update(chunk=1, two_rows=True, scaled_rows=True)
            if builder is normalized_gate and s.data == normalized_gate(
                **options, folded=True
            ):
                options["folded"] = True
        elif outs[0][0] == "te_padded" and ".ca" in dst:
            builder, args = (
                compact_te.pack,
                (ins[0][1].shape[-1], int(dst.rsplit(".ca", 1)[1])),
            )
        elif compact.intersection(s.inputs):
            residual = ins[-1][0] == "residual"
            terms = s.inputs[:-1] if residual else s.inputs
            if not compact.issuperset(terms):
                raise ValueError("Unexpected compact consumers")
            builder, args = compact_te.reduce, (outs[0][1].shape[-1], len(terms))
            options["residual"] = residual
        elif outs[0][0] == "te_padded" and s.data == scale_pack():
            builder, args = scale_pack, ()
            options["chunk"] = 1
        elif outs[0][0] == "te_padded" and ins[0][0] == "part0":
            paired = len(s.inputs) == 2
            if paired:
                if (
                    len(set(s.inputs)) != 2
                    or not products.issuperset(s.inputs)
                    or paired_products.intersection(s.inputs)
                ):
                    raise ValueError("Expected two distinct paired MLP products")
                paired_products.update(s.inputs)
            elif not products.issuperset(s.inputs):
                raise ValueError("Unexpected MLP inputs")
            builder, args = mlp_pack, ()
            options.update(chunk=1, paired=paired, combine=len(outs) == 2)
        elif outs[0][0] == "te_padded" and len(ins) == 3 and ins[0][0] == "y0":
            if s.inputs[0] not in products or products.intersection(s.inputs[1:]):
                raise ValueError("Unexpected normalized gate inputs")
            builder, args = normalized_gate, ()
            paired = s.inputs[0] in paired_values
            if paired:
                paired_values.remove(s.inputs[0])
            options.update(chunk=1, paired=paired, combine=len(outs) == 1)
        elif outs[0][0] == "te_padded" and (
            len(outs) == 2 or (len(outs) == 1 and len(ins) == 2 and ins[1][0] == "b")
        ):
            options["combine"] = len(outs) == 1
            projected = ins[0][0] == "y0"
            if (s.inputs[0] in products) != projected or s.inputs[1] in products:
                raise ValueError("Unexpected attention gate inputs")
            if s.inputs[0] in paired_values:
                options["paired"] = True
                paired_values.remove(s.inputs[0])
            builder, args = gate_pack, ("swiglu" if projected else "sigmoid_mul",)
            options["chunk"] = 1
        elif outs[0][0] == "te_padded" and len(outs) > 1:
            builder, args = pack_down, ()
            options["chunk"] = 1
        elif outs[0][0] == "te_padded":
            builder, args = pack, (ins[0][1].shape[-1], int(dst.rsplit(".a", 1)[1]))
            if outs[0][1].size == ROWS * N * 2:
                options["chunk"] = 1
            if "chunk" in options and s.data == pack(
                *args, sparse_write=True, wide=True, **options
            ):
                options.update(sparse_write=True, wide=True)
            elif s.data == pack(*args, sparse_write=True, **options):
                options["sparse_write"] = True
        elif s.data in (
            projected_conv(paired=True),
            normalized_conv(paired=True),
            normalized_conv(paired=True, ring=True),
        ):
            ring = s.data == normalized_conv(paired=True, ring=True)
            if (
                len(s.inputs) != 3 + int(ring)
                or (ring and s.inputs[-1] != "position")
                or len(set(s.inputs[:2])) != 2
                or not products.issuperset(s.inputs[:2])
                or s.inputs[2] in products
                or paired_products.intersection(s.inputs[:2])
            ):
                raise ValueError("Expected two paired QK and value/gate products")
            paired_products.update(s.inputs[:2])
            paired_values.add(s.inputs[1])
            builder = (
                normalized_conv
                if ring or s.data == normalized_conv(paired=True)
                else projected_conv
            )
            args = ()
            options.update(chunk=1, paired=True)
            if ring:
                options["ring"] = True
        elif s.data in (
            projected_conv(),
            normalized_conv(),
            normalized_conv(ring=True),
            normalized_conv(ring=True, folded=True),
        ):
            if not products.issuperset(s.inputs[:3]) or s.inputs[3] in products:
                raise ValueError("Unexpected projected convolution inputs")
            builder = projected_conv if s.data == projected_conv() else normalized_conv
            if s.data == normalized_conv(ring=True, folded=True):
                options["folded"] = True
            if s.data == normalized_conv(ring=True, **options):
                if s.inputs[4:] != ("position",):
                    raise ValueError("Expected ring position")
                options["ring"] = True
            args = ()
            options["chunk"] = 1
        elif dst.endswith(".ff") and products.intersection(s.inputs):
            if not products.issuperset(s.inputs):
                raise ValueError("Mixed fused gate inputs")
            builder, args = swiglu, (outs[0][1].shape[-1],)
            if args == (3584,) and s.data == swiglu(3584, wide=True, interleaved=True):
                options.update(wide=True, interleaved=True)
            elif args == (3584,) and s.data == swiglu(3584, wide=True):
                options["wide"] = True
            options["chunk"] = 1
        elif dst.endswith(".decay") and products.intersection(s.inputs):
            if s.inputs[0] not in products or not s.inputs[0].endswith(".ab.te"):
                raise ValueError("Unexpected DeltaNet parts")
            builder, args = controls, ()
            if s.data == controls(folded=True):
                options["folded"] = True
            options["chunk"] = 1
        elif s.data == wide.split_join():
            if len(set(s.inputs)) != 2 or not products.issuperset(s.inputs):
                raise ValueError("Expected two Q/gate products")
            builder, args = wide.split_join, ()
            options["chunk"] = 1
        elif products.intersection(s.inputs):
            args = s.inputs
            if ins[-1][0] == "residual":
                args = args[:-1]
                ins = ins[:-1]
                options["residual"] = True
            if not products.issuperset(args):
                raise ValueError("Unexpected projection consumers")
            sizes = tuple(t.shape[-1] for _, t in ins)
            if ins[0][1].size == ROWS * N * 2:
                options["chunk"] = 1
            if len(sizes) > 1 and sum(sizes) == outs[0][1].shape[-1]:
                builder, args = reduce_join, (sizes,)
            else:
                builder, args = reduce_tile, (sizes[0], len(sizes))
            if "chunk" in options and all(n % 128 == 0 for n in sizes):
                candidate = wide.join if builder is reduce_join else wide.tile
                if candidate is wide.tile and len(outs) == 2 and outs[1][0] == "sums":
                    options["sums"] = True
                    if (
                        len(sizes) in (2, 4)
                        and sizes[0] == 1024
                        and options.get("residual")
                        and s.data == wide.tile(*args, **options, two_rows=True)
                    ):
                        options["two_rows"] = True
                if (
                    candidate is wide.tile
                    and options.get("residual")
                    and not options.get("two_rows")
                    and sizes[0] == 1024
                    and len(sizes) in (1, 2)
                    and s.data == wide.tile(*args, **options, combine=True)
                ):
                    options["combine"] = True
                    if paired_products.intersection(s.inputs) or len(
                        set(s.inputs[:-1])
                    ) != len(sizes):
                        raise ValueError("Expected private output projections")
                    paired_products.update(s.inputs[:-1])
                if s.data == candidate(*args, **options):
                    builder = candidate
        if builder and s.data != builder(*args, **options):
            if (
                "chunk" in options
                or builder in (compact_te.pack, compact_te.reduce)
                or s.data != builder(*args, rendezvous=False, **options)
            ):
                raise ValueError("Unrecognized split projection")
        if "chunk" in options:
            options["chunk"] = chunk
        for i in range(chunk):
            yield s, i, builder(*args, row=i, **options) if builder else s.data
    if paired_values:
        raise ValueError("Missing paired attention gate")
    # Each paired product replaces two logical projections.
    count = len(products) + len(paired_products)
    controls_count = sum(n.endswith(".ab.te") for n in products)
    if controls_count and (controls_count, count, len(compact)) != (18, 354, 0):
        raise ValueError("Incomplete DeltaNet product set")
    if (count - controls_count, len(compact)) not in (
        (336, 0),
        (672, 0),
        (0, 264),
        (0, 336),
    ):
        raise ValueError("Unexpected prefill product count")


class Prefill:
    def __init__(
        self,
        session,
        tail,
        group_size,
        chunk=CHUNK,
        *,
        linked=False,
        dual=False,
        reuse=False,
        staged=False,
        indexed=False,
        original_steps=None,
        stream=False,
    ):
        if type(chunk) is not int or chunk not in CHUNKS:
            raise ValueError("Invalid chunk size")
        self.chunk = chunk
        # Preserve the lifetime order of the decoder's large matrix slots.
        # Keep the padded inputs separate so single-token padding stays zero.
        p = session.variants[0]
        pipe = session.pipelines[0]
        lanes, packed, results = {}, {}, {}
        slots = {}
        wide_results = {}
        self.feeds = {}
        modules = []
        blobs = []
        self.linked = None
        lanes_used = []
        kernels = {s.data: m for s, m in zip(p.steps, pipe.modules, strict=True)}
        # The four lanes have the decoder's original activation lifetimes.
        # Only reserve the smaller scalar outputs in these private arenas.
        sizes = {}
        for s in p.steps[:-tail]:
            if (
                ".te" in s.outputs[0]
                or ".ct" in s.outputs[0]
                or _layout(s.data)[1][0][0] in ZERO_PADDED_PORTS
            ):
                continue
            for name in s.outputs:
                a = p.plan["allocation"].get(name)
                if a:
                    slot = a["slot"]
                    sizes[slot] = max(sizes.get(slot, 0), a["size"])
        device = session.option.manager.device
        private = {
            (slot, i): device.allocate(size)
            for slot, size in sizes.items()
            for i in range(chunk)
        }
        # Ordinary folding keeps the original four-row prefill. Rescaled
        # constants must use matching activation packing at every position.
        steps = p.steps if original_steps is None else original_steps
        for step, i, data in expand(steps[:-tail], chunk):
            if data not in kernels:
                kernels[data] = rt.load_bytes(data, session.option)
            mod = kernels[data].new_binding()
            for (arg, info), name in zip(mod.inputs.items(), step.inputs, strict=True):
                key = name, i
                if name in session.state:
                    t = view(session.state[name], info)
                elif name in packed:
                    t = rt.Tensor(info, packed[name])
                elif name in results:
                    t = rt.Tensor(info, results[name])
                elif key in lanes:
                    t = view(lanes[key], info)
                elif name in pipe.feeds:
                    self.feeds[key] = mod, arg
                    lanes[key] = mod.get_dev_input(arg)
                    continue
                else:
                    raise ValueError(f"Unknown prefill input {name}")
                mod.set_dev_input(arg, t)
            for (arg, info), name in zip(
                mod.outputs.items(), step.outputs, strict=True
            ):
                if name in session.state:
                    mod.set_dev_output(arg, view(session.state[name], info))
                elif arg in ZERO_PADDED_PORTS:
                    slot = p.plan["allocation"][name]["slot"]
                    if slot not in slots:
                        slots[slot] = mod.device.allocate(info.size)
                        slots[slot].zero()
                    packed[name] = slots[slot]
                    mod.set_dev_output(arg, rt.Tensor(info, slots[slot]))
                elif mod.generated_te:
                    results[name] = pipe.values[name].buffer()
                    # A trimmed decoder slot fits one token only. The expanded
                    # product holds every row until its last lane consumes it.
                    if results[name].size < info.size:
                        slot = p.plan["allocation"][name]["slot"]
                        if slot not in wide_results:
                            wide_results[slot] = mod.device.allocate(info.size)
                        results[name] = wide_results[slot]
                    mod.set_dev_output(arg, rt.Tensor(info, results[name]))
                else:
                    slot = p.plan["allocation"][name]["slot"]
                    buf = private[slot, i].slice(0, info.size)
                    mod.set_dev_output(arg, rt.Tensor(info, buf))
                    lanes[name, i] = mod.get_dev_output(arg)
            mod._prepare()
            modules.append(mod)
            blobs.append(data)
            lanes_used.append(i)
        # Only four-position batches fit a single link table on all supported
        # schedules. Larger and partial batches retain grouped submissions.
        if linked and chunk == CHUNK and len(modules) <= 4096:
            from .xh2_link import Linked

            self.linked = Linked(
                blobs,
                modules,
                dual=dual,
                reuse=reuse,
                staged=staged,
                indexed=indexed,
                stream_projections=stream,
                stream_mlp=stream,
                trim_mlp=stream,
                stream_chunk=chunk,
                local_values=False,
                local_residuals=False,
            )
        self.groups = list(launch_groups(modules, group_size))
        self.prepared = True
        self.partial = {
            n: list(
                launch_groups(
                    [
                        m
                        for m, i in zip(modules, lanes_used, strict=True)
                        if i is None or i < n
                    ],
                    group_size,
                )
            )
            for n in range(CHUNK, chunk)
        }

    def run(self, rows):
        if not CHUNK <= len(rows) <= self.chunk:
            raise ValueError("Invalid prefill chunk length")
        for (name, i), (mod, arg) in self.feeds.items():
            if i < len(rows):
                mod.set_input(arg, rows[i][name])
        if self.linked is not None and len(rows) == self.chunk:
            self.linked.run()
            return
        for group in self.partial.get(len(rows), self.groups):
            rt.run_group(group, prepared=self.prepared)
