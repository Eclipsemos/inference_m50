"""Single-device HMM0 execution on XH2A Linux. No vendor userspace libraries."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from math import prod
from threading import Lock
from weakref import WeakValueDictionary

import numpy as np

if __package__:
    from . import xh2_device as driver
    from .hmm import _graph, _Reader
    from .hmm_execution import describe
    from .hmm_weights import _open, _segments
    from .xh2_packet import parameters, schedule
else:
    import xh2_device as driver
    from hmm import _graph, _Reader
    from hmm_execution import describe
    from hmm_weights import _open, _segments
    from xh2_packet import parameters, schedule


BACKEND = "Xh2Driver"
_devices = WeakValueDictionary()
_lock = Lock()


def get_device_num(backend=BACKEND):
    return driver.count() if backend == BACKEND else 0


def free_bytes(index):
    return _device(index).free_bytes()


def _device(index):
    with _lock:
        dev = _devices.get(index)
        if dev is None:
            dev = _devices[index] = driver.Device(index)
        return dev


class DevManager:
    def __init__(self, ids, backend=BACKEND):
        if len(ids) != 1 or not 0 <= ids[0] < get_device_num(backend):
            raise ValueError("Expected one available XH2 card")
        self.device = _device(ids[0])


class WeightManager:
    def __init__(self, devices):
        self.device = devices.device
        self.sources = {}
        self.workspace = None

    def reserve(self, n):
        if self.workspace is None or self.workspace.size < n:
            self.workspace = self.device.allocate(n)


class Option:
    def __init__(self, device=0):
        self.manager = (
            device
            if isinstance(device, WeightManager)
            else WeightManager(DevManager([device]))
        )
        self.extent = None
        self.dummy = set()

    def set_model_offset(self, offset, size):
        if offset < 0 or size <= 0:
            raise ValueError("Invalid graph extent")
        self.extent = (offset, size)

    def set_dummy_tensors(self, names):
        self.dummy = set(names)

    def enable_host_lazy_loading(self, lazy):
        # File mappings are always demand paged.
        if not lazy:
            raise ValueError("Driver runtime uses demand-paged files")


@dataclass(frozen=True)
class Info:
    shape: tuple
    stride: tuple
    dtype: type
    size: int

    @classmethod
    def parse(cls, tensor, size):
        info = cls(
            tuple(tensor["shape"]),
            tuple(tensor["stride"]),
            np.dtype(tensor["dtype"].lower()).type,
            size,
        )
        if (
            not info.shape
            or len(info.shape) != len(info.stride)
            or min(info.shape) <= 0
            or min(info.stride) < 0
            or np.dtype(info.dtype).kind not in "iuf"
            or info.mem_size > size
            or info.logical > size
        ):
            raise ValueError(f"Invalid tensor span for {tensor['name']}")
        return info

    @property
    def logical(self):
        return prod(self.shape) * np.dtype(self.dtype).itemsize

    @property
    def mem_size(self):
        return (
            sum((n - 1) * s for n, s in zip(self.shape, self.stride))
            + np.dtype(self.dtype).itemsize
        )

    def is_contiguous(self):
        step = np.dtype(self.dtype).itemsize
        for n, s in reversed(list(zip(self.shape, self.stride))):
            if n > 1 and step != s:
                return False
            step *= n
        return True

    def host(self):
        return np.ndarray(
            self.shape,
            self.dtype,
            buffer=np.zeros(self.mem_size, np.uint8),
            strides=self.stride,
        )


class Tensor:
    def __init__(self, info, region):
        if region.size < info.size:
            raise ValueError("Invalid device tensor extent")
        self.info = info
        self._region = region

    def buffer(self):
        return self._region

    def numpy(self):
        raise ValueError("Expected a host ND tensor")

    def set_zero(self):
        self._region.zero()

    def copy_to(self, other):
        if self.info != other.info:
            raise ValueError("Tensor layout mismatch")
        self._region.copy_to(other.buffer())

    def clone(self):
        other = Tensor(self.info, self._region.device.allocate(self._region.size))
        self.copy_to(other)
        return other


class Buffer:
    @classmethod
    def allocate(cls, size, device):
        return cls(_device(device).allocate(size))

    def __init__(self, region):
        self.region = region

    def tensor(self, info, offset, size):
        return Tensor(info, self.region.slice(offset, size))


class Host:
    def __init__(self, array):
        self.array = array

    def numpy(self):
        return self.array


def _upload(device, data):
    src = np.frombuffer(data, dtype=np.uint8)
    region = device.allocate(src.nbytes)
    region.copy_from_host(src)
    return region


def _table(device, buffers):
    return _upload(device, np.array([b.ipu for b in buffers], dtype="<u8"))


def _weights(reader, manager):
    # File offsets of stripped decoder entries resolve against a previously
    # loaded prefill. Limit host staging and individual device allocations.
    segments = _segments(reader)
    shared = manager.sources
    loaded = {}
    regions = []
    block = None
    start = 0
    for i, (key, offset) in enumerate(segments):
        size, _ = key
        if offset is None:
            if key not in shared:
                raise ValueError(f"Missing external weight {i}")
            regions.append(shared[key])
            continue
        if block is None or offset + size > start + block.size:
            start = offset
            end = start + size
            for (length, _), pos in segments[i + 1 :]:
                if pos is None:
                    continue
                if pos + length - start > 512 << 20:
                    break
                end = pos + length
            block = manager.device.allocate(end - start)
            for p in range(start, end, 8 << 20):
                chunk = reader.data[p : min(end, p + (8 << 20))]
                block.copy_from_host(np.frombuffer(chunk, np.uint8), p - start)
        part = block.slice(offset - start, size)
        loaded[key] = part
        regions.append(part)
    if not regions:
        return None, ()
    result = _table(manager.device, regions)
    shared.update(loaded)
    # Later graphs may publish the same key. A table always owns the exact
    # allocations referenced by its device addresses.
    return result, regions


# Linked graphs cache the result of the last synchronous binding check.
# A new identity invalidates every cached check, including users of a shared
# stream. Unrelated graphs may have to recheck once after a binding change.
_link_epoch = object()


def _invalidate_links():
    global _link_epoch
    _link_epoch = object()


class Stream:
    def __init__(self, auto_yield=True):
        self.executor = ThreadPoolExecutor(1)
        self.jobs = []

    def submit(self, fn, *args):
        self.jobs.append(self.executor.submit(fn, *args))
        _invalidate_links()

    def sync(self):
        jobs, self.jobs = self.jobs, []
        # A failed submission must not let the caller rebind live buffers.
        if len(jobs) > 1:
            wait(jobs)
        for job in jobs:
            job.result()


@dataclass
class RunOption:
    rounds: int = 1


class Module:
    vp_history = False
    vp_cache = None

    @property
    def manager(self):
        return self._manager

    @manager.setter
    def manager(self, manager):
        self._manager = manager
        _invalidate_links()

    @property
    def io(self):
        return self._io_table

    @io.setter
    def io(self, table):
        self._io_table = table
        _invalidate_links()

    @property
    def stream(self):
        return self._stream

    @stream.setter
    def stream(self, stream):
        self._stream = stream
        _invalidate_links()

    def new_binding(self):
        """Share read-only code and weights with a fresh stream and tensor table."""
        from copy import copy

        mod = copy(self)
        mod.tensors = {}
        mod.io = None
        mod._launch = None
        mod.stream = Stream()
        return mod

    def __init__(self, r, option):
        graph = _graph(r)
        layout = describe(r, True)
        kernel = layout["kernel"]
        self.row_w8 = layout["name"] == "xh2_row_w8"
        self.vp_history = layout["name"] == "qwen35_vp_history"
        self.vp_cache = {"qwen35_vp_scores": "keys", "qwen35_vp_values": "values"}.get(
            layout["name"]
        )
        self.generated_te = layout["name"] in (
            "m53_te_matmul_2048",
            "m54_te_matmul_2048",
            "m54_te_matmul_4096",
            "m64_te_rows_2048",
        )
        self.cores = layout["core_num"]
        if self.cores not in (1, 2) or (layout["tile_num"], kernel["entry"]) != (
            16,
            0x40000,
        ):
            raise ValueError("Expected an XH2 16-tile graph with one or two cores")
        self.manager = option.manager
        self.device = self.manager.device
        self.inputs = {}
        self.outputs = {}
        sizes = iter(graph["mem_usage"]["inout"])
        for key, infos in (("input", self.inputs), ("output", self.outputs)):
            for t in graph[key]:
                if t["name"] in infos:
                    raise ValueError("Duplicate tensor name")
                infos[t["name"]] = Info.parse(t, next(sizes))
        self.dummy = option.dummy.copy()
        if self.dummy - self.inputs.keys():
            raise ValueError("Unknown dummy inputs")
        self.tensors = {}
        self.stream = Stream()
        self.io = None
        self._launch = None
        start = kernel["file_offset"] + kernel["section_offset"]
        self.code = _upload(
            self.device, r.data[start : start + kernel["section_bytes"]]
        )
        self.sched = _upload(self.device, schedule())
        self.workspace_size = layout["workspace"]["size"]
        if self.workspace_size:
            self.manager.reserve(self.workspace_size)
        self.weight_count = layout["weight_count"]
        self.weights, self.weight_regions = _weights(r, self.manager)

    def get_backend_name(self):
        return BACKEND

    def get_core_num(self):
        return self.cores

    def get_num_inputs(self):
        return len(self.inputs)

    def get_num_outputs(self):
        return len(self.outputs)

    def get_input_name(self, i):
        return list(self.inputs)[i]

    def get_output_name(self, i):
        return list(self.outputs)[i]

    def get_input_info(self, name):
        return self.inputs[name]

    def get_output_info(self, name):
        return self.outputs[name]

    def _get(self, name, output):
        key = (output, name)
        if key not in self.tensors:
            if not output and name in self.dummy:
                raise ValueError(f"Unbound device input {name}")
            info = (self.outputs if output else self.inputs)[name]
            self.tensors[key] = Tensor(info, self.device.allocate(info.size))
        return self.tensors[key]

    def get_dev_input(self, name):
        return self._get(name, False)

    def get_dev_output(self, name):
        return self._get(name, True)

    def _bind(self, name, t, output):
        info = (self.outputs if output else self.inputs)[name]
        if t.buffer().device is not self.device or t.info != info:
            raise ValueError(f"Device or layout mismatch for {name}")
        self.sync()
        self.tensors[output, name] = t
        self.io = None
        self._launch = None

    def set_dev_input(self, name, t):
        self._bind(name, t, False)

    bind_cache = set_dev_input

    def set_dev_output(self, name, t):
        self._bind(name, t, True)

    def set_input(self, name, value):
        info = self.inputs[name]
        if value.shape != info.shape:
            raise ValueError(f"Unexpected input shape for {name}")
        if value.dtype != info.dtype:
            raise ValueError(f"Unexpected input dtype for {name}")
        self.sync()
        b = self.get_dev_input(name).buffer()
        if self.generated_te and info.logical < info.size:
            # The TE reads the entire physical tile, even after the last logical
            # row/column. Clear the full allocation on every input replacement.
            raw = np.zeros(info.size, np.uint8)
            np.ndarray(info.shape, info.dtype, buffer=raw, strides=info.stride)[...] = (
                value
            )
            b.copy_from_host(raw)
        elif info.is_contiguous():
            b.copy_from_host(np.ascontiguousarray(value))
        else:
            host = info.host()
            host[...] = value
            b.copy_from_host(host.base)

    def get_output(self, name):
        self.sync()
        info = self.outputs[name]
        host = info.host()
        self.get_dev_output(name).buffer().copy_to_host(host.base)
        return Host(host)

    def set_stream(self, stream):
        self.sync()
        self.stream = stream

    def _prepare(self):
        workspace = self.manager.workspace if self.workspace_size else None
        if self.vp_cache and (
            not workspace
            or workspace.size < self.workspace_size
            or workspace.ipu % 64
            or self.get_dev_output(self.vp_cache).buffer().ipu % 64
        ):
            raise ValueError("VP attention requires aligned workspace and cache")
        if self.vp_history and (
            not workspace
            or workspace.size < self.workspace_size
            or workspace.ipu % 64
            or self.get_dev_output("delta_state").buffer().ipu % 64
        ):
            raise ValueError("VP history requires aligned workspace and state")
        if self.generated_te and (
            not workspace or workspace.size < self.workspace_size or workspace.ipu % 64
        ):
            raise ValueError("Missing, undersized or unaligned TE workspace")
        if self.io is None:
            refs = [self.get_dev_input(n).buffer() for n in self.inputs]
            refs.extend(self.get_dev_output(n).buffer() for n in self.outputs)
            if (self.generated_te or self.row_w8) and any(buf.ipu % 64 for buf in refs):
                raise ValueError("Generated TE operands require 64-byte alignment")
            self.io = _table(self.device, refs)
        packet = parameters(
            self.sched.ipu,
            workspace.ipu if workspace else 0,
            self.io.ipu,
            len(self.tensors),
            self.weights.ipu if self.weights else 0,
            self.weight_count,
        )
        return workspace, packet

    def _bound_launch(self, timeout_us):
        # Input contents change on each token. Only address changes invalidate
        # the packet. The shared workspace can grow when binding another graph.
        workspace = self.manager.workspace if self.workspace_size else None
        if self._launch is not None:
            io, work, timeout, launch = self._launch
            if self.io is io and workspace is work and timeout_us == timeout:
                return launch
        workspace, packet = self._prepare()
        launch = driver.Launch(self.code, packet, self.cores, timeout_us)
        self._launch = self.io, workspace, timeout_us, launch
        return launch

    def run(self, sync=False, run_option=None):
        workspace, packet = self._prepare()
        rounds = run_option.rounds if run_option else 1
        if sync:
            self.sync()
            self.device.submit(self.code, packet, rounds, self.cores)
        else:
            self.stream.submit(self._execute, workspace, packet, rounds)

    def _execute(self, workspace, packet, rounds):
        # The bound method and workspace keep the launch's allocations live.
        self.device.submit(self.code, packet, rounds, self.cores)

    def sync(self):
        self.stream.sync()


class DecodeFrame:
    """One host transfer for the seven dense inputs of the single-token text graph."""

    @classmethod
    def create(cls, module, embedding):
        """Limit the fast path to the verified, single-token Qwen3.5 text layout."""
        # v1.5 exports one-dimensional position IDs, v1.3 uses [1, 1].
        # All three axes must follow the same ABI.
        time = module.inputs.get("time_position_ids")
        if time is None or time.shape not in ((1,), (1, 1)):
            return None
        expected = {
            "input_1": ((1, 1, 1024), np.float16, 2048),
            "time_position_ids": (time.shape, np.int32, 256),
            "hight_position_ids": (time.shape, np.int32, 256),
            "width_position_ids": (time.shape, np.int32, 256),
            "valid_length": ((1,), np.int32, 256),
            "current_length": ((1,), np.int32, 256),
            "linear_attn_mask": ((1, 1), np.float16, 256),
        }
        if embedding.dtype != np.float16 or embedding.shape != (248320, 1024):
            return None
        for name, (shape, dtype, size) in expected.items():
            info = module.inputs.get(name)
            if (
                info is None
                or (info.shape, info.dtype, info.size) != (shape, dtype, size)
                or not info.is_contiguous()
            ):
                return None
        out = module.outputs.get("logits")
        if (
            not out
            or out.shape != (1, 1, len(embedding))
            or out.dtype != np.float16
            or not out.is_contiguous()
            or out.size != out.logical
        ):
            return None
        return cls(module, embedding, tuple(expected))

    def __init__(self, module, embedding, names):
        self.module = module
        self.embedding = embedding
        offsets = []
        size = 0
        for name in names:
            info = module.inputs[name]
            offsets.append(size)
            size += (info.size + 255) & ~255
        self.host = np.zeros(size, np.uint8)
        self.region = module.device.allocate(size)
        self.inputs = []
        for name, offset in zip(names, offsets):
            info = module.inputs[name]
            t = Tensor(info, self.region.slice(offset, info.size))
            module.set_dev_input(name, t)
            self.inputs.append(
                np.ndarray(
                    info.shape,
                    info.dtype,
                    buffer=self.host,
                    offset=offset,
                    strides=info.stride,
                ).reshape(-1)
            )
        self.inputs[5][0] = 1
        self.inputs[6][0] = 1
        self.logits = np.empty(module.outputs["logits"].shape, np.float16)
        self.out = module.get_dev_output("logits").buffer()
        module._prepare()
        self.table = module.io

    def bind_selector(self, data):
        if self.module.cores != 2 or self.module.generated_te:
            raise ValueError("Expected a two-core GGUF decoder")
        selector = load_bytes(data, Option(self.module.manager))
        expected = Info((32, 2), (8, 4), np.int32, 256)
        if (
            selector.outputs != {"best": expected}
            or selector.inputs != {"logits": self.module.outputs["logits"]}
            or selector.cores != 2
            or selector.generated_te
        ):
            raise ValueError("Unexpected device selector layout")
        selector.set_dev_input("logits", self.module.get_dev_output("logits"))
        self.best = np.empty(expected.shape, np.int32)
        self.best_out = selector.get_dev_output("best").buffer()
        selector._prepare()
        self.selector = selector
        self.selector_table = selector.io

    def _upload(self, token, pos):
        if self.module.io is not self.table:
            raise ValueError("Decoder tensors have been rebound")
        self.module.sync()
        self.inputs[0][:] = self.embedding[token]
        for field in self.inputs[1:5]:
            field[0] = pos
        self.region.copy_from_host(self.host)

    def greedy_step(self, token, pos):
        if self.selector.io is not self.selector_table:
            raise ValueError("Selector tensors have been rebound")
        self._upload(token, pos)
        run_group([self.module, self.selector], prepared=True)
        self.best_out.copy_to_host(self.best)
        # Contiguous vocabulary stripes are ordered by ID, including ties.
        stripe = int(self.best[:, 0].argmax())
        result = int(self.best[stripe, 1])
        width = len(self.embedding) // 32
        if not stripe * width <= result < (stripe + 1) * width:
            raise ValueError("Invalid device token")
        return result

    def step(self, token, pos):
        self._upload(token, pos)
        self.module.device.submit_prepared(
            [self.module._bound_launch(driver._TIMEOUT_US)]
        )
        self.out.copy_to_host(self.logits)
        return self.logits[0]


MAX_GROUP_SIZE = 8


def run_group(modules, *, prepared=False):
    """Execute bound modules in order on one device, retaining all resources."""
    if not 1 <= len(modules) <= MAX_GROUP_SIZE:
        raise ValueError("Invalid XH2 group size")
    device = modules[0].device
    launches = []
    workspaces = []
    for mod in modules:
        if (
            mod.device is not device
            or mod.cores != modules[0].cores
            or mod.generated_te != modules[0].generated_te
        ):
            raise ValueError("Incompatible modules in launch group")
        mod.sync()
        if prepared:
            launches.append(mod._bound_launch(8_000_000 // len(modules)))
        else:
            workspace, packet = mod._prepare()
            workspaces.append(workspace)
            launches.append((mod.code, packet, mod.cores))
    if prepared:
        device.submit_prepared(launches)
    else:
        device.submit_many(launches)


def load(path, option):
    with ExitStack() as stack:
        data = _open(stack, path)
        start, size = option.extent or (0, len(data))
        return Module(_Reader(data, start, size), option)


def load_bytes(data, option):
    """Load a standalone generated HMM0 directly from memory."""
    return Module(_Reader(data, 0, len(data)), option)
