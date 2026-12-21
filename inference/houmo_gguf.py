"""Read single-device Houmo Qwen GGUF files without unpacking weights."""

import json
import math
import mmap
import struct
from pathlib import Path

# Byte widths of fixed-size GGUF metadata types, indexed by gguf_type.
_WIDTH = (1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8)
_STRING, _ARRAY = 8, 9


def _directory(data, *, inspection=False):
    """Read container offsets. Only metadata inspection may accept multi-device packages."""
    pos = 0

    def read(fmt):
        nonlocal pos
        values = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return values

    def string():
        nonlocal pos
        (size,) = read("Q")
        start = pos
        pos += size
        if pos > len(data):
            raise ValueError("Truncated GGUF string")
        return data[start:pos].decode("utf-8")

    def skip(kind, count=1):
        nonlocal pos
        if kind == _STRING:
            for _ in range(count):
                (length,) = read("Q")
                pos += length
        elif kind == _ARRAY:
            element, length = read("IQ")
            if element == _ARRAY:
                raise ValueError("Nested metadata arrays are unsupported")
            skip(element, length)
        elif kind < len(_WIDTH):
            pos += _WIDTH[kind] * count
        else:
            raise ValueError(f"Unknown GGUF type {kind}")
        if pos > len(data):
            raise ValueError("Truncated GGUF metadata")

    magic, version, tensors, fields = read("4sIQQ")
    if magic != b"GGUF" or version != 3:
        raise ValueError("Expected little-endian GGUF v3")
    alignment = 32
    info = {}
    for _ in range(fields):
        key = string()
        (kind,) = read("I")
        if key == "hmm.info" and kind == _STRING:
            info = json.loads(string())
        elif key == "general.alignment" and kind == 4:
            (alignment,) = read("I")
        else:
            skip(kind)

    if not alignment or alignment & (alignment - 1):
        raise ValueError("Invalid GGUF alignment")
    if not isinstance(info, dict) or info.get("target") != "xh2":
        raise ValueError("Expected XH2 hmm.info")
    if not inspection and (info.get("device_num"), info.get("batch")) != (1, 1):
        raise ValueError("Expected a single-device XH2 batch-1 model")

    entries = {}
    for _ in range(tensors):
        name = string()
        (ndim,) = read("I")
        if not 1 <= ndim <= 4:
            raise ValueError(f"Invalid dimensions for {name}")
        size = math.prod(read("Q" * ndim))
        dtype, offset = read("IQ")
        # Houmo stores files as raw GGML_TYPE_I8 arrays.
        if dtype != 24 or name in entries or offset % alignment:
            raise ValueError(f"Invalid embedded file entry {name}")
        entries[name] = (offset, size)

    base = (pos + alignment - 1) // alignment * alignment
    files = {}
    for name, (offset, size) in entries.items():
        if base + offset + size > len(data):
            raise ValueError(f"Truncated embedded file {name}")
        files[name] = (base + offset, size)
    return info, files


class HoumoGGUF:
    def __init__(self, path, *, projector=False):
        self.path = Path(path).resolve(strict=True)
        with self.path.open("rb") as source:
            with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ) as data:
                self.info, self.files = _directory(data)
                required = (
                    {"visual.hmm"}
                    if projector
                    else {
                        "prefill.hmm",
                        "decoder.hmm",
                        "quant_embedding.bin",
                        "tokenizer.json",
                        "config.json",
                    }
                )
                if missing := required.difference(self.files):
                    raise ValueError(f"Missing model files: {sorted(missing)}")
                for name in self.files:
                    if not name.endswith(".hmm"):
                        continue
                    start, size = self.files[name]
                    if size < 8 or data[start + 4 : start + 8] != b"HMM0":
                        raise ValueError(f"Expected a single-device HMM in {name}")
                if projector:
                    return
                import numpy as np

                start, size = self.files["quant_embedding.bin"]
                rank, vocab, width, dtype = struct.unpack_from("<4I", data, start)
                if (rank, dtype) != (2, 1) or size != 16 + vocab * width * 2:
                    raise ValueError("Expected a two-dimensional FP16 embedding table")
                self.embedding = np.memmap(
                    source,
                    dtype="<f2",
                    mode="r",
                    offset=start + 16,
                    shape=(vocab, width),
                )

    def read_text(self, name):
        offset, size = self.files[name]
        with self.path.open("rb") as source:
            source.seek(offset)
            return source.read(size).decode("utf-8")
