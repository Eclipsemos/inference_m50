"""Compare live XH2 code buffers to file extents for trusted M50 samples."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from inference import xh2_runtime
from inference.hmm_executable import inspect_file


def readback(module, elf):
    if module.code.size != elf["upload_bytes"]:
        raise ValueError("Unexpected device code length")
    sha = hashlib.sha256()
    for offset in range(0, module.code.size, 4 << 20):
        data = np.empty(min(4 << 20, module.code.size - offset), np.uint8)
        module.code.copy_to_host(data, offset)
        sha.update(data)
    if sha.hexdigest() != elf["upload_sha256"]:
        raise ValueError("Device and file images differ")
    return sha.hexdigest()


def verify(path, device):
    images = inspect_file(path, hashes=True)
    if path.suffix == ".gguf":
        members = ["prefill.hmm", "decoder.hmm"]
    else:
        members = [path.name]
    manager = xh2_runtime.WeightManager(xh2_runtime.DevManager([device]))
    for name in members:
        item = images[name]
        if item["format"] != "HMM0":
            raise ValueError("Expected one device")
        opts = xh2_runtime.Option(manager)
        opts.set_model_offset(item["layout"]["file_offset"], item["layout"]["bytes"])
        module = xh2_runtime.load(path, opts)
        sha = readback(module, item["elf"])
        row = dict(
            file=path.name,
            member=name,
            device=device,
            bytes=module.code.size,
            upload_sha256=sha,
        )
        if item["execution"]["name"] == "matmul_2048":
            n = 2048
            a = np.eye(n, dtype=np.float16)[None]
            b = (
                np.random.default_rng(42)
                .integers(-1, 2, (1, n, n), dtype=np.int8)
                .astype(np.float16)
            )
            module.set_input("a", a)
            module.set_input("b", b)
            module.run(sync=True)
            if not np.array_equal(module.get_output("y").numpy(), b):
                raise ValueError("MatMul identity failed")
            if readback(module, item["elf"]) != sha:
                raise ValueError("Code image changed during execution")
            row["identity_elements"] = b.size
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--device", type=int, default=0)
    args = p.parse_args()
    for path in args.files:
        for result in verify(path, args.device):
            print(json.dumps(result), flush=True)
