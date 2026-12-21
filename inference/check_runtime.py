"""Compare a project backend in isolation with a vendor run or a saved reference."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def audit_driver():
    modules = {"tcim_lite", "tcim", "pytcim", "_m50_native", "pydev_ctrl"}
    forbidden = ("libtcim", "libhal_xh2", "pytcim", "_m50_native", "pydev_ctrl")
    if any(set(n.split(".")) & modules for n in sys.modules):
        raise RuntimeError("Unexpected vendor module in driver process")
    maps = Path("/proc/self/maps").read_text()
    if any(lib in maps for lib in forbidden):
        raise RuntimeError("Unexpected vendor library in driver process")
    if "xh2_runtime" not in sys.modules:
        raise RuntimeError("Driver implementation was not loaded")
    return sorted(
        {
            os.readlink(fd).split("/")[-1]
            for fd in Path("/proc/self/fd").glob("*")
            if fd.is_char_device() and os.readlink(fd).startswith("/dev/xh2a_")
        }
    )


def probe(args):
    backend = os.environ["M50_RUNTIME"]
    if backend != "vendor":
        # Fail even on a transient vendor import that is later removed.
        class BlockVendor:
            def find_spec(self, fullname, path, target=None):
                blocked = {"tcim_lite", "pytcim", "tcim", "pydev_ctrl"}
                if backend == "driver":
                    blocked.add("_m50_native")
                if fullname.split(".")[0] in blocked:
                    raise ImportError(f"Vendor import attempted: {fullname}")

        sys.meta_path.insert(0, BlockVendor())

    import numpy as np
    from astra import Astra
    from chat import Chat, encode_prompt
    from houmo_gguf import HoumoGGUF

    model = HoumoGGUF(args.model)
    chat = Chat(model)
    managed = args.managed_kv and backend != "vendor"
    engine = Astra(model, args.device, mode="stock", managed_kv=managed)
    if backend == "driver":
        audit_driver()
    ids = encode_prompt(chat.tokenizer, "请简要介绍太阳系的八颗行星。")
    logits, _ = engine._prompt(ids, False, None)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite prefill logits")
    result = dict(
        backend=engine.prefill.get_backend_name(),
        prompt=len(ids),
        logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest(),
        vocab=logits.size,
        tokens=[],
    )
    modes = ["stock"]
    if engine.supported:
        modes.extend(("fast", "direct", "overlap"))
    for mode in modes:
        engine.mode = mode
        tokens = list(engine.generate(ids, set(), args.tokens, cache=False))
        if not result["tokens"]:
            result["tokens"] = tokens
        if len(tokens) != args.tokens or tokens != result["tokens"]:
            raise ValueError(f"Token mismatch in {mode}")
    result["modes"] = modes
    if engine.block == 1:
        engine.mode = "stock"
        for expected in (0, len(ids)):
            cached = list(engine.generate(ids, set(), args.tokens, cache=True))
            if cached != result["tokens"] or engine.stats.cached != expected:
                raise ValueError("Prefix checkpoint mismatch")
        result["cached"] = engine.stats.cached
    if backend == "driver":
        devices = audit_driver()
        expected = {
            f"xh2a_ipu{args.device}",
            f"xh2a_memory_allocator_device{args.device}_ddr",
            f"xh2a_memory_transfer_device{args.device}",
        }
        if not expected.issubset(devices) or result["backend"] != "Xh2Driver":
            raise RuntimeError("Expected an active direct XH2 driver session")
        print("Direct driver verified", devices, file=sys.stderr)
    if backend == "native":
        if any(name.split(".")[0] in {"tcim_lite", "pytcim"} for name in sys.modules):
            raise RuntimeError("Unexpected vendor Python module in native process")
        if "_m50_native" not in sys.modules:
            raise RuntimeError("Project extension not loaded")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--backend", choices=("native", "driver"), default="driver")
    parser.add_argument(
        "--reference",
        type=Path,
        help="Use saved vendor probe JSON without loading any SDK",
    )
    parser.add_argument(
        "--save-reference", type=Path, help="Save the vendor probe in a new file"
    )
    parser.add_argument(
        "--managed-kv",
        action="store_true",
        help="Check project-managed KV against the default vendor path",
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens < 3:
        parser.error("At least three tokens are needed to exercise asynchronous decode")
    if args.probe:
        probe(args)
        return
    results = []
    if args.reference and args.save_reference:
        parser.error("Choose either --reference or --save-reference")
    for backend in ("vendor", args.backend):
        if backend == "vendor" and args.reference:
            results.append(json.loads(args.reference.read_text()))
            continue
        output = subprocess.check_output(
            [sys.executable, "-B", __file__, *sys.argv[1:], "--probe"],
            env=dict(os.environ, M50_RUNTIME=backend),
            text=True,
        )
        result = json.loads(output.strip().splitlines()[-1])
        if backend == "vendor" and args.save_reference:
            with args.save_reference.open("x") as dest:
                json.dump(result, dest, indent=2)
                dest.write("\n")
        print(backend, json.dumps(result), flush=True)
        results.append(result)
    if results[0].get("backend") != "Xh2HalBackend":
        raise SystemExit("Expected a vendor Xh2HalBackend reference")
    if results[0] | {"backend": results[1]["backend"]} != results[1]:
        raise SystemExit("Runtime results differ")
    print("Exact match")


if __name__ == "__main__":
    main()
