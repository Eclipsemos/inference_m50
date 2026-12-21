"""Compare vendor and native Python interfaces in isolated processes on one M50."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def probe(args):
    if os.environ["M50_RUNTIME"] == "native":
        # Fail even on a transient vendor import that is later removed.
        class BlockVendor:
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".")[0] in {"tcim_lite", "pytcim"}:
                    raise ImportError(f"Vendor import attempted: {fullname}")

        sys.meta_path.insert(0, BlockVendor())

    import numpy as np
    from astra import Astra
    from chat import Chat, encode_prompt
    from houmo_gguf import HoumoGGUF

    model = HoumoGGUF(args.model)
    chat = Chat(model)
    managed = args.managed_kv and os.environ["M50_RUNTIME"] == "native"
    engine = Astra(model, args.device, mode="stock", managed_kv=managed)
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
    if os.environ["M50_RUNTIME"] == "native":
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
    parser.add_argument(
        "--managed-kv",
        action="store_true",
        help="Check native managed KV against the default vendor path",
    )
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens < 3:
        parser.error("At least three tokens are needed to exercise asynchronous decode")
    if args.probe:
        probe(args)
        return
    results = []
    for backend in ("vendor", "native"):
        output = subprocess.check_output(
            [sys.executable, "-B", __file__, *sys.argv[1:], "--probe"],
            env=dict(os.environ, M50_RUNTIME=backend),
            text=True,
        )
        result = json.loads(output.strip().splitlines()[-1])
        print(backend, json.dumps(result), flush=True)
        results.append(result)
    if results[0] != results[1]:
        raise SystemExit("Runtime results differ")
    print("Exact match")


if __name__ == "__main__":
    main()
