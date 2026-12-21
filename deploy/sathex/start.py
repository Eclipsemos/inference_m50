"""One plugin-assigned physical M50 per replica, exposed locally as card 0."""

import os
from pathlib import Path
import sys


def main():
    physical = os.environ["M50_PHYSICAL_ID"]
    if os.environ["M50_DEVICE"] != "0" or physical not in ("0", "1"):
        raise RuntimeError("Unexpected SatHex M50 device mapping")
    if list(Path("/dev").glob("xh2a_ipu*")) != [Path("/dev/xh2a_ipu0")]:
        raise RuntimeError("Expected a single remapped IPU")
    os.environ["M50_RUNTIME"] = "driver"
    print(f"M50 physical={physical} local=0", flush=True)
    args = [
        sys.executable,
        "-B",
        "-u",
        "/app/qwen35.py",
        "-m",
        "/model/qwen.gguf",
        "--serve",
        "--alias",
        "qwen",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--device",
        "0",
        "--no-cache",
    ]
    os.execv(sys.executable, args)


if __name__ == "__main__":
    main()
