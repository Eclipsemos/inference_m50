"""Strip, package and verify the XH2 prefill/decode pair for Intel Instruct."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from build_moe_full import verify


def pack(directory, tools, context, batch=1):
    from houmo_gguf import HoumoGGUF
    import numpy as np
    import torch

    root = directory / f"build-{context}"
    out = root / "pack"
    suffix = "" if batch == 1 else f"-b{batch}"
    scheme = json.loads((directory / "meta.json").read_text())["quant_scheme"]["nodes"][
        "lm_head"
    ]
    prefix = {
        "w4a8h0_ssfp": "Astra-v2-head4",
        "w8a8h0_ssfp": "Intel-Instruct-2507-M50-adapted",
    }[scheme]
    audit = directory / "audit.json"
    if audit.is_file() and json.loads(audit.read_text()).get("independent"):
        prefix = "Astra-BF16-Instruct-2507-M50"
    model = root / f"{prefix}-{context}{suffix}.gguf"
    if model.exists():
        raise FileExistsError(model)
    files = {}
    for phase in ("prefill", "decode"):
        hmm = root / phase / f"qwen3_30b_a3b_{phase}.hmm"
        info = json.loads(
            subprocess.check_output(
                ["readhmm", "--input", "--output", "--mem_usage", hmm]
            )
        )
        verify(info, phase, context, batch)
        files[phase] = hmm
    out.mkdir()
    for item in (directory / "hf_config").iterdir():
        if item.suffix in (".txt", ".json", ".jinja"):
            (out / item.name).symlink_to(item)
    (out / "embedding.pt").symlink_to(directory / "token_embedding.pt")
    prefill, decode = files["prefill"], files["decode"]
    (out / prefill.name).symlink_to(prefill)
    stripped = out / decode.name
    subprocess.run(
        ["hmmstrip", "--strip", "-o", stripped, "-i", prefill, decode], check=True
    )
    staged = out / "staged.gguf"
    subprocess.run(
        [sys.executable, tools / "convert_hm_to_gguf.py", out, "--outfile", staged],
        check=True,
    )
    gguf = HoumoGGUF(staged)
    if gguf.info["context_length"] != context or gguf.info["core_num"] != 2:
        raise ValueError("Incorrect package settings")
    if gguf.embedding.shape != (151936, 2048):
        raise ValueError("Incorrect vocabulary")
    original = torch.load(out / "embedding.pt", map_location="cpu", weights_only=True)[
        "weight"
    ]
    np.testing.assert_array_equal(gguf.embedding, original.numpy())
    with staged.open("rb") as f:
        for name, path in (
            ("prefill.hmm", prefill),
            ("decoder.hmm", stripped),
            ("config.json", out / "config.json"),
            ("tokenizer.json", out / "tokenizer.json"),
        ):
            start, size = gguf.files[name]
            if size != path.stat().st_size:
                raise ValueError(name)
            f.seek(start)
            with path.open("rb") as source:
                while block := source.read(8 << 20):
                    if block != f.read(len(block)):
                        raise ValueError(name)
        f.seek(0)
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    staged.rename(model)
    model.with_suffix(".sha256").write_text(f"{sha}  {model.name}\n")
    print(sha, model, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tools", type=Path, default=Path("/hmdd/gguf-tools"))
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    pack(args.directory.resolve(), args.tools.resolve(), args.context, args.batch)
