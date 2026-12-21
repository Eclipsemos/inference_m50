"""Strip, package and verify the XH2 prefill/decode pair for Intel Instruct."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from build_moe_full import verify


def pack(directory, tools, context, batch=1, *, independent=False):
    if independent:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from conversion.pack_gguf import pack as pack_gguf
        from inference.hmm import inspect_model
        from inference.hmm_weights import map_weights
        from inference.houmo_gguf import HoumoGGUF
    else:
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
        info = (
            inspect_model(hmm)
            if independent
            else json.loads(
                subprocess.check_output(
                    ["readhmm", "--input", "--output", "--mem_usage", hmm]
                )
            )
        )
        verify(info, phase, context, batch)
        files[phase] = hmm
    out.mkdir()
    hf = directory / "hf_config"
    embedding = directory / "token_embedding.pt"
    prefill, decode = files["prefill"], files["decode"]
    stripped = out / decode.name
    staged = out / "staged.gguf"
    if independent:
        report = map_weights(prefill, decode, strip=stripped)
        if not report["summary"]["external_headers"]:
            map_weights(prefill, stripped, original=decode)
        pack_gguf(hf, prefill, stripped, embedding, staged, name=prefix)
    else:
        for item in hf.iterdir():
            if item.suffix in (".txt", ".json", ".jinja"):
                (out / item.name).symlink_to(item)
        (out / "embedding.pt").symlink_to(embedding)
        (out / prefill.name).symlink_to(prefill)
        subprocess.run(
            ["hmmstrip", "--strip", "-o", stripped, "-i", prefill, decode], check=True
        )
        subprocess.run(
            [sys.executable, tools / "convert_hm_to_gguf.py", out, "--outfile", staged],
            check=True,
        )
    gguf = HoumoGGUF(staged)
    if gguf.info["context_length"] != context or gguf.info["core_num"] != 2:
        raise ValueError("Incorrect package settings")
    if gguf.embedding.shape != (151936, 2048):
        raise ValueError("Incorrect vocabulary")
    original = torch.load(embedding, map_location="cpu", weights_only=True)["weight"]
    np.testing.assert_array_equal(gguf.embedding, original.numpy())
    with staged.open("rb") as f:
        for name, path in (
            ("prefill.hmm", prefill),
            ("decoder.hmm", stripped),
            ("config.json", hf / "config.json"),
            ("tokenizer.json", hf / "tokenizer.json"),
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
    del gguf
    staged.rename(model)
    model.with_suffix(".sha256").write_text(f"{sha}  {model.name}\n")
    print(sha, model, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tools", type=Path, default=Path("/hmdd/gguf-tools"))
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=1)
    parser.add_argument(
        "--independent", action="store_true", help="Use the project HMM and GGUF tools"
    )
    args = parser.parse_args()
    pack(
        args.directory.resolve(),
        args.tools.resolve(),
        args.context,
        args.batch,
        independent=args.independent,
    )
