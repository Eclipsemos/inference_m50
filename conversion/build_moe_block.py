"""Build a diagnostic one-layer XH2 pair, not a deployable GGUF."""

import argparse
import json
from pathlib import Path
import subprocess


def build(directory):
    from hmatc.exec.xh2_exec import Xh2Exec

    target = directory / "build"
    target.mkdir()
    meta = json.loads((directory / "meta.json").read_text())
    if meta["kv_cache"]["num_decoder_layers"] != 1:
        raise ValueError("Expected a diagnostic single layer")
    for phase in ("prefill", "decode"):
        name = f"moe_block_{phase}"
        Xh2Exec.build_from_hmonnx(
            output=str(target),
            ncore=2,
            parallel_jobs=6,
            hmonnx=str(directory / meta[phase + "_onnx"]),
            hmm_name=name,
            llm_batch=1,
            flash_attn=2,
            context_length=2048,
            ndevice=1,
            llm_opt=True,
            is_prefill=phase == "prefill",
            prefill_length=256 if phase == "prefill" else None,
        )
        hmm = target / (name + ".hmm")
        info = json.loads(
            subprocess.check_output(
                ["readhmm", "--input", "--output", "--mem_usage", str(hmm)]
            )
        )
        if info["info"]["core_num"] != 2 or info["info"]["target"] != "xh2":
            raise ValueError("Expected a two-core XH2 graph")
        hmm.with_suffix(".json").write_text(json.dumps(info, indent=2))
        print(name, info["mem_usage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory.resolve())
