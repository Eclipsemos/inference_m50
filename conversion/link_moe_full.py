"""Retry only the XH2 link stage after a failed full-size compiler process."""

import argparse
import ast
import json
from pathlib import Path
import shlex
import subprocess

if __package__:
    from .build_moe_full import verify
else:
    from build_moe_full import verify


def options(log, name):
    lines = [
        line.split("hmcc-link ", 1)[1]
        for line in log.splitlines()
        if "command:" in line and "hmcc-link " in line
    ]
    for line in reversed(lines):
        opts = shlex.split(line)
        if opts[-2:] != ["--model-kernel", name]:
            continue
        build = next(
            v.split("=", 1)[1] for v in opts if v.startswith("--model-build-option=")
        )
        attrs = ast.literal_eval(build)
        if attrs["output_name"] != name or attrs["target"] != "xh2":
            raise ValueError(name)
        return build
    raise ValueError("No matching linker options")


def link(base, phase, context, log, batch=1):
    name = f"qwen3_30b_a3b_{phase}"
    directory = base / f"build-{context}" / phase
    work = directory / "tcim" / name
    target = directory / (name + ".hmm")
    tmp = directory / (name + ".relinked.hmm")
    if (
        tmp.exists()
        or target.with_suffix(".json").exists()
        or target.with_suffix(".hmm.incomplete").exists()
    ):
        raise FileExistsError("Existing link or graph report")
    opt = options(log.read_text(), name)
    subprocess.run(
        [
            "hmcc-link",
            "--hmcc-target=xh2",
            "--hmcc-march=v2",
            "--model-info-path",
            work / "model.json",
            "--model-kernel-path",
            work / (name + ".hu.kernel"),
            "--model-bin-path",
            tmp,
            "--log-level=basic",
            "--model-build-option=" + opt,
            "--model-kernel",
            name,
        ],
        check=True,
    )
    info = json.loads(
        subprocess.check_output(["readhmm", "--input", "--output", "--mem_usage", tmp])
    )
    verify(info, phase, context, batch)
    if target.exists():
        target.rename(target.with_suffix(".hmm.incomplete"))
    tmp.rename(target)
    target.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print("Verified standalone link", phase, info["mem_usage"]["total"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("phase", choices=["prefill", "decode"])
    parser.add_argument("log", type=Path)
    parser.add_argument("--context", default=16384, type=int)
    parser.add_argument("--batch", type=int, choices=(1, 4), default=1)
    args = parser.parse_args()
    link(args.directory.resolve(), args.phase, args.context, args.log, args.batch)
