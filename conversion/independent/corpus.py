"""Calibrate MoE channel weights with disjoint natural text windows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def windows(lines, encode, count, length, seed):
    rng = np.random.default_rng(seed)
    seen = set()
    chunks = []
    for i in rng.permutation(len(lines)):
        text = json.loads(lines[i])["text"].strip()
        if not text or text in seen:
            continue
        seen.add(text)
        ids = encode(text)
        if len(ids) < length:
            continue
        start = int(rng.integers(len(ids) - length + 1))
        chunks.append(ids[start : start + length])
        if len(chunks) == count:
            return np.asarray(chunks, dtype=np.int64)
    raise ValueError("Too few distinct documents")


def main():
    import torch
    from tokenizers import Tokenizer
    from model_io import Model
    from calibration import collect

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("--source", type=Path, default=Path("source"))
    args = p.parse_args()
    source = Model(args.source)
    source.check_headers()
    tok = Tokenizer.from_file(str(args.source / "tokenizer.json"))
    data = args.corpus.read_bytes()
    ids = windows(
        data.splitlines(),
        lambda x: tok.encode(x, add_special_tokens=False).ids,
        160,
        128,
        2507,
    )
    if len({row.tobytes() for row in ids}) != len(ids):
        raise ValueError("Duplicate windows")
    train, held = ids[:128], ids[128:]
    audit = dict(
        corpus=args.corpus.name,
        sha256=hashlib.sha256(data).hexdigest(),
        calibration_tokens=train.size,
        held_out_tokens=held.size,
        calibration_sha256=hashlib.sha256(train.tobytes()).hexdigest(),
        held_out_sha256=hashlib.sha256(held.tobytes()).hexdigest(),
    )
    print(audit, flush=True)
    np.save("held.npy", held)
    hidden, intermediate = collect(source, train, torch, routed=True)
    with open("probe.npz", "xb") as f:
        np.savez(f, version=2, hidden=hidden, intermediate=intermediate)
    audit["profile_sha256"] = hashlib.sha256(Path("probe.npz").read_bytes()).hexdigest()
    Path("calibration.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
