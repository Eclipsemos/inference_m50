"""Score the calibrated model and baselines on shared validation positions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch

from score import Weights, cases, readbf, run, summarize
from summarize import totals


class LayerWeights(Weights):
    """Read each exported layer sequentially instead of seeking per expert."""

    def __init__(self, directory, mode):
        super().__init__(directory, mode)
        self.region = None
        if self.src is None:
            self.spans = {}
            for key, tensor in self.tensors.items():
                fields = {v.key: v.value for v in tensor.external_data}
                start = int(fields["offset"])
                end = start + int(fields["length"])
                group = self.group(key)
                a, b = self.spans.get(group, (start, end))
                self.spans[group] = min(a, start), max(b, end)

    @staticmethod
    def group(key):
        return ".".join(key.split(".")[:3]) if key.startswith("model.layers.") else key

    def get(self, key, e=None):
        group = self.group(key)
        start, end = self.spans[group]
        if self.region != group:
            with self.path.open("rb") as f:
                f.seek(start)
                self.layer = np.fromfile(f, np.uint8, end - start)
            if self.layer.size != end - start:
                raise ValueError("Incomplete weight data")
            self.region = group
        tensor = self.tensors[key]
        fields = {v.key: v.value for v in tensor.external_data}
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)
        data = np.ndarray(
            tuple(tensor.dims),
            dtype=dtype,
            buffer=self.layer,
            offset=int(fields["offset"]) - start,
        )
        if data.nbytes != int(fields["length"]):
            raise ValueError(key)
        return torch.from_numpy(data if e is None else data[e]).cuda()


def workload():
    prompts, positions, targets, counts = [], [], [], []
    for extended in (False, True):
        seq, indices, labels, sizes = cases(extended)
        positions.extend((len(prompts) + i, j) for i, j in indices)
        prompts.extend(seq)
        targets.extend(labels)
        counts.extend(sizes)
    held = np.load("held.npy", allow_pickle=False)
    if held.shape != (32, 128) or held.dtype != np.int64:
        raise ValueError("Unexpected held-out token shape")
    for row in held.tolist():
        # First 64 tokens are context. Score the second half only.
        positions.extend((len(prompts), j) for j in range(63, 127))
        prompts.append(row[:-1])
        targets.extend(row[64:])
        counts.append(64)
    if len(prompts) != 68 or len(targets) != 3502:
        raise ValueError("Incomplete evaluation set")
    return prompts, positions, targets, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    seq, indices, targets, counts = workload()
    signature = hashlib.sha256(
        json.dumps([seq, indices, targets, counts]).encode()
    ).hexdigest()
    ref_path = Path(f"bf16-{signature}.npy")
    w = LayerWeights(args.directory, args.name)
    if w.src is not None:
        embedding = readbf(w.src, "model.embed_tokens.weight")
    else:
        embedding = (
            torch.load(
                args.directory / "token_embedding.pt",
                map_location="cpu",
                weights_only=True,
            )["weight"]
            .float()
            .numpy()
        )
    logits = run(w, seq, indices, embedding)
    if args.name == "bf16":
        np.save(ref_path, logits.cpu().numpy())
    ref = np.load(ref_path, mmap_mode="r")
    if ref.shape != (len(targets), 151936) or ref.dtype != np.float32:
        raise ValueError("Unexpected BF16 logits")
    rows = []
    pos = 0
    for n in counts:
        sl = slice(pos, pos + n)
        baseline = torch.from_numpy(ref[sl].copy()).cuda()
        row = summarize(logits[sl], baseline, targets[sl], [n])["total"]
        rows.append(row)
        pos += n
    result = dict(
        model=args.name,
        workload=signature,
        original=totals(rows[:36]),
        held_out=totals(rows[36:]),
        cases=rows,
    )
    print(args.name, result["original"], result["held_out"], flush=True)
    with Path(f"{args.name}.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
