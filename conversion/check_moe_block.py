"""Compare the truncated MoE block against imported FP16 on the same input IDs."""

import argparse
import json
from pathlib import Path

import torch
from xhquant.api import CacheTensor, HMONNXInference, xhquant_init

from moe_block import VOCAB, build_model


def compare(ref, pred):
    a = ref.reshape(-1, VOCAB)[-1].float().cpu()
    b = pred.reshape(-1, VOCAB)[-1].float().cpu()
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Non-finite logits")
    return {
        "cosine": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        "rmse": (a - b).square().mean().sqrt().item(),
        "reference": a.argmax().item(),
        "exported": b.argmax().item(),
    }


@torch.inference_mode()
def validate(directory, export):
    xhquant_init(None, False)
    meta = json.loads((export / "meta.json").read_text())
    native, _ = build_model(directory, export / "reference")
    native = native.cuda().eval()
    sessions = []
    for key in ("prefill_onnx", "decode_onnx"):
        graph = HMONNXInference(str(export / meta[key]))
        graph.to(torch.device("cuda"))
        graph.exec_device = torch.device("cuda")
        sessions.append(graph)
    results = []
    for length in [1, 17, 29, 128, 256]:
        ids = torch.randint(
            3, VOCAB, (1, length + 1), generator=torch.Generator().manual_seed(42)
        ).cuda()
        ref = native(ids, use_cache=False).logits[0, -2:]
        caches = [
            CacheTensor(torch.zeros(meta["kv_cache"]["shape"], dtype=torch.float16))
            for _ in range(2)
        ]
        row = {"length": length}
        for phase, session, start, count, target in (
            ("prefill", sessions[0], 0, length, ref[0]),
            ("decode", sessions[1], length, 1, ref[1]),
        ):
            token_ids = ids[:, start : start + count]
            if not start:
                token_ids = torch.nn.functional.pad(token_ids, (0, 256 - length))
            embeds = native.get_input_embeddings()(token_ids)
            logits = session(
                embeds,
                torch.tensor([start], dtype=torch.int32, device="cuda"),
                torch.tensor([count], dtype=torch.int32, device="cuda"),
                *caches,
            )
            if isinstance(logits, (list, tuple)):
                logits = logits[0]
            row[phase] = compare(target, logits)
        print(row, flush=True)
        results.append(row)
    (export / "scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    validate(args.directory, args.export)
