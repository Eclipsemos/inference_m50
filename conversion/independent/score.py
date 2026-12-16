"""Teacher-forced comparison with identical FP32 activations on CUDA."""

import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
import onnx
import torch as t
from tokenizers import Tokenizer
from autoround import Checkpoint


def readbf(src, k):
    return (src.read(k).astype("<u4") << 16).view("<f4")


def dequant(code, scale):
    return (code.float() * scale.float()).reshape(-1, code.shape[-1]).T.contiguous()


class Weights:
    def __init__(self, directory, mode):
        self.mode = mode
        self.src = Checkpoint(directory) if mode in ("bf16", "intel") else None
        if self.src is None:
            path = directory / "hmonnx/decode/decode.onnx"
            self.path = path.parent / "weights.data"
            self.tensors = {
                i.name: i
                for i in onnx.load(path, load_external_data=False).graph.initializer
                if i.external_data
            }

    def get(self, key, e=None):
        x = self.tensors[key]
        fields = {a.key: a.value for a in x.external_data}
        dtype = onnx.helper.tensor_dtype_to_np_dtype(x.data_type)
        shape = tuple(x.dims)
        offset = int(fields["offset"])
        if e is not None:
            shape = shape[1:]
            offset += e * math.prod(shape) * np.dtype(dtype).itemsize
        with self.path.open("rb") as f:
            f.seek(offset)
            return t.from_numpy(
                np.fromfile(f, dtype, math.prod(shape)).reshape(shape)
            ).cuda()

    def linear(self, key):
        if self.src is not None:
            if key in self.src.layers:
                q, s = self.src.layers[key].unpack(self.src.packed(key))
                g = q.shape[1] // len(s)
                return t.from_numpy(q).cuda().float() * t.from_numpy(
                    s.T.copy()
                ).cuda().float().repeat_interleave(g, 1)
            return t.from_numpy(readbf(self.src, key + ".weight")).cuda()
        if ".experts." in key:
            pre, tail = key.split(".experts.")
            e, kind = tail.split(".")
            pre += ".moeblock.expert_" + kind + "_"
            return dequant(
                self.get(pre + "qweight", int(e)),
                self.get(pre + "scale_or_exp", int(e)),
            )
        return dequant(self.get(key + ".qweight"), self.get(key + ".scale_or_exp"))

    def norm(self, key):
        if self.src is not None:
            return t.from_numpy(readbf(self.src, key + ".weight")).cuda()
        return self.get(key + ".norm.get_weight").float()


def cases(extended=False):
    tok = Tokenizer.from_file("source/tokenizer.json")
    file = Path("extended.jsonl" if extended else "cases.jsonl")
    data = [json.loads(x) for x in file.read_text(encoding="utf-8").splitlines()]
    if not extended:
        manifest = [
            json.loads(x)
            for x in Path("quality-b1.jsonl").read_text(encoding="utf-8").splitlines()
        ][1:]
    seq = []
    indices = []
    targets = []
    counts = []
    for i, d in enumerate(data):
        prompt = d["messages"][0]["content"]
        ids = tok.encode(
            "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        ).ids
        ref = tok.encode(d["reference"], add_special_tokens=False).ids
        digest = hashlib.sha256(json.dumps([ids, ref]).encode()).hexdigest()
        if not extended and digest != manifest[i]["ids_sha256"]:
            raise ValueError(i)
        seq.append(ids + ref[:-1])
        targets.extend(ref)
        counts.append(len(ref))
        indices.extend([(i, len(ids) - 1 + j) for j in range(len(ref))])
    return seq, indices, targets, counts


def run(w, seq, indices, embedding):
    batch = len(seq)
    length = max(map(len, seq))
    sizes = t.tensor(list(map(len, seq)), device="cuda")
    keep = t.arange(length, device="cuda")[None, :] < sizes[:, None]
    ids = np.array([a + [0] * (length - len(a)) for a in seq])
    x = t.from_numpy(embedding[ids]).cuda()
    pos = t.arange(length, dtype=t.float32, device="cuda")[:, None]
    theta = pos * 1.0e7 ** (-t.arange(64, device="cuda", dtype=t.float32) / 64)
    c, s = theta.cos(), theta.sin()

    def rope(x):
        a, b = x.chunk(2, -1)
        return t.cat((a * c - b * s, b * c + a * s), -1)

    def rms(x, key):
        return x * t.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-6) * w.norm(key)

    def linear(x, k):
        return x @ w.linear(k).T

    for i in range(48):
        p = f"model.layers.{i}."
        a = p + "self_attn."
        y = rms(x, p + "input_layernorm")
        q, k, v = [
            linear(y, a + kind + "_proj").view(batch, length, -1, 128).transpose(1, 2)
            for kind in "qkv"
        ]
        q = rope(rms(q, a + "q_norm"))
        k = rope(rms(k, a + "k_norm"))
        z = t.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(8, 1), v.repeat_interleave(8, 1), is_causal=True
        )
        x = x + linear(z.transpose(1, 2).reshape(batch, length, -1), a + "o_proj")
        h = rms(x, p + "post_attention_layernorm")[keep]
        p += "mlp."
        scores = linear(h, p + "gate")
        experts = t.argsort(scores, dim=-1, descending=True, stable=True)[:, :8]
        probs = t.softmax(scores.gather(1, experts), 1)
        exp = experts.cpu().numpy()
        y = t.zeros_like(h)
        for e in np.unique(exp):
            rows, cols = np.where(exp == e)
            rows = t.from_numpy(rows).cuda()
            cols = t.from_numpy(cols).cuda()
            prefix = p + f"experts.{e}."
            inp = h[rows]
            mid = t.nn.functional.silu(linear(inp, prefix + "gate_proj")) * linear(
                inp, prefix + "up_proj"
            )
            y[rows] += linear(mid, prefix + "down_proj") * probs[rows, cols, None]
        x[keep] += y
        if not t.isfinite(x).all():
            raise ValueError(i)
        print(w.mode, i, flush=True)
    i, j = zip(*indices)
    return linear(rms(x[list(i), list(j)], "model.norm"), "lm_head")


def summarize(x, ref, targets, counts):
    lp = x.double().log_softmax(-1)
    base = ref.double().log_softmax(-1)
    kl = (base.exp() * (base - lp)).sum(-1)
    nll = -lp[t.arange(len(targets)), targets]
    hit = x.argmax(-1) == t.tensor(targets, device=x.device)
    same = x.argmax(-1) == ref.argmax(-1)

    def metrics(sl):
        return dict(
            tokens=len(nll[sl]),
            hits=int(hit[sl].sum()),
            ppl=math.exp(float(nll[sl].mean())),
            kl=float(kl[sl].mean()),
            agreement=int(same[sl].sum()),
        )

    starts = np.cumsum([0, *counts])
    return dict(
        total=metrics(slice(None)),
        cases=[metrics(slice(i, j)) for i, j in zip(starts, starts[1:])],
    )


if __name__ == "__main__":
    t.backends.cuda.matmul.allow_tf32 = False
    extended = "--extended" in sys.argv
    seq, indices, targets, counts = cases(extended)
    output = Path("extended.json" if extended else "score.json")
    results = {}
    for mode, path in [
        ("bf16", "source"),
        ("astra", "candidate"),
        ("intel_m50", "../autoround/mixed48a"),
        ("intel", "../autoround/Instruct-full"),
    ]:
        w = Weights(Path(path), mode)
        if mode == "bf16":
            embedding = readbf(w.src, "model.embed_tokens.weight")
        if mode == "intel":
            np.testing.assert_array_equal(
                embedding, readbf(w.src, "model.embed_tokens.weight")
            )
        if w.src is None:
            emb = t.load(
                Path(path) / "token_embedding.pt", map_location="cpu", weights_only=True
            )["weight"]
            np.testing.assert_array_equal(embedding.astype(np.float16), emb.numpy())
        out = run(w, seq, indices, embedding if w.src else emb.float().numpy())
        if mode == "bf16":
            ref = out
        results[mode] = summarize(out, ref, targets, counts)
        print(mode, results[mode]["total"], flush=True)
        output.write_text(json.dumps(results, indent=2))
