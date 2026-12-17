"""Optional weight-only probe pass. Uses no corpus, questions or target outputs."""

import math
import numpy as np
from model_io import Model


def probe_ids(config):
    """Deterministic synthetic sequences, with recurrent spans and chat boundaries."""
    rng = np.random.default_rng(2507)
    base = config["bos_token_id"]  # first special token in the original tokenizer
    ids = rng.integers(0, base, size=(32, 128))
    for i, row in enumerate(ids):
        # Mix tokens from different parts of the original BPE vocabulary.
        if i % 2 == 0:
            row[:] = rng.integers(0, min(base, 8192), len(row))
        if i % 3 == 0:
            row[32:64] = row[64:96] = row[:32]
        if i % 4 == 1:
            row[::3] = rng.choice([11, 13, 25, 198, 220], len(row[::3]))
        if i % 4 != 3:
            row[:3] = [151644, 872, 198]
            row[58:63] = [151645, 198, 151644, 77091, 198]
    return ids


def _smooth(v, count):
    # Shrink noisy moments, especially those of rarely selected experts.
    normalized = v / v.mean().clip(1.0e-20, None)
    a = normalized.clip(0.04, 256.0) ** 0.625
    a = a.clip(0.25, 16.0)
    return 1.0 + (a - 1.0) * (count / (count + 64.0))


def collect(model, ids, xp=np, *, routed=False):
    """Single layer-streaming prefill. Only the two MoE input statistics survive."""
    c = model.config
    if not c["norm_topk_prob"] or c["hidden_act"] != "silu" or c["rope_scaling"]:
        raise ValueError("Expected original normalized top-k, SiLU, unscaled RoPE")
    h, m, d = c["hidden_size"], c["moe_intermediate_size"], c["head_dim"]
    layers, experts, top = (
        c["num_hidden_layers"],
        c["num_experts"],
        c["num_experts_per_tok"],
    )
    heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
    batch, length = ids.shape
    n = ids.size
    cuda = xp is not np

    def device(a):
        return xp.as_tensor(a, device="cuda") if cuda else a

    def host(a):
        return a.cpu().numpy() if cuda else a

    def norm(x, key):
        inv = 1.0 / xp.sqrt((x * x).mean(-1)[..., None] + c["rms_norm_eps"])
        return x * inv * device(model.get(key + ".weight"))

    def linear(x, key):
        w = device(model.get(key + ".weight"))
        if cuda:
            return (x.bfloat16() @ w.bfloat16().T).float()
        return x @ w.T

    angles = np.outer(np.arange(length), c["rope_theta"] ** (-np.arange(0, d, 2) / d))
    cs = device(np.cos(angles).astype(np.float32)[None, None])
    sn = device(np.sin(angles).astype(np.float32)[None, None])
    mask = device(np.triu(np.full((length, length), -np.inf, np.float32), 1))

    def rope(x):
        a, b = x[..., : d // 2], x[..., d // 2 :]
        cat = xp.cat if cuda else np.concatenate
        return cat((a * cs - b * sn, b * cs + a * sn), -1)

    def attention(x, prefix):
        def project(op, num):
            a = linear(x, prefix + op + "_proj")
            a = a.reshape(batch, length, num, d).swapaxes(1, 2)
            if op != "v":
                a = rope(norm(a, prefix + op + "_norm"))
            if num != heads:
                if cuda:
                    a = a.repeat_interleave(heads // num, dim=1)
                else:
                    a = a.repeat(heads // num, axis=1)
            return a

        q, k, v = project("q", heads), project("k", kv), project("v", kv)
        scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(d) + mask
        probs = xp.exp(scores - xp.amax(scores, -1)[..., None])
        probs = probs / probs.sum(-1)[..., None]
        out = (probs @ v).swapaxes(1, 2).reshape(n, heads * d)
        return linear(out, prefix + "o_proj")

    hidden = np.ones((layers, experts, h) if routed else (layers, h), np.float32)
    intermediate = np.ones((layers, experts, m), np.float32)
    state = device(model.get("model.embed_tokens.weight")[ids.ravel()])
    for layer in range(layers):
        print(f"probe layer {layer + 1}/{layers}", flush=True)
        p = f"model.layers.{layer}."
        state = state + attention(norm(state, p + "input_layernorm"), p + "self_attn.")
        x = norm(state, p + "post_attention_layernorm")
        shared = _smooth((x * x).mean(0), n)
        hidden[layer] = host(shared)

        # A softmax over selected logits equals renormalized top-k softmax.
        logits = host(linear(x, p + "mlp.gate"))
        selected = np.argsort(-logits, axis=1, kind="stable")[:, :top]
        scores = np.take_along_axis(logits, selected, axis=1)
        probs = np.exp(scores - scores[:, :1])
        probs /= probs.sum(1, keepdims=True)
        order = np.argsort(selected.ravel(), kind="stable")
        counts = np.bincount(selected.ravel(), minlength=experts)
        down_stats = device(intermediate[layer].copy())
        y = xp.zeros_like(state)
        start = 0
        for e, count in enumerate(counts.tolist()):
            if not count:
                continue
            loc = order[start : start + count]
            start += count
            tokens = device(loc // top)
            rows = x[tokens]
            prefix = p + f"mlp.experts.{e}."
            g = linear(rows, prefix + "gate_proj")
            u = linear(rows, prefix + "up_proj")
            a = (g / (1.0 + xp.exp((-g).clip(-80.0, 80.0)))) * u
            if routed:
                # The expert contribution is multiplied by its routing probability.
                # Use squared probability for the diagonal output-error estimate.
                weight = device(probs.ravel()[loc, None] ** 2)
                weight = weight / weight.sum().clip(1.0e-20, None)
                effective = 1 / (weight * weight).sum()
                local = _smooth(((rows * rows) * weight).sum(0), effective)
                blend = effective / (effective + 128.0)
                hidden[layer, e] = host(shared + (local - shared) * blend)
                down_stats[e] = _smooth(((a * a) * weight).sum(0), effective)
            else:
                down_stats[e] = _smooth((a * a).mean(0), count)
            if layer + 1 < layers:
                out = linear(a, prefix + "down_proj")
                # Each token can occur only once in this expert's assignment.
                y[tokens] += out * device(probs.ravel()[loc, None])
        intermediate[layer] = host(down_stats)
        state = state + y
    if not np.isfinite(hidden).all() or not np.isfinite(intermediate).all():
        raise ValueError("Non-finite probe statistics")
    return hidden, intermediate


def calibrate(source, output, xp):
    model = Model(source)
    model.check_headers()
    ids = probe_ids(model.config)
    hidden, intermediate = collect(model, ids, xp)
    with open(output, "xb") as f:
        np.savez(f, version=1, hidden=hidden, intermediate=intermediate)
