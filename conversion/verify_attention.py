"""Compare device KV reuse with full-sequence causal attention."""

import numpy as np

from .attention import Attention, build_attention
from .check_kernels import report, check


def reference(q, k, v):
    groups = q.shape[1] // k.shape[1]
    keys = np.repeat(k.astype(np.float64), groups, axis=1)
    values = np.repeat(v.astype(np.float64), groups, axis=1)
    scores = np.einsum("thd,shd->hts", q, keys) / np.sqrt(q.shape[-1])
    scores[:, np.triu(np.ones((len(q), len(k)), bool), 1)] = -np.inf
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return np.einsum(
        "hts,shd->thd", weights / weights.sum(-1, keepdims=True), values
    ).astype(np.float32)


CONFIGS = ((7, 2, 2, 8), (11, 4, 2, 16), (9, 4, 1, 32))


def cases(device):
    rng = np.random.default_rng(58)
    for t, h, g, d in CONFIGS:
        q, k, v = [
            rng.normal(size=(t, heads, d)).astype(np.float32) for heads in (h, g, g)
        ]
        y = reference(q, k, v)
        row = check(
            device,
            build_attention(t, h, g, d, t),
            dict(q=q, k=k, v=v, position=np.array([0], np.int32)),
            dict(y=y, keys=k, values=v),
            atol=2e-6,
            rtol=2e-6,
        )
        op = Attention(h, g, d, t, device)
        for chunks in ([3, t - 5, 1, 1], [1] * t, [t]):
            op.reset()
            result = []
            for length in chunks:
                a = op.position
                s = slice(a, a + length)
                result.append(op(q[s], k[s], v[s]))
                mod = op.modules[length]
                for name, data in (("keys", k), ("values", v)):
                    np.testing.assert_array_equal(
                        mod.get_output(name).numpy()[: op.position], data[: op.position]
                    )
            out = np.concatenate(result)
            np.testing.assert_allclose(out, y, atol=2e-6, rtol=2e-6)
            row["max_error"][str(len(chunks))] = float(np.max(np.abs(out - y)))
        try:
            op(q[:1], k[:1], v[:1])
        except ValueError:
            assert op.position == t
        else:
            raise ValueError("Expected cache overflow rejection")
        yield row


if __name__ == "__main__":
    report(cases)
