"""Group-64 signed SSFP quantization, with FP16 scale rounding in the search."""

import numpy as np


def quantize4(weight, gamma=None, chunk=512):
    # [out, in] -> [groups, 64, out]. gamma^2 approximates the diagonal
    # input second moment under isotropic residuals before the final RMSNorm.
    n, d = weight.shape
    if d % 64 or chunk < 1 or (gamma is not None and gamma.shape != (d,)):
        raise ValueError("Invalid G64 input")
    importance = np.ones(d, np.float32)
    if gamma is not None:
        importance = np.square(gamma.astype(np.float32))
        if not np.isfinite(importance).all() or not importance.max():
            raise ValueError("Invalid norm weights")
        importance /= importance.mean()
    importance = importance.reshape(1, -1, 64)
    codes = np.empty((n, d // 64, 64), np.int8)
    scales = np.empty((n, d // 64, 1), np.float16)
    for offset in range(0, n, chunk):
        rows = slice(offset, offset + chunk)
        x = weight[rows].astype(np.float32).reshape(-1, d // 64, 64)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite source")
        peak = np.maximum(x.max(-1, keepdims=True) / 7, -x.min(-1, keepdims=True) / 8)
        best = np.full_like(peak, np.inf)
        for factor in (1.0, 0.94, 0.88, 0.80, 0.72, 1.06):
            s = peak * factor
            for iteration in range(3):
                s = np.maximum(s, 2**-24).astype(np.float16).astype(np.float32)
                q = np.clip(np.rint(x / s), -8, 7)
                err = ((x - q * s) ** 2 * importance).sum(-1, keepdims=True)
                take = err < best
                np.copyto(codes[rows], q, where=take, casting="unsafe")
                np.copyto(scales[rows], s, where=take, casting="unsafe")
                np.minimum(best, err, out=best)
                if iteration < 2:
                    wq = importance * q
                    s = (wq * x).sum(-1, keepdims=True) / np.maximum(
                        (wq * q).sum(-1, keepdims=True), 1e-20
                    )
        if not np.isfinite(best).all():
            raise ValueError("No representable scale")
    return codes.transpose(1, 2, 0), scales.transpose(1, 2, 0)
