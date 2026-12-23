"""Compare official 0.8B GGUF logits with the same BF16 histories as XH2."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from inference.engine import QwenEngine
from inference.houmo_gguf import HoumoGGUF
from .compare_m50 import sha
from .verify_qwen35 import compare


class ForcedGGUF:
    """Replay each reference with one full prefill and single-token decode."""

    def __init__(self, engine):
        self.engine = engine
        if engine.block != 1 or engine.prefill.get_backend_name() != "Xh2Driver":
            raise ValueError("Expected single-token XH2 driver decode")

    def reset(self):
        self.prefix = None
        self.position = 0

    def prefill(self, ids):
        self.prefix = list(ids)

    def forward(self, token):
        if self.prefix is not None:
            ids = self.prefix + [token]
            scores, _ = self.engine._prompt(ids, False, None)
            if self.engine.stats.cached:
                raise ValueError("Unexpected prefix cache reuse")
            self.position = len(ids)
            self.prefix = None
        else:
            self.engine._run(self.engine.decode, [token], self.position, None)
            scores = self.engine.decode.get_output("logits").numpy()[0]
            self.position += 1
        return np.asarray(scores).reshape(-1)


def run(path, device, refs):
    model = ForcedGGUF(QwenEngine(HoumoGGUF(path), device, mtp=False))
    return dict(
        device=device,
        gguf_sha256=sha(path),
        teacher_forcing=True,
        samples=[compare(model, ref, teacher_forcing=True) for ref in refs],
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("refs", type=Path, nargs="+")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.gguf, args.device, args.refs)
    with args.o.open("x", encoding="utf8") as out:
        print(json.dumps(result), file=out)
