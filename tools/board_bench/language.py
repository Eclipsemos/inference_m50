"""Run from repo root with PYTHONPATH=inference, M50_RUNTIME=driver."""

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer
from chat import Chat, image_part
from engine import QwenEngine
from houmo_gguf import HoumoGGUF


def text_engine(root, device):
    # Houmo/xh2_qwen3_8b_8k, verified raw FP16 table. Never unpickle the .pt.
    pt = root / "quant_embedding.pt"
    with zipfile.ZipFile(pt) as z, pt.open("rb") as f:
        item = z.getinfo("token_embedding/data/0")
        if (
            item.compress_type != zipfile.ZIP_STORED
            or item.file_size != 151936 * 4096 * 2
        ):
            raise ValueError("unexpected embedding")
        f.seek(item.header_offset + 26)
        off = item.header_offset + 30 + sum(struct.unpack("<HH", f.read(4)))
    emb = np.memmap(pt, "<f2", "r", offset=off, shape=(151936, 4096))
    # Use the normal GGUF loader's two byte ranges, without modifying either HMM.
    with tempfile.NamedTemporaryFile(dir="/dev/shm") as tmp:
        files = {}
        for key, src in [("prefill", "prefill"), ("decoder", "decode")]:
            path = root / ("qwen3_" + src + ".hmm")
            files[key + ".hmm"] = (tmp.tell(), path.stat().st_size)
            with path.open("rb") as f:
                shutil.copyfileobj(f, tmp, 1 << 22)
        tmp.flush()
        model = SimpleNamespace(
            info=dict(name="qwen3_decode", context_length=8192),
            path=tmp.name,
            embedding=emb,
            files=files,
        )
        return QwenEngine(model, device, mtp=False)


class Meter:
    def __init__(self, module):
        self.module = module
        self.calls = []

    def __getattr__(self, name):
        return getattr(self.module, name)

    def run(self, **kw):
        t = clock()
        self.module.run(**kw)
        self.calls.append(clock() - t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--projector", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    if a.projector:
        model = HoumoGGUF(a.path)
        chat = Chat(model)
        tok = chat.tokenizer
        engine = QwenEngine(model, a.device, mtp=False, projector=a.projector)
        jpg = a.image.read_bytes()
        question = (
            "请用中文详细描述图片中的主要动物、它的外观、动作和周围环境，约两百字。"
        )
        prompt = chat.prepare(
            [
                dict(
                    role="user",
                    content=[image_part(jpg), dict(type="text", text=question)],
                )
            ],
            256,
        )
        real = prompt.ids
        stops = chat.stop_ids
    else:
        engine = text_engine(a.path, a.device)
        tok = Tokenizer.from_file(str(a.path / "tokenizer.json"))
        question = "中国的首都是哪里？请用一句话介绍这座城市。"
        real = tok.encode(
            "<|im_start|>user\n"
            + question
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ).ids
        stops = {tok.token_to_id(x) for x in ["<|im_end|>", "<|endoftext|>"]}
    engine.prefill = Meter(engine.prefill)
    engine.decode = Meter(engine.decode)
    assert engine.decode_frame is None
    fixed = tok.encode("春天来了，花园里的花开了。" * 512, add_special_tokens=False).ids

    def run(ids, count, mode, r):
        engine.prefill.calls.clear()
        engine.decode.calls.clear()
        begin = clock()
        visual = engine.vision.encode(jpg, prompt.offset) if mode == "image" else None
        ready = clock()
        stream = engine.generate(
            ids,
            stops if mode in ("image", "chat") else set(),
            count,
            visual=visual,
            cache=False,
        )
        tokens = [next(stream)]
        first = clock()
        for token in stream:
            tokens.append(token)
            last = clock()
        end = clock()
        if len(tokens) < 2 or (mode == "fixed" and len(tokens) != count):
            raise ValueError("invalid output length")
        n = len(tokens) - 1
        api = engine.decode.calls
        record = dict(
            model="VL" if a.projector else "text",
            device=a.device,
            backend=engine.prefill.get_backend_name(),
            mode=mode,
            round=r,
            input=len(ids),
            output=len(tokens),
            vision_ms=(ready - begin) * 1000,
            prefill_api_ms=sum(engine.prefill.calls) * 1000,
            ttft_ms=(first - begin) * 1000,
            decode_tps=n / (last - first),
            tpot_ms=(last - first) * 1000 / n,
            api_tps=len(api) / sum(api),
            calls=len(api),
            elapsed_s=end - begin,
            token_sha256=hashlib.sha256(np.array(tokens, "<i4").tobytes()).hexdigest(),
        )
        if mode in ("image", "chat"):
            record.update(question=question, answer=tok.decode(tokens))
            if visual is not None:
                record.update(image_sha256=hashlib.sha256(jpg).hexdigest())
        print(json.dumps(record, ensure_ascii=False), flush=True)

    run(fixed[:256], 12, "warmup", -1)
    for r in range(a.rounds):
        for size in [256, 1024, 2048]:
            run(fixed[:size], 256, "fixed", r)
        run(real, 256, "image" if a.projector else "chat", r)


if __name__ == "__main__":
    main()
