"""Local greedy completion service for the standalone Qwen3.5 text tower."""

import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from time import perf_counter, time
from uuid import uuid4

import numpy as np

from .qwen35 import TextModel, load, parallel_attention, TABLE
from .qwen35_cache import PrefixCache

MODEL = "qwen3.5-0.8b-xh2"
CHAT = "/v1/chat/completions"
RAW = "/v1/completions"


def parse(body, chat, tokenizer, capacity, model_id=MODEL):
    field = "messages" if chat else "prompt"
    allowed = {"model", field, "n", "stream", "temperature", "max_tokens"}
    if (
        not isinstance(body, dict)
        or body.keys() - allowed
        or body.get("model") != model_id
    ):
        raise ValueError("Check model name and supported request fields")
    count = body.get("max_tokens", 16)
    temp = body.get("temperature", 0)
    if (
        type(count) is not int
        or count < 1
        or body.get("stream", False) is not False
        or type(body.get("n", 1)) is not int
        or body.get("n", 1) != 1
        or type(temp) not in (float, int)
        or temp != 0
    ):
        raise ValueError(
            "Expected positive max_tokens, n=1, stream=false and temperature=0"
        )
    prompt = body.get(field)
    if chat:
        if (
            not isinstance(prompt, list)
            or len(prompt) != 1
            or not isinstance(prompt[0], dict)
            or set(prompt[0]) != {"role", "content"}
            or prompt[0]["role"] != "user"
        ):
            raise ValueError("Expected a single user message")
        prompt = prompt[0]["content"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected non-empty text")
    if chat:
        if "<|" in prompt:
            raise ValueError("Reserved chat token")
        prompt = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompt.encode("utf8")
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids or len(ids) + count - 1 > capacity:
        raise ValueError("Empty input or context exceeded")
    return ids, count


class Worker:
    def __init__(
        self,
        programs,
        device,
        entries,
        linked=False,
        history=False,
        device_greedy=False,
        split_rms=False,
        te_controls=False,
        batched_history=False,
        half_history=False,
        vp_history=False,
        vp_update=False,
        vp_attention=False,
        early_vp=False,
        ring_conv=False,
        two_rows=False,
        scaled_rows=False,
        scaled_linear=False,
    ):
        self.device = device
        self.model = TextModel(
            programs,
            device,
            chunk_size=4,
            linked=linked,
            history=history,
            split_rms=split_rms,
            te_controls=te_controls,
            batched_history=batched_history,
            half_history=half_history,
            vp_history=vp_history,
            vp_update=vp_update,
            vp_attention=vp_attention,
            early_vp=early_vp,
            two_rows=two_rows,
            scaled_rows=scaled_rows,
            scaled_linear=scaled_linear,
            ring_conv=ring_conv,
        )
        self.model.bind()
        self.device_greedy = device_greedy
        if device_greedy:
            self.model.bind_greedy()
        self.cache = PrefixCache(self.model, entries)

    def complete(self, ids, count):
        start = perf_counter()
        hit = self.cache.prepare(ids, count)
        token = ids[-1]
        output = []
        reason = "length"
        for _ in range(count):
            if self.device_greedy:
                token = self.model.next_token(token)
            else:
                scores = self.model.forward(token)
                if not np.isfinite(scores).all():
                    raise RuntimeError("Invalid model scores")
                token = int(scores.argmax())
            if not output:
                first = perf_counter() - start
            output.append(token)
            if token in (248044, 248046):
                reason = "stop"
                break
        return (
            output,
            reason,
            dict(
                device=self.device,
                cached_tokens=hit,
                first_seconds=first,
                seconds=perf_counter() - start,
                token_ids=output,
            ),
        )


class Pool:
    """Reserve a whole card per request. Retire a failed worker until restart."""

    def __init__(self, workers):
        self.idle = list(workers)
        self.active = {w.device for w in workers}
        self.lock = threading.Lock()

    @contextmanager
    def acquire(self, ids):
        with self.lock:
            if not self.idle:
                raise BlockingIOError("No available worker")
            worker = max(self.idle, key=lambda w: w.cache.match(ids))
            self.idle.remove(worker)
        try:
            yield worker
        except Exception:
            with self.lock:
                self.active.remove(worker.device)
            raise
        else:
            with self.lock:
                self.idle.append(worker)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, code, message):
        self.reply(code, {"error": {"message": message, "code": code}})

    def do_GET(self):
        if self.path == "/health":
            pool = self.server.pool
            with pool.lock:
                devices = sorted(pool.active)
            self.reply(
                200 if devices else 503,
                dict(status="ok" if devices else "unavailable", devices=devices),
            )
        elif self.path == "/v1/models":
            self.reply(
                200,
                dict(
                    object="list",
                    data=[
                        dict(
                            object="model",
                            id=self.server.model_id,
                            owned_by="local",
                            created=self.server.created,
                        )
                    ],
                ),
            )
        else:
            self.error(404, "Unknown endpoint")

    def do_POST(self):
        if self.path not in (CHAT, RAW):
            return self.error(404, "Unknown endpoint")
        chat = self.path == CHAT
        tok = self.server.tokenizer
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 65536:
                return self.error(413, "Expected 1 to 65536 bytes")
            body = json.loads(self.rfile.read(size))
            ids, count = parse(
                body, chat, tok, self.server.capacity, self.server.model_id
            )
        except (ValueError, RecursionError):
            return self.error(
                400, "Invalid request, unsupported options or context exceeded"
            )
        try:
            with self.server.pool.acquire(ids) as worker:
                output, reason, metrics = worker.complete(ids, count)
        except BlockingIOError:
            return self.error(503, "No available worker")
        except Exception:
            return self.error(500, "Inference failed, worker retired")
        text = tok.decode(output, skip_special_tokens=True)
        choice = dict(index=0, finish_reason=reason)
        if chat:
            choice["message"] = dict(role="assistant", content=text)
        else:
            choice["text"] = text
        self.reply(
            200,
            dict(
                model=self.server.model_id,
                created=int(time()),
                id=("chatcmpl-" if chat else "cmpl-") + uuid4().hex,
                object="chat.completion" if chat else "text_completion",
                choices=[choice],
                usage=dict(
                    prompt_tokens=len(ids),
                    completion_tokens=len(output),
                    total_tokens=len(ids) + len(output),
                ),
                xh2=metrics,
            ),
        )


def build(
    model,
    tokenizer,
    devices,
    port,
    entries=2,
    parallel=False,
    linked=False,
    history=False,
    device_greedy=False,
    split_rms=False,
    te_controls=False,
    batched_history=False,
    half_history=False,
    vp_history=False,
    vp_update=False,
    vp_attention=False,
    early_vp=False,
    ring_conv=False,
    two_rows=False,
    scaled_rows=False,
    scaled_linear=False,
):
    from tokenizers import Tokenizer

    if not devices or len(set(devices)) != len(devices):
        raise ValueError("Expected distinct M50 devices")
    tok = Tokenizer.from_file(str(tokenizer))
    if (
        tok.token_to_id("<|im_end|>") != 248046
        or tok.token_to_id("<|endoftext|>") != 248044
    ):
        raise ValueError("Check Qwen3.5 tokenizer")
    programs = load(model)
    vp_update |= early_vp
    vp_attention |= early_vp
    vp_history = vp_history or vp_update or vp_attention
    half_history = half_history or vp_history
    batched_history = batched_history or half_history
    history = history or batched_history
    linked = (
        linked
        or two_rows
        or scaled_rows
        or scaled_linear
        or ring_conv
        or history
        or device_greedy
        or split_rms
        or te_controls
    )
    if parallel or linked:
        programs = parallel_attention(programs)
    workers = [
        Worker(
            programs,
            d,
            entries,
            linked,
            history,
            device_greedy,
            split_rms,
            te_controls,
            batched_history,
            half_history,
            vp_history=vp_history,
            vp_update=vp_update,
            vp_attention=vp_attention,
            early_vp=early_vp,
            two_rows=two_rows,
            scaled_rows=scaled_rows,
            scaled_linear=scaled_linear,
            ring_conv=ring_conv,
        )
        for d in devices
    ]
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.model_id = {1024: MODEL, 2048: "qwen3.5-2b-xh2"}[
        programs[0].constants[TABLE].shape[1]
    ]
    server.daemon_threads = False
    server.tokenizer = tok
    server.created = int(time())
    server.capacity = workers[0].model.capacity
    server.pool = Pool(workers)
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--port", type=int, default=18068)
    parser.add_argument("--entries", type=int, default=2)
    parser.add_argument(
        "--split-rms",
        action="store_true",
        help="Reduce hidden RMSNorm in stripes (0.8B only, changes FP32 rounding)",
    )
    parser.add_argument(
        "--te-controls",
        action="store_true",
        help="Use G32E8 DeltaNet controls (0.8B, changes rounding)",
    )
    parser.add_argument(
        "--batched-history",
        action="store_true",
        help="Use fused multiply-add in DeltaNet history (changes FP32 rounding)",
    )
    parser.add_argument("--linked", action="store_true")
    parser.add_argument(
        "--scaled-linear",
        action="store_true",
        help="Extend scaled rows to the 18 DeltaNet layers (requires ring convolution and TE controls)",
    )
    parser.add_argument(
        "--scaled-rows",
        action="store_true",
        help="Fold and rescale 0.8B projections in both prefill and decode (changes rounding)",
    )
    parser.add_argument(
        "--two-rows",
        action="store_true",
        help="Fold residual-weight products in the 0.8B decoder (changes rounding)",
    )
    parser.add_argument(
        "--ring-conv",
        action="store_true",
        help="Rotate the three convolution history slots on the 0.8B decoder",
    )
    parser.add_argument("--device-greedy", action="store_true")
    parser.add_argument(
        "--history",
        action="store_true",
        help="Use linked short-context delta history (changes FP32 rounding)",
    )
    parser.add_argument("--parallel-attention", action="store_true")
    parser.add_argument(
        "--half-history",
        action="store_true",
        help="Store DeltaNet keys and updates in FP16 (implies batched history, changes results)",
    )
    parser.add_argument(
        "--vp-history",
        action="store_true",
        help="Use XH2 vector history dots (implies FP16 history, changes rounding, capacity must be a multiple of 16 up to 256)",
    )
    parser.add_argument(
        "--vp-attention",
        action="store_true",
        help="Experimental FP16 VP grouped attention, implies VP history, capacity 256",
    )
    parser.add_argument(
        "--vp-update",
        action="store_true",
        help="Use VP weighted histories with 256-row capacity",
    )
    parser.add_argument(
        "--early-vp",
        action="store_true",
        help="Start VP attention at position 8 and weighted history at 14 (changes rounding)",
    )
    args = parser.parse_args()
    with build(
        args.model,
        args.tokenizer,
        args.devices,
        args.port,
        args.entries,
        args.parallel_attention,
        args.linked,
        args.history,
        args.device_greedy,
        args.split_rms,
        args.te_controls,
        args.batched_history,
        args.half_history,
        vp_history=args.vp_history,
        vp_update=args.vp_update,
        vp_attention=args.vp_attention,
        early_vp=args.early_vp,
        two_rows=args.two_rows,
        scaled_rows=args.scaled_rows,
        scaled_linear=args.scaled_linear,
        ring_conv=args.ring_conv,
    ) as service:
        print(
            f"Serving {service.model_id} on http://127.0.0.1:{service.server_port}",
            flush=True,
        )
        try:
            service.serve_forever()
        except KeyboardInterrupt:
            pass
