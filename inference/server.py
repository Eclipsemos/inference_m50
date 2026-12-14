"""OpenAI-compatible Chat Completions over a pool of resident TCIM engines."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from uuid import uuid4

from chat import Completion
from sampling import Sampling


class Pool:
    def __init__(self, engines):
        self.available = list(engines)
        self.condition = threading.Condition()

    @contextmanager
    def acquire(self, ids):
        with self.condition:
            self.condition.wait_for(lambda: self.available)
            # Rotate idle devices unless one already holds a matching prefix.
            engine = max(
                self.available, key=lambda candidate: candidate.prefix_length(ids)
            )
            self.available.remove(engine)
        try:
            yield engine
        finally:
            with self.condition:
                self.available.append(engine)
                self.condition.notify()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def send_json(self, code, body):
        payload = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def error(self, message, code=400):
        kind = "invalid_request_error" if code < 500 else "server_error"
        self.send_json(
            code, {"error": {"message": message, "type": kind, "code": code}}
        )

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "devices": self.server.devices})
        elif self.path == "/v1/models":
            model = {
                "id": self.server.alias,
                "object": "model",
                "owned_by": "local",
                "created": self.server.created,
            }
            self.send_json(200, {"object": "list", "data": [model]})
        else:
            self.error("Unknown endpoint", 404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.error("Unknown endpoint", 404)
        self.streaming = False
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 16 * 1024 * 1024:
                return self.error("Expected a JSON request of at most 16 MiB", 413)
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            if body.get("model") != self.server.alias:
                return self.error("Unknown model. See /v1/models", 404)
            if type(body.get("stream", False)) is not bool or body.get("n", 1) != 1:
                raise ValueError("Use boolean stream and n=1")
            options = body.get("stream_options") or {}
            if not isinstance(options, dict):
                raise ValueError("Invalid stream_options")
            if body.get("tools") or body.get("response_format"):
                raise ValueError("Tools and structured output are unsupported")
            settings = Sampling(
                **{k: body.get(k, v) for k, v in vars(self.server.defaults).items()}
            )
            limit = body.get(
                "max_completion_tokens", body.get("max_tokens", self.server.limit)
            )
            prompt = self.server.chat.prepare(body.get("messages"), limit)
            result = Completion(
                self.server.chat,
                prompt,
                limit,
                settings,
                cache=self.server.cache,
                stop=body.get("stop"),
            )
            with self.server.pool.acquire(prompt.ids) as engine:
                self.respond(
                    engine,
                    result,
                    body.get("stream", False),
                    options.get("include_usage", False),
                )
        except (ConnectionError, TimeoutError):
            return
        except (ValueError, OverflowError) as exc:
            if not self.streaming:
                self.error(str(exc))
        except Exception as exc:
            self.log_error("Inference failed: %s", exc)
            if not self.streaming:
                self.error("Inference failed", 500)

    def respond(self, engine, result, stream, include_usage):
        meta = {
            "id": "chatcmpl-" + uuid4().hex,
            "created": int(time.time()),
            "model": self.server.alias,
            "object": "chat.completion.chunk" if stream else "chat.completion",
        }
        self.send_response_device = str(engine.device)
        if not stream:
            text = "".join(result.stream(engine))
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": result.reason,
            }
            self.send_json(200, {**meta, "choices": [choice], "usage": result.usage()})
            return
        chunks = result.stream(engine)
        first = next(chunks, None)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.streaming = True

        def event(choices, usage=None):
            payload = {**meta, "choices": choices}
            if include_usage:
                payload["usage"] = usage
            self.wfile.write(
                ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode()
            )

        def delta(fields, reason=None):
            event([{"index": 0, "delta": fields, "finish_reason": reason}])

        delta({"role": "assistant", "content": ""})
        if first is not None:
            delta({"content": first})
        for text in chunks:
            delta({"content": text})
        delta({}, result.reason)
        if include_usage:
            event([], result.usage())
        self.wfile.write(b"data: [DONE]\n\n")

    def end_headers(self):
        if hasattr(self, "send_response_device"):
            self.send_header("X-M50-Device", self.send_response_device)
        super().end_headers()


def serve(engines, chat, args):
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.pool = Pool(engines)
        server.devices = [e.device for e in engines]
        server.chat = chat
        server.alias = args.alias
        server.created = int(time.time())
        server.limit = args.max_tokens
        server.defaults = args.sampling
        server.cache = not args.no_cache
        print(
            f"Serving {args.alias} on http://{args.host}:{server.server_port}/v1",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
