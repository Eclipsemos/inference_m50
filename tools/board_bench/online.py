"""Loopback JPEG POST benchmark. No external endpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import multiprocessing as mp
from pathlib import Path
import queue
import socket
import select
import threading
from time import perf_counter as clock, sleep

import cv2
import numpy as np

if __package__:
    from .coco import Detector, evaluate
else:
    from coco import Detector, evaluate


class Server(ThreadingHTTPServer):
    # Bound the server side too, even when stale requests survive a client timeout.
    request_queue_size = 32

    def __init__(self, *args):
        self.slots = threading.BoundedSemaphore(32)
        super().__init__(*args)

    def process_request(self, request, address):
        self.slots.acquire()
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            self.detect()
        except (TimeoutError, ConnectionError):
            self.close_connection = True

    def detect(self):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n < 10_000_000:
            self.send_error(400)
            return
        self.connection.settimeout(1)
        data = self.rfile.read(n)
        if len(data) != n:
            self.close_connection = True
            return
        t = clock()
        pool = self.server.pool
        detector = pool.get()
        delay = clock() - t
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                self.close_connection = True
                return
            result = detector(data)
        finally:
            pool.put(detector)
        result["ms"].insert(0, 1000 * delay)
        content = json.dumps(result, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        try:
            self.wfile.write(content)
        except OSError:
            pass


def serve(model, pipe):
    cv2.setNumThreads(1)
    server = Server(("127.0.0.1", 0), Handler)
    server.pool = queue.Queue()
    for _ in range(4):
        server.pool.put(Detector(model))
    pipe.send(server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    pipe.recv()
    server.shutdown()
    server.server_close()


def client(port, data):
    conn = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request(
            "POST",
            "/detect",
            data,
            {"Content-Type": "image/jpeg", "Connection": "close"},
        )
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(res.status)
        result = json.loads(res.read())
        if not isinstance(result["items"], list) or len(result["ms"]) != 7:
            raise ValueError("invalid response")
        return result
    finally:
        conn.close()


def test(port, imgs, rate, duration, observe=None):
    def send(jpeg, begin):
        try:
            result = client(port, jpeg)
            elapsed = clock() - begin
            if elapsed <= 1:
                if observe is not None:
                    observe(result)
                return ("ok", 1000 * elapsed, result["ms"])
        except socket.timeout:
            pass
        except Exception as exc:
            return ("error", 1000 * (clock() - begin), type(exc).__name__)
        return ("timeout", 1000 * (clock() - begin), None)

    pending = set()
    sent = []
    with ThreadPoolExecutor(32) as pool:
        start = clock()
        for i in range(rate * duration):
            target = start + i / rate
            delay = target - clock()
            if delay > 0:
                sleep(delay)
            pending = {f for f in pending if not f.done()}
            now = clock()
            if len(pending) == 32 or now >= start + duration:
                continue
            future = pool.submit(send, imgs[i % len(imgs)], now)
            pending.add(future)
            sent.append(future)
    rows = [f.result() for f in sent]
    return summarize(rows, rate, duration)


def summarize(rows, rate, duration):
    good = [r for r in rows if r[0] == "ok"]
    times = np.array([r[1] for r in good])
    failed = (len(rows) - len(good)) / max(len(rows), 1)
    metrics = dict(
        rate=rate,
        seconds=duration,
        submitted=len(rows),
        completed=len(good),
        unsent=rate * duration - len(rows),
        timeouts=sum(r[0] == "timeout" for r in rows),
        errors=sum(r[0] == "error" for r in rows),
        failed=failed,
        within_33_ms=int(np.sum(times <= 33)),
        effective_rps=float(np.sum(times <= 33)) / duration,
        throughput=len(good) / duration,
    )
    if good:
        stages = [r[2] for r in good]
        matched = []
        for status, elapsed, parts in good:
            wait, jpeg, prep, put, run, read, post = parts
            matched.append(
                [
                    wait,
                    jpeg,
                    put + run + read,
                    prep + post,
                    elapsed - sum(parts),
                    elapsed,
                ]
            )
        metrics["group_mean_ms"] = np.mean(matched, axis=0).tolist()
        metrics["group_p50_ms"] = np.median(matched, axis=0).tolist()
        metrics["group_p99_ms"] = np.percentile(matched, 99, axis=0).tolist()
        metrics.update(
            p50_ms=np.median(times),
            p99_ms=np.percentile(times, 99),
            stage_p50_ms=np.median(stages, axis=0).tolist(),
            stage_p99_ms=np.percentile(stages, 99, axis=0).tolist(),
        )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--duration", type=int, default=60)
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    if (a.output / "http.jsonl").exists():
        raise FileExistsError("choose a new output directory")
    parent, child = mp.Pipe()
    proc = mp.get_context("spawn").Process(target=serve, args=(a.model, child))
    proc.start()
    try:
        if not parent.poll(45):
            raise TimeoutError("HTTP service startup")
        port = parent.recv()
        imgs = [p.read_bytes() for p in sorted(a.directory.glob("*.jpg"))[:512]]
        if len(imgs) != 512:
            raise ValueError("expected 512 JPEGs")
        evaluate(
            a.directory,
            a.annotations,
            a.model,
            "bbox",
            a.output / "http-ap.jsonl",
            lambda data: client(port, data),
        )
        with (a.output / "http.jsonl").open("x") as f:
            for rate in (25, 50, 100, 125):
                data = test(port, imgs, rate, a.duration)
                print(json.dumps(data), file=f, flush=True)
                print(rate, data["completed"], data["effective_rps"], flush=True)
                sleep(2)
    finally:
        parent.send("stop")
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
