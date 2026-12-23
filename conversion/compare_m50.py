"""Time identical streamed token requests against the vendor and project paths."""

import argparse
from contextlib import contextmanager
import gc
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
from threading import Thread
from time import perf_counter, sleep
from urllib.request import Request, urlopen

import numpy as np
from inference.engine import QwenEngine
from inference.sampling import greedy
from .qwen35_greedy import EOS
from inference.houmo_gguf import HoumoGGUF
from inference import xh2_runtime as rt
from .qwen35 import load, parallel_attention, TextModel, TABLE

PROMPTS = ([760, 6511, 314, 9338, 369], [96328, 102357, 96878])

# Fit both fixed prompts and every decode input in the 256-position package.
MAX_OUTPUT = 256 - max(map(len, PROMPTS)) + 1


def divergence(trials):
    """Preserve the first differing generated ID for each GGUF request."""
    result = []
    for i, (a, b) in enumerate(
        zip(trials[0]["samples"], trials[1]["samples"], strict=True)
    ):
        if a["ids"] != b["ids"] or len(a["tokens"]) != len(b["tokens"]):
            raise ValueError("Different prompts or output lengths")
        for j, (x, y) in enumerate(zip(a["tokens"], b["tokens"])):
            if x != y:
                result.append(dict(request=i, offset=j, vendor=x, driver=y))
                break
    return result


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def measure(url, ids, n):
    req = Request(
        url + "/completion",
        json.dumps(
            dict(
                prompt=ids,
                n_predict=n,
                temperature=0,
                return_tokens=True,
                cache_prompt=False,
                ignore_eos=True,
                stream=True,
            )
        ).encode(),
        {"Content-Type": "application/json"},
    )
    start = perf_counter()
    tokens = []
    arrivals = []
    text = []
    with urlopen(req, timeout=100) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("content"):
                text.append(event["content"])
            if event["tokens"]:
                tokens.extend(event["tokens"])
                arrivals.extend([perf_counter() - start] * len(event["tokens"]))
            if event["stop"]:
                if (
                    event["tokens_evaluated"] != len(ids)
                    or event["tokens_predicted"] != n
                    or event["timings"]["cache_n"] != 0
                    or len(tokens) != n
                    or arrivals[-1] <= arrivals[0]
                ):
                    raise ValueError("Unexpected token count, timing or prefix reuse")
                break
        else:
            raise ValueError("Missing terminal event")
    return dict(
        ids=ids,
        tokens=tokens,
        content="".join(text),
        first=arrivals[0],
        last=arrivals[-1],
        total=perf_counter() - start,
        decode_tps=(n - 1) / (arrivals[-1] - arrivals[0]),
    )


class Stream(BaseHTTPRequestHandler):
    """Private benchmark adapter, bound to loopback for this process only."""

    def do_POST(self):
        size = int(self.headers["Content-Length"])
        if self.path != "/completion" or not 0 < size <= 4096:
            return self.send_error(400)
        body = json.loads(self.rfile.read(size))
        ids = body["prompt"]
        n = body["n_predict"]
        if ids not in PROMPTS or type(n) is not int or not 2 <= n <= MAX_OUTPUT:
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def event(**data):
            self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
            self.wfile.flush()

        decoder = None
        if getattr(self.server, "tokenizer", None) is not None:
            from tokenizers.decoders import DecodeStream

            decoder = DecodeStream(skip_special_tokens=False)
        sent = 0
        try:
            for t in self.server.generate(ids, n):
                if decoder is None:
                    event(tokens=[t], stop=False)
                else:
                    content = decoder.step(self.server.tokenizer, t) or ""
                    event(tokens=[t], content=content, stop=False)
                sent += 1
        except TimeoutError as exc:
            # BaseHTTPRequestHandler normally swallows TimeoutError and
            # leaves the client with a generic missing terminal event.
            raise RuntimeError(
                f"Stream timed out with {len(ids)} input tokens after {sent}/{n} outputs"
            ) from exc
        event(
            tokens=[],
            stop=True,
            tokens_evaluated=len(ids),
            tokens_predicted=n,
            timings=dict(cache_n=0),
        )


@contextmanager
def project(
    path,
    device,
    independent,
    *,
    text=False,
    tokenizer_path=None,
    gguf_greedy=False,
    suppress_eos=False,
    linked=False,
    history=False,
    device_greedy=False,
    split_rms=False,
    te_controls=False,
    paired_conv=False,
    batched_history=False,
    half_history=False,
    vp_history=False,
    vp_update=False,
    vp_attention=False,
    early_vp=False,
    two_rows=False,
    scaled_rows=False,
    scaled_linear=False,
    ring_conv=False,
    row_head=False,
    paired_mlp=None,
    paired_qkv=None,
    combined=None,
):
    exclude = EOS if suppress_eos else ()
    if independent:
        programs = parallel_attention(load(path))
        if programs[0].constants[TABLE].shape[1] != 1024:
            raise ValueError("Expected the 0.8B comparison model")
        model = TextModel(
            programs,
            device,
            chunk_size=4,
            suppress_eos=suppress_eos,
            linked=linked,
            history=history,
            split_rms=split_rms,
            te_controls=te_controls,
            paired_conv=paired_conv,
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
            row_head=row_head,
            paired_mlp=paired_mlp,
            paired_qkv=paired_qkv,
            combined=combined,
        )
        model.bind()
        if device_greedy:
            model.bind_greedy()

        def generate(ids, n):
            model.reset()
            model.prefill(ids[:-1])
            token = ids[-1]
            for _ in range(n):
                if device_greedy:
                    token = model.next_token(token)
                    yield token
                    continue
                scores = model.forward(token)
                if not np.isfinite(scores).all():
                    raise ValueError("Invalid scores")
                token = greedy(scores, exclude=exclude)
                yield token
    else:
        engine = QwenEngine(HoumoGGUF(path), device, mtp=False)
        if gguf_greedy:
            from .fp16_top import build

            engine.enable_device_greedy(build())
        if engine.prefill.get_backend_name() != "Xh2Driver":
            raise ValueError("Set M50_RUNTIME=driver")

        def generate(ids, n):
            yield from engine.generate(
                ids, set(), n, cache=False, greedy_exclude=exclude
            )
            if engine.stats.cached:
                raise ValueError("Unexpected cache hit")

    with HTTPServer(("127.0.0.1", 0), Stream) as server:
        if text:
            from tokenizers import Tokenizer

            if independent:
                server.tokenizer = Tokenizer.from_file(str(tokenizer_path))
            else:
                server.tokenizer = Tokenizer.from_str(
                    HoumoGGUF(path).read_text("tokenizer.json")
                )
        server.generate = generate
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@contextmanager
def vendor(root, gguf, device, port):
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=str(root / "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""),
    )
    cmd = [
        str(root / "bin/llama-server"),
        "-m",
        str(gguf),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        str(device),
        "-np",
        "1",
        "-ngl",
        "99",
        "--no-warmup",
    ]
    proc = subprocess.Popen(cmd, env=env)
    try:
        for _ in range(90):
            if proc.poll() is not None:
                raise ValueError("Vendor server exited")
            try:
                with urlopen(url + "/health", timeout=2) as r:
                    if json.load(r)["status"] == "ok":
                        break
            except OSError:
                pass
            sleep(1)
        else:
            raise TimeoutError("Vendor startup")
        yield url
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run(
    root,
    gguf,
    compiled,
    port,
    rounds,
    n,
    *,
    linked=False,
    history=False,
    device_greedy=False,
    gguf_only=False,
    extra_gguf=(),
    text=False,
    tokenizer_path=None,
    gguf_greedy=False,
    suppress_eos=False,
    split_rms=False,
    te_controls=False,
    paired_conv=False,
    batched_history=False,
    half_history=False,
    vp_history=False,
    vp_update=False,
    vp_attention=False,
    early_vp=False,
    two_rows=False,
    scaled_rows=False,
    scaled_linear=False,
    ring_conv=False,
    row_head=False,
    paired_mlp=None,
    paired_qkv=None,
    combined=None,
    diagnostics=None,
):
    if suppress_eos and gguf_greedy:
        raise ValueError("GGUF device greedy does not support EOS suppression")
    vp_update |= early_vp
    vp_attention |= early_vp
    vp_history = vp_history or vp_update or vp_attention
    if text and not gguf_only and tokenizer_path is None:
        raise ValueError("Compiled text comparison requires --tokenizer")
    if tokenizer_path is not None and (gguf_only or not text):
        raise ValueError("--tokenizer requires a compiled package and --text")
    if combined is not None and gguf_only:
        raise ValueError("Combined outputs require a compiled package")
    if paired_qkv is not None and gguf_only:
        raise ValueError("Paired QKV requires a compiled package")
    if paired_mlp is not None and gguf_only:
        raise ValueError("Paired MLP requires a compiled package")
    if (two_rows or scaled_rows or scaled_linear) and gguf_only:
        raise ValueError("Two-row projections require a compiled package")
    if ring_conv and gguf_only:
        raise ValueError("Ring convolution requires a compiled package")
    if row_head and gguf_only:
        raise ValueError("Single-row head requires a compiled package")
    if vp_history and gguf_only:
        raise ValueError("VP history requires a compiled package")
    half_history = half_history or vp_history
    batched_history = batched_history or half_history
    history = history or batched_history
    linked = (
        linked
        or two_rows
        or scaled_rows
        or scaled_linear
        or ring_conv
        or row_head
        or paired_mlp is not None
        or paired_qkv is not None
        or combined is not None
        or history
        or device_greedy
        or split_rms
        or te_controls
        or paired_conv
    )
    if rounds < 1 or type(n) is not int or not 2 <= n <= MAX_OUTPUT:
        raise ValueError("Invalid trial length")
    before = [rt.free_bytes(d) for d in (0, 1)]
    trials = []
    backends = [("vendor", gguf), ("driver", gguf)]
    backends.extend(("driver_extra", path) for path in extra_gguf)
    if not gguf_only:
        backends.append(("compiled", compiled))
    for backend, path in backends:
        digest = sha(path)
        with (
            vendor(root, path, 0, port)
            if backend == "vendor"
            else project(
                path,
                0,
                backend == "compiled",
                text=text,
                tokenizer_path=tokenizer_path,
                gguf_greedy=gguf_greedy,
                suppress_eos=suppress_eos,
                linked=linked,
                history=history,
                device_greedy=device_greedy,
                split_rms=split_rms,
                te_controls=te_controls,
                paired_conv=paired_conv,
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
                row_head=row_head,
                paired_mlp=paired_mlp,
                paired_qkv=paired_qkv,
                combined=combined,
            )
        ) as url:
            resident = [rt.free_bytes(d) for d in (0, 1)]
            if resident[0] >= before[0] or resident[1] != before[1]:
                raise ValueError("Expected only card 0 in use by this test")
            measure(url, PROMPTS[0], 2)
            samples = [measure(url, ids, n) for _ in range(rounds) for ids in PROMPTS]
        gc.collect()
        after = [rt.free_bytes(d) for d in (0, 1)]
        if after != before:
            raise ValueError(f"Device memory changed after {backend}")
        trials.append(
            dict(
                backend=backend,
                model=path.name,
                sha256=digest,
                free_loaded=resident,
                free_after=after,
                samples=samples,
            )
        )
        print(backend, "finished", flush=True)
    mismatches = divergence(trials)
    if text and any(not s["content"] for t in trials for s in t["samples"]):
        raise ValueError("Missing streamed text")
    report = dict(
        gguf_divergence=mismatches,
        project_text=text,
        project_excluded_ids=EOS if suppress_eos else (),
        gguf_greedy=gguf_greedy,
        device=0,
        compiled_options=None
        if gguf_only
        else dict(
            linked=linked,
            packed_cache=linked,
            history=history,
            device_greedy=device_greedy,
            split_rms=split_rms,
            te_controls=te_controls,
            paired_conv=paired_conv,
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
            row_head=row_head,
            paired_mlp_sha256=sha(paired_mlp) if paired_mlp is not None else None,
            paired_qkv_sha256=sha(paired_qkv) if paired_qkv is not None else None,
            tokenizer_sha256=sha(tokenizer_path)
            if tokenizer_path is not None
            else None,
            combined_sha256=sha(combined) if combined is not None else None,
        ),
        free_before=before,
        rounds=rounds,
        n=n,
        trials=trials,
        server_sha256=sha(root / "bin/llama-server"),
    )

    if mismatches:
        if diagnostics is not None:
            with diagnostics.open("x", encoding="utf8") as f:
                print(json.dumps(report), file=f)
        raise ValueError(f"Same GGUF produced different token IDs: {mismatches}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("gguf", type=Path)
    p.add_argument(
        "compiled",
        type=Path,
        nargs="?",
        help="Omit for the same-GGUF runtime comparison only",
    )
    p.add_argument(
        "--extra-gguf",
        action="append",
        type=Path,
        default=[],
        help="Also stream a different GGUF on the project driver (repeatable)",
    )
    p.add_argument(
        "--text",
        action="store_true",
        help="Also return decoded text on project streams",
    )
    p.add_argument(
        "--gguf-greedy", action="store_true", help="Select greedy GGUF tokens on card"
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        help="tokenizer.json matching the independent .xh2 model",
    )
    p.add_argument(
        "--suppress-eos",
        action="store_true",
        help="Exclude Qwen3.5 end tokens on project paths to match ignore_eos",
    )
    p.add_argument("--linked", action="store_true")
    p.add_argument("--te-controls", action="store_true")
    p.add_argument(
        "--paired-conv",
        action="store_true",
        help="Experimental paired stores, may time out on device",
    )
    p.add_argument("--split-rms", action="store_true")
    p.add_argument("--batched-history", action="store_true")
    p.add_argument(
        "--vp-history",
        action="store_true",
        help="Experimental FP16 VP dots, implies half history",
    )
    p.add_argument("--history", action="store_true")
    p.add_argument(
        "--scaled-linear",
        action="store_true",
        help="Extend scaled rows to the 18 DeltaNet layers (requires ring convolution and TE controls)",
    )
    p.add_argument(
        "--scaled-rows",
        action="store_true",
        help="Fold and rescale 0.8B projections in both prefill and decode (changes rounding)",
    )
    p.add_argument(
        "--two-rows",
        action="store_true",
        help="Fold residual-weight products in the 0.8B decoder (changes rounding)",
    )
    p.add_argument(
        "--ring-conv",
        action="store_true",
        help="Rotate the three convolution history slots on the 0.8B decoder",
    )
    p.add_argument("--device-greedy", action="store_true")
    p.add_argument("--port", type=int, default=18079)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("-o", type=Path, required=True)
    p.add_argument(
        "--half-history",
        action="store_true",
        help="Store DeltaNet keys and updates in FP16 (implies batched history, changes results)",
    )
    p.add_argument(
        "--vp-attention",
        action="store_true",
        help="Experimental FP16 VP grouped attention, implies VP history, capacity 256",
    )
    p.add_argument(
        "--vp-update",
        action="store_true",
        help="Use VP weighted histories with 256-row capacity",
    )
    p.add_argument(
        "--row-head", action="store_true", help="Use W8A16 for paired vocabulary shards"
    )
    p.add_argument(
        "--combined",
        type=Path,
        help="Experimental calibrated output and down projections, changes scores",
    )
    p.add_argument(
        "--paired-qkv",
        type=Path,
        help="Experimental calibrated QK and value/gate weights, changes scores",
    )
    p.add_argument(
        "--paired-mlp",
        type=Path,
        help="Experimental calibrated gate/up weights, changes scores",
    )
    p.add_argument(
        "--early-vp",
        action="store_true",
        help="Start VP attention at position 8 and weighted history at 14 (changes rounding)",
    )
    args = p.parse_args()
    args.vp_update |= args.early_vp
    args.vp_attention |= args.early_vp
    args.vp_history |= args.vp_update or args.vp_attention
    row = run(
        args.root.resolve(),
        args.gguf,
        args.compiled,
        args.port,
        args.rounds,
        args.tokens,
        gguf_only=args.compiled is None,
        extra_gguf=args.extra_gguf,
        text=args.text,
        tokenizer_path=args.tokenizer,
        gguf_greedy=args.gguf_greedy,
        suppress_eos=args.suppress_eos,
        linked=args.linked,
        history=args.history,
        split_rms=args.split_rms,
        te_controls=args.te_controls,
        paired_conv=args.paired_conv,
        batched_history=args.batched_history,
        half_history=args.half_history,
        vp_history=args.vp_history,
        vp_update=args.vp_update,
        vp_attention=args.vp_attention,
        early_vp=args.early_vp,
        two_rows=args.two_rows,
        scaled_rows=args.scaled_rows,
        scaled_linear=args.scaled_linear,
        ring_conv=args.ring_conv,
        row_head=args.row_head,
        paired_mlp=args.paired_mlp,
        paired_qkv=args.paired_qkv,
        combined=args.combined,
        device_greedy=args.device_greedy,
        diagnostics=args.o.with_suffix(".mismatch.json"),
    )
    with args.o.open("x") as f:
        print(json.dumps(row), file=f)
