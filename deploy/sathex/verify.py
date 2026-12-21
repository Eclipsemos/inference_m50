"""Verify the live SatHex StatefulSet from the node with kubectl access."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from time import perf_counter
from urllib.request import build_opener, ProxyHandler, Request


def kubectl(*args):
    return subprocess.check_output(
        ["kubectl", "-n", "sathex-m50", *args], text=True, timeout=30
    )


def get(kind, name):
    return json.loads(kubectl("get", kind, name, "-o", "json"))


AUDIT = """
import importlib.util, json, os, pathlib
p = pathlib.Path('/proc/1')
for name in ('tcim_lite','tcim','pytcim','_m50_native','pydev_ctrl'):
    if importlib.util.find_spec(name):
        raise RuntimeError(name)
maps = (p/'maps').read_text()
if any(n in maps for n in ('libtcim','libhal_xh2','pytcim','_m50_native','pydev_ctrl')):
    raise RuntimeError('Unexpected vendor library')
fds = {}
for f in (p/'fd').iterdir():
    try:
        n = os.readlink(f)
        if n.startswith('/dev/xh2a_'):
            fds[n] = f.stat().st_rdev
    except FileNotFoundError:
        continue
print(json.dumps(dict(physical=int(os.environ['M50_PHYSICAL_ID']), fds=fds)))
"""


def audit(name, image):
    pod = get("pod", name)
    status = pod["status"]["containerStatuses"][0]
    if pod["spec"]["containers"][0]["image"] != image or not status["ready"]:
        raise RuntimeError(f"{name} not serving the expected image")
    log = kubectl("logs", name)
    if "Xh2Driver device=0 runtime=xh2_runtime" not in log:
        raise RuntimeError(f"Missing driver startup message in {name}")
    result = json.loads(
        kubectl("exec", name, "--", "/usr/bin/python3.10", "-B", "-c", AUDIT)
    )
    card = result["physical"]
    nodes = ("ipu{}", "memory_transfer_device{}", "memory_allocator_device{}_ddr")
    expected = {
        "/dev/xh2a_" + n.format(0): Path("/dev/xh2a_" + n.format(card)).stat().st_rdev
        for n in nodes
    }
    if result["fds"] != expected:
        raise RuntimeError(f"Physical card mismatch in {name}")
    return dict(
        result,
        pod=name,
        ip=pod["status"]["podIP"],
        image=status["imageID"],
        restarts=status["restartCount"],
        uid=pod["metadata"]["uid"],
    )


def query(ip, stream):
    url = f"http://{ip}:8080"
    http = build_opener(ProxyHandler({}))
    with http.open(url + "/health", timeout=5) as response:
        if json.load(response) != {"status": "ok", "devices": [0]}:
            raise RuntimeError("Health check failed")
    body = dict(
        model="qwen",
        messages=[dict(role="user", content="中国的首都是哪里？请只回答城市名称。")],
        max_tokens=16,
        temperature=0,
        stream=stream,
    )
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with http.open(req, timeout=45) as response:
        if stream:
            events = [
                line[6:].strip() for line in response if line.startswith(b"data: ")
            ]
            if not events or events.pop() != b"[DONE]":
                raise RuntimeError("Incomplete stream")
            chunks = [json.loads(e) for e in events]
            answer = "".join(
                c["delta"].get("content", "") for e in chunks for c in e["choices"]
            )
            usage = chunks[-1]["usage"]
        else:
            data = json.load(response)
            answer = data["choices"][0]["message"]["content"]
            usage = data["usage"]
    if "北京" not in answer or usage["completion_tokens"] < 1:
        raise RuntimeError(f"Unexpected answer {answer}")
    return answer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--canary", action="store_true")
    p.add_argument("--requests", type=int, default=24)
    args = p.parse_args()
    names = ["m50-1"] if args.canary else ["m50-0", "m50-1"]
    before = [audit(n, args.image) for n in names]
    if not args.canary and (
        {r["physical"] for r in before} != {0, 1}
        or len({r["image"] for r in before}) != 1
    ):
        raise RuntimeError("Expected two physical cards on the same image")
    with ThreadPoolExecutor(4) as pool:
        direct = [pool.submit(query, r["ip"], s) for r in before for s in (False, True)]
        answers = [f.result() for f in direct]
        if not args.canary:
            service = get("service", "qwen")["spec"]["clusterIP"]
            started = perf_counter()
            batch = [
                pool.submit(query, service, bool(i % 2)) for i in range(args.requests)
            ]
            answers.extend(f.result() for f in batch)
            print(
                f"Service {service}, {len(batch)} requests in {perf_counter() - started:.3f}s"
            )
    if len(set(answers)) != 1 or [audit(n, args.image) for n in names] != before:
        raise RuntimeError("Inconsistent answers or pod changed during test")
    print(
        json.dumps(
            dict(pods=before, answer=answers[0], passed=len(answers)),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
