"""Compare single/dual M50 JPEG-to-JSON latency with the same four workers."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Thread

import numpy as np

if __package__:
    from .online import test, client
    from .verify_http import compare
else:
    from online import test, client
    from verify_http import compare


def cpu_seconds(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().split(") ")[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def sample():
    paths = [
        "/sys/class/devfreq/dmc/cur_freq",
        "/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq",
        "/sys/devices/system/cpu/cpufreq/policy6/scaling_cur_freq",
        "/sys/class/thermal/thermal_zone0/temp",
    ]
    return [int(Path(x).read_text()) for x in paths]


def run_load(port, pid, imgs, rate, seconds):
    samples = [sample()]
    stop = Event()

    def watch():
        while not stop.wait(0.25):
            samples.append(sample())

    seen = []
    thread = Thread(target=watch)
    thread.start()
    try:
        start = cpu_seconds(pid)
        row = test(
            port, imgs, rate, seconds, lambda result: seen.append(result["device"])
        )
        row["server_cpu_s"] = cpu_seconds(pid) - start
    finally:
        stop.set()
        thread.join()
    row.update(
        devices_used=dict(Counter(seen)),
        samples=len(samples),
        sensor_median=np.median(samples, axis=0).tolist(),
        sensor_max=np.max(samples, axis=0).tolist(),
    )
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("server", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--seconds", type=int, default=15)
    p.add_argument("--rates", type=int, nargs="+", default=[100, 150])
    p.add_argument(
        "--devices", nargs="+", choices=["0", "1", "01"], default=["0", "1", "01"]
    )
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--spin-ms", type=int, default=0)
    p.add_argument("--skip-check", action="store_true")
    a = p.parse_args()
    files = sorted(a.directory.glob("*.jpg"))[:512]
    if len(files) != 512:
        raise ValueError("Need 512 JPEGs")
    imgs = [f.read_bytes() for f in files]
    digest = None
    for r in range(a.rounds):
        for devices in a.devices if r % 2 == 0 else reversed(a.devices):
            cmd = [
                "taskset",
                "-c",
                "4-7",
                str(a.server.resolve()),
                str(a.model),
                str(a.workers),
                str(a.spin_ms),
                devices,
            ]
            server = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
            try:
                line = server.stdout.readline()
                if not line.startswith("PORT "):
                    raise RuntimeError("Detector failed to start")
                port = int(line.split()[1])
                info = dict(
                    devices=devices, round=r, workers=a.workers, spin_ms=a.spin_ms
                )
                if r == 0 and not a.skip_check:
                    checked = compare(files, lambda jpeg: client(port, jpeg))
                    if digest is None:
                        digest = checked["ordered_sha256"]
                    if checked["mismatch"] or checked["ordered_sha256"] != digest:
                        raise ValueError(
                            "Predictions differ across cards or concurrency"
                        )
                    print(json.dumps(dict(info, **checked)), flush=True)
                for img in imgs[:16]:
                    client(port, img)
                for rate in a.rates if r % 2 == 0 else reversed(a.rates):
                    row = run_load(port, server.pid, imgs, rate, a.seconds)
                    print(json.dumps(dict(info, **row)), flush=True)
                    if (
                        set(map(int, devices)) != set(row["devices_used"])
                        or sum(row["devices_used"].values()) != row["completed"]
                    ):
                        raise RuntimeError("Unexpected device dispatch")
            finally:
                server.terminate()
                try:
                    code = server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
                    raise
                if code:
                    raise RuntimeError(f"Detector exited with {code}")


if __name__ == "__main__":
    main()
