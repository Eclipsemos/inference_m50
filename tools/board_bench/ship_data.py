"""Fetch and check the public ShipRS controls without distributing data in Git."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import requests

from ship_export import CHECKPOINT

ROOT = "https://huggingface.co/datasets/mark000071/dual-swin-satellite-jscc/resolve/e5893a0971cd86eef6ddbde2eb6a1b46b701a302/"
VOC = "ShipRSImageNet/VOC_Format/"
ANN = "ShipImageNet_test_bnbox_level_0.json"
ANN_SHA = "ea48d49646a79d326d1133c5e23be2c01e18c171f067abc2ec6089ce5e9804a7"


def fetch(dest, name, expected=None):
    path = dest / Path(name).name
    if path.exists():
        data = path.read_bytes()
    else:
        for i in range(4):
            try:
                response = requests.get(ROOT + name, timeout=60)
                response.raise_for_status()
                data = response.content
                break
            except requests.RequestException:
                if i == 3:
                    raise
                time.sleep(2**i)
    if expected and sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")
    if path.suffix == ".bmp":
        if data[:2] != b"BM" or int.from_bytes(data[2:6], "little") != len(data):
            raise ValueError(f"Bad BMP: {path}")
    if not path.exists():
        path.write_bytes(data)
    return data


def prepare(dest, workers):
    dest.mkdir(exist_ok=True, parents=True)
    images = json.loads(fetch(dest, "ShipRSImageNet/COCO_Format/" + ANN, ANN_SHA))[
        "images"
    ]
    test = fetch(dest, VOC + "ImageSets/test.txt").decode().split()
    train = fetch(dest, VOC + "ImageSets/train.txt").decode().split()[:32]
    dims = {i["file_name"]: (i["height"], i["width"]) for i in images}
    if (
        len(test) != 687
        or len(dims) != 687
        or set(test) != set(dims)
        or len(set(train)) != 32
        or set(train) & set(test)
    ):
        raise ValueError("Unexpected test or calibration split")
    for folder, names in [("images", test), ("train", train)]:
        sub = dest / folder
        sub.mkdir(exist_ok=True)
        if folder == "train" and {p.name for p in sub.iterdir()} - set(names):
            raise ValueError("Extra calibration data")

        def check(name):
            if Path(name).name != name or not name.endswith(".bmp"):
                raise ValueError(name)
            data = fetch(sub, VOC + "JPEGImages/" + name)
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or (name in dims and image.shape[:2] != dims[name]):
                raise ValueError(name)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(check, names))
        print(folder, len(names))
    fetch(dest, "weights/yolo_detector/yolov12n_shiprs.pt", CHECKPOINT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    prepare(a.dest, a.workers)
