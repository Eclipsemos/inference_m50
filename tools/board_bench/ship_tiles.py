"""ShipRS whole frame plus four overlapping crops, using the same M50 HMM."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

if __package__:
    from .ship import ShipDetector
    from .coco import preprocess
else:
    from ship import ShipDetector
    from coco import preprocess


def windows(h, w):
    th, tw = (3 * h + 4) // 5, (3 * w + 4) // 5
    for y in (0, h - th):
        for x in (0, w - tw):
            yield x, y, tw, th


def small_ship(box, window, shape):
    x, y, tw, th = window
    h, w = shape
    left, t, bw, bh = box["bbox"]
    if box["cls"] != 0 or bw * bh > 64**2 or min(bw, bh) <= 0:
        return None
    if (
        (x > 0 and left < 2)
        or (y > 0 and t < 2)
        or (x + tw < w and left + bw > tw - 2)
        or (y + th < h and t + bh > th - 2)
    ):
        return None
    return dict(box, bbox=[left + x, t + y, bw, bh])


def merge(whole, extra):
    ships = [b for b in whole if b["cls"] == 0] + extra
    result = [b for b in whole if b["cls"] == 1]
    if ships:
        keep = cv2.dnn.NMSBoxes(
            [b["bbox"] for b in ships], [b["score"] for b in ships], 0.001, 0.55
        )
        result.extend(ships[i] for i in np.asarray(keep, dtype=int).ravel())
    return sorted(result, key=lambda b: -b["score"])[:100]


def preserve(whole, merged):
    # Keep the full-frame NMS for large or crowded objects. Only supplement
    # small detections, suppressing partial crops inside confident ship boxes.
    ships = [b for b in whole if b["cls"] == 0]
    result = whole.copy()
    for b in merged:
        x, y, w, h = b["bbox"]
        if b["cls"] != 0 or w * h > 64**2 or b in ships:
            continue
        for ref in ships:
            a, c, r, s = ref["bbox"]
            inter = max(0, min(x + w, a + r) - max(x, a)) * max(
                0, min(y + h, c + s) - max(y, c)
            )
            if inter > 0.5 * min(w * h, r * s) and ref["score"] >= 0.5 * b["score"]:
                break
        else:
            result.append(b)
    return sorted(result, key=lambda b: -b["score"])[:100]


def predict(detector, image):
    import tcim_lite as tcim

    data, meta = preprocess(image)
    tensor = tcim.runtime.Tensor(info=detector.info, array=data)
    detector.module.set_input(detector.name, tensor)
    detector.module.run(sync=True)
    out = [
        detector.module.get_output(name).numpy().astype(np.float32)
        for name in detector.outputs
    ]
    return detector.decode(out, meta, 0.001, 0.7)


def infer(detector, image):
    whole = predict(detector, image)
    extra = []
    for win in windows(*image.shape[:2]):
        x, y, w, h = win
        for b in predict(detector, image[y : y + h, x : x + w]):
            candidate = small_ship(b, win, image.shape[:2])
            if candidate is not None:
                extra.append(candidate)
    return merge(whole, extra), whole


def main():
    parser = argparse.ArgumentParser()
    for f in ("images", "ann", "model", "baseline", "output"):
        parser.add_argument(f, type=Path)
    parser.add_argument("--preserve", action="store_true")
    a = parser.parse_args()
    cv2.setNumThreads(1)
    images = json.loads(a.ann.read_bytes())["images"]
    baseline = list(map(json.loads, a.baseline.read_bytes().splitlines()))
    if len(images) != 687 or len(baseline) != len(images):
        raise ValueError("Expected all 687 test images")
    detector = ShipDetector(a.model)
    for img in images[:5]:
        infer(detector, cv2.imread(str(a.images / img["file_name"])))
    with a.output.open("x", encoding="utf8") as stream:
        for i, (img, base) in enumerate(zip(images, baseline), 1):
            path = a.images / img["file_name"]
            start = perf_counter()
            raw = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            items, whole = infer(detector, image)
            if a.preserve:
                items = preserve(whole, items)
            ms = (perf_counter() - start) * 1000
            digest = hashlib.sha256(raw).hexdigest()
            if (img["id"], path.name, digest, whole) != (
                base["id"],
                base["file"],
                base["sha256"],
                base["items"],
            ):
                raise ValueError(f"Whole prediction or input mismatch on {path.name}")
            row = dict(
                id=img["id"],
                file=path.name,
                sha256=digest,
                items=items,
                elapsed_ms=ms,
                stages=None,
            )
            print(json.dumps(row, allow_nan=False), file=stream)
            if i % 50 == 0 or i == len(images):
                stream.flush()
                print(i, flush=True)


if __name__ == "__main__":
    main()
