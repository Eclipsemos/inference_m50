"""ShipRSImageNet level-0 HBB inference. Keep timing separate from AP evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter as clock
import cv2
import numpy as np

if __package__:
    from .coco import Detector, letterbox, post
else:
    from coco import Detector, letterbox, post


def ship_boxes(pred, meta):
    # ShipRS outputs [cx, cy, w, h, ship, dock]; reuse the same COCO decoder.
    if pred.shape != (1, 6, 8400) or not np.isfinite(pred).all():
        raise ValueError("Bad two-class output")
    full = np.zeros((1, 84, 8400), np.float32)
    full[:, :6] = pred
    return post([full], meta, 0.001, 0.7)


def clipped_boxes(outputs, meta, threshold, iou):
    tensors = {v.shape: v for v in outputs}
    if set(tensors) != {(1, 2, 8400), (1, 4, 8400)} or len(outputs) != 2:
        raise ValueError(f"Bad clipped shapes: {list(tensors)}")
    scores = tensors[(1, 2, 8400)]
    distances = tensors[(1, 4, 8400)]
    if not np.isfinite(scores).all() or not np.isfinite(distances).all():
        raise ValueError("Non-finite predictions")
    return post(
        [np.pad(scores, ((0, 0), (0, 78), (0, 0))), distances], meta, threshold, iou
    )


class ShipDetector(Detector):
    decode = staticmethod(clipped_boxes)


def run(a):
    data = json.loads(a.ann.read_bytes())
    images = data["images"]
    if len(images) != 687 or [c["name"] for c in data["categories"]] != [
        "Ship",
        "DOCK",
    ]:
        raise ValueError("Expected 687 ShipRS level-0 images")
    generic = a.mode.startswith("coco")
    if a.mode == "ship-m50":
        infer = ShipDetector(a.model)
    elif a.mode == "coco-m50":
        infer = Detector(a.model)
    else:
        if a.mode == "torch":
            import torch
            from ship_export import load

            net = load(a.model)

            @torch.inference_mode()
            def forward(x):
                return net(torch.from_numpy(x)).numpy()
        else:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = a.threads
            session = ort.InferenceSession(
                str(a.model), opts, providers=["CPUExecutionProvider"]
            )

            def forward(x):
                values = session.run(None, {"images": x})
                return values if a.mode == "clip-onnx" else values[0]

        def infer(content):
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            padded, meta = letterbox(image)
            x = (
                np.ascontiguousarray(
                    padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
                )
                / 255
            )
            pred = forward(x)
            if a.mode == "clip-onnx":
                return {"items": clipped_boxes(pred, meta, 0.001, 0.7)}
            if generic:
                if pred.shape != (1, 84, 8400):
                    raise ValueError("Expected COCO model")
                return {"items": post([pred], meta, 0.001, 0.7)}
            return {"items": ship_boxes(pred, meta)}

    for img in images[:5]:
        infer((a.images / img["file_name"]).read_bytes())
    with a.output.open("x", encoding="utf8") as stream:
        for k, img in enumerate(images, 1):
            path = a.images / img["file_name"]
            start = clock()
            content = path.read_bytes()
            out = infer(content)
            if generic:
                items = [dict(box, cls=0) for box in out["items"] if box["cls"] == 8]
            else:
                items = out["items"]
            ms = (clock() - start) * 1000
            record = dict(
                id=img["id"],
                file=path.name,
                elapsed_ms=ms,
                stages=out.get("ms"),
                sha256=hashlib.sha256(content).hexdigest(),
                items=items,
            )
            print(json.dumps(record, allow_nan=False), file=stream)
            if k % 50 == 0 or k == len(images):
                stream.flush()
                print(k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=["torch", "onnx", "coco-onnx", "coco-m50", "clip-onnx", "ship-m50"],
    )
    for k in ["images", "ann", "model", "output"]:
        p.add_argument(k, type=Path)
    p.add_argument("--threads", type=int, default=4)
    cv2.setNumThreads(1)
    run(p.parse_args())
