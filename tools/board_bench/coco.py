"""Reproducible subset of COCO val2017. Only the M50 forward pass runs on the card."""

import argparse
import json
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np


def letterbox(image):
    h, w = image.shape[:2]
    gain = 640 / max(h, w)
    tw, th = round(w * gain), round(h * gain)
    x, y = (640 - tw) // 2, (640 - th) // 2
    padded = cv2.copyMakeBorder(
        cv2.resize(image, (tw, th)),
        y,
        640 - th - y,
        x,
        640 - tw - x,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, (gain, x, y, tw, th, w, h)


def preprocess(image):
    padded, meta = letterbox(image)
    # Full range BT.601. YCrCb to NV12, with averaged chroma.
    luma, cr, cb = cv2.split(cv2.cvtColor(padded, cv2.COLOR_BGR2YCrCb))
    uv = cv2.resize(cv2.merge([cb, cr]), (320, 320), interpolation=cv2.INTER_AREA)
    return np.concatenate([luma.ravel(), uv.ravel()]), meta


def grid():
    parts = []
    for step in (8, 16, 32):
        i, j = np.indices((640 // step, 640 // step), dtype=np.float32)
        parts.append(
            np.stack(
                [j.ravel() + 0.5, i.ravel() + 0.5, np.full(i.size, step, np.float32)],
                axis=1,
            )
        )
    return np.concatenate(parts)


ANCHORS = grid()


def select(outputs, threshold, iou):
    by_channels = {v.shape[1]: v[0] for v in outputs}
    seg = 116 in by_channels
    combined = by_channels.get(116) if seg else by_channels.get(84)
    scores = combined[4:84] if combined is not None else by_channels[80]
    conf = scores.max(axis=0)
    idx = np.flatnonzero(conf > threshold)
    classes = scores[:, idx].argmax(axis=0)
    conf = conf[idx]
    if combined is not None:
        xywh = combined[:4, idx].T.copy()
        xywh[:, :2] -= xywh[:, 2:] / 2
    else:
        d = by_channels[4][:, idx].T
        a = ANCHORS[idx]
        xywh = np.hstack([a[:, :2] - d[:, :2], d[:, :2] + d[:, 2:]]) * a[:, 2:]
    shifted = xywh.copy()
    shifted[:, :2] += classes[:, None] * 4096
    keep = np.asarray(
        cv2.dnn.NMSBoxes(shifted.tolist(), conf.tolist(), threshold, iou), dtype=int
    ).ravel()[:100]
    boxes = xywh[keep]
    boxes[:, 2:] += boxes[:, :2]
    masks = None
    if seg and len(keep):
        masks = by_channels[116][84:, idx[keep]].T @ by_channels[32].reshape(32, -1)
    return boxes, classes[keep], conf[keep], masks


def post(outputs, meta, threshold, iou):
    gain, x, y, tw, th, w, h = meta
    boxes, classes, scores, masks = select(outputs, threshold, iou)
    results = []
    if masks is not None:
        from pycocotools.mask import encode

        axis = np.arange(160)
    for i, box in enumerate(boxes):
        left, top, right, bottom = box
        coords = (box - [x, y, x, y]) / gain
        x1, y1, x2, y2 = np.clip(coords, 0, [w, h, w, h])
        det = dict(cls=int(classes[i]), score=float(scores[i]))
        if masks is None:
            det["bbox"] = [x1, y1, x2 - x1, y2 - y1]
        else:
            m = masks[i].reshape(160, 160)
            crop = ((axis >= top / 4) & (axis < bottom / 4))[:, None] & (
                (axis >= left / 4) & (axis < right / 4)
            )[None, :]
            region = np.where(crop, 1 / (1 + np.exp(-np.clip(m, -60, 60))), 0.0)
            scaled = cv2.resize(region, (640, 640))[y : y + th, x : x + tw]
            rle = encode(
                np.asfortranarray(cv2.resize(scaled, (w, h)) > 0.5, dtype=np.uint8)
            )
            rle["counts"] = rle["counts"].decode()
            det["segmentation"] = rle
        results.append(det)
    return results


class Detector:
    decode = staticmethod(post)

    def __init__(self, path, device=0):
        from native import load

        self.module, self.name, info = load(path, device)
        self.info = info.ascontiguous()
        self.outputs = [
            self.module.get_output_name(i) for i in range(self.module.get_num_outputs())
        ]

    def __call__(self, jpeg, threshold=0.001, iou=0.7):
        t0 = clock()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("bad JPEG")
        t1 = clock()
        data, meta = preprocess(image)
        t2 = clock()
        import tcim_lite as tcim

        tensor = tcim.runtime.Tensor(info=self.info, array=data)
        self.module.set_input(self.name, tensor)
        t3 = clock()
        self.module.run(sync=True)
        t4 = clock()
        out = [
            self.module.get_output(n).numpy().astype(np.float32) for n in self.outputs
        ]
        t5 = clock()
        det = self.decode(out, meta, threshold, iou)
        t6 = clock()
        return dict(
            items=det, ms=(np.diff([t0, t1, t2, t3, t4, t5, t6]) * 1000).tolist()
        )


class Reference:
    def __init__(self, model):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, jpeg):
        begin = clock()
        padded, meta = letterbox(
            cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        )
        rgb = (
            np.ascontiguousarray(
                padded[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32
            )
            / 255.0
        )
        out = self.session.run(None, {"images": rgb})
        return dict(items=post(out, meta, 0.001, 0.7), ms=[1000 * (clock() - begin)])


def evaluate(directory, ann, model, kind, report, remote=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(str(ann))
    ids = sorted(coco.imgs)[:512]
    cats = sorted(coco.cats)
    cpu = model.suffix == ".onnx"
    detect = remote or (Reference(model) if cpu else Detector(model))
    rows = []
    times = []
    for i, img in enumerate(ids):
        path = directory / coco.imgs[img]["file_name"]
        out = detect(path.read_bytes())
        for obj in out["items"]:
            obj.update(image_id=img, category_id=cats[obj.pop("cls")])
            rows.append(obj)
        times.append(out["ms"])
        if i % 64 == 63:
            print(i + 1, len(rows), flush=True)
    ev = COCOeval(coco, coco.loadRes(rows), kind)
    ev.params.imgIds = ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    rec = dict(
        model=model.name,
        kind=kind,
        http=bool(remote),
        count=len(times),
        ids=ids,
        detections=len(rows),
        ap=ev.stats.tolist(),
        median_ms=np.median(times, axis=0).tolist(),
        p99_ms=np.percentile(times, 99, axis=0).tolist(),
    )
    report.write_text(json.dumps(rec) + "\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("kind", choices=["bbox", "segm"])
    p.add_argument("report", type=Path)
    a = p.parse_args()
    evaluate(a.directory, a.annotations, a.model, a.kind, a.report)
