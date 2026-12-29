"""Evaluate P06 controls on identical ShipRSImageNet test images, in percent."""

import argparse
import hashlib
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(rows, images):
    if len(rows) != len(images):
        raise ValueError("Incomplete predictions")
    manifest = []
    for r, image in zip(rows, images):
        if (r["id"], r["file"]) != (image["id"], image["file_name"]):
            raise ValueError("Image ID or order mismatch")
        if len(bytes.fromhex(r["sha256"])) != 32 or not 0 < r["elapsed_ms"] < float(
            "inf"
        ):
            raise ValueError("Invalid hash or timing")
        for b in r["items"]:
            if (
                b["cls"] not in (0, 1)
                or not 0 <= b["score"] <= 1
                or len(b["bbox"]) != 4
                or not np.isfinite(b["bbox"]).all()
            ):
                raise ValueError("Invalid ship detection")
        manifest.append(f"{r['id']} {r['file']} {r['sha256']}\n")
    return digest("".join(manifest).encode())


def percent(v):
    v = v[v >= 0]
    return round(float(v.mean()) * 100, 5) if v.size else None


def metrics(gt, rows, threshold):
    preds = [
        dict(
            image_id=r["id"], category_id=b["cls"] + 1, score=b["score"], bbox=b["bbox"]
        )
        for r in rows
        for b in r["items"]
        if b["score"] > threshold
    ]
    with redirect_stdout(io.StringIO()):
        if preds:
            dt = gt.loadRes(preds)
        else:
            dt = COCO()
            dt.dataset = dict(gt.dataset, annotations=[])
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, 2]
    r = ev.eval["recall"][:, :, 0, 2]
    result = dict(threshold=threshold, boxes=len(preds))
    for name, index in [("both", slice(None)), ("ship", 0), ("dock", 1)]:
        result[name] = dict(
            ap=percent(p[:, :, index]),
            ap50=percent(p[0, :, index]),
            ap75=percent(p[5, :, index]),
            ar100=percent(r[:, index]),
        )
    # Match at IoU 0.50 for a directly interpretable fixed operating point.
    matched = detected = annotated = 0
    for entry in ev.evalImgs:
        if (
            entry is None
            or entry["category_id"] != 1
            or entry["aRng"] != ev.params.areaRng[0]
        ):
            continue
        keep = ~entry["dtIgnore"][0]
        matched += int(np.count_nonzero(entry["dtMatches"][0][keep]))
        detected += int(keep.sum())
        annotated += int(np.count_nonzero(entry["gtIgnore"] == 0))
    result["ship_iou50"] = dict(
        matched=matched,
        detections=detected,
        ground_truth=annotated,
        precision=round(100 * matched / detected, 5) if detected else None,
        recall=round(100 * matched / annotated, 5) if annotated else None,
    )
    return result


def summarize(rows):
    times = np.array([r["elapsed_ms"] for r in rows])
    result = dict(
        mean_ms=times.mean(),
        p50_ms=np.median(times),
        p99_ms=np.percentile(times, 99),
        images_per_s=1000 / times.mean(),
    )
    if rows[0]["stages"]:
        names = ["decode", "preprocess", "input", "run_sync", "readback", "postprocess"]
        result["stages_mean_ms"] = dict(
            zip(names, np.mean([r["stages"] for r in rows], axis=0), strict=True)
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ann", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    a = parser.parse_args()
    gt = COCO(str(a.ann))
    gt.dataset.setdefault("info", {})
    images = gt.dataset["images"]
    if (
        len(gt.imgs) != 687
        or len(images) != 687
        or {c: v["name"] for c, v in gt.cats.items()} != {1: "Ship", 2: "DOCK"}
    ):
        raise ValueError("Expected 687 ShipRS level-0 images")
    report = dict(
        annotations_sha256=digest(a.ann.read_bytes()),
        images=len(images),
        counts={c["name"]: len(gt.catToImgs[c["id"]]) for c in gt.cats.values()},
        runs={},
    )
    for path in a.runs:
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        sha = validate(rows, images)
        if (
            sha != report.setdefault("manifest_sha256", sha)
            or path.stem in report["runs"]
        ):
            raise ValueError("Inconsistent input hashes or repeated run")
        thresholds = (
            [0.001, 0.01, 0.05, 0.1, 0.25, 0.5]
            if path.stem.startswith("coco-")
            else [0.001, 0.5]
        )
        run = dict(
            predictions_sha256=digest(raw),
            timing=summarize(rows),
            metrics=[metrics(gt, rows, t) for t in thresholds],
        )
        report["runs"][path.stem] = run
        print(
            path.stem,
            run["timing"],
            run["metrics"][0],
            [(m["threshold"], m["ship"]["ap"]) for m in run["metrics"]],
            flush=True,
        )
    a.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
