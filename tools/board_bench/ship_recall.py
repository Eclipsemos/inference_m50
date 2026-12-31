"""Compare ship-only operating points by original object area at IoU 0.50."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

if __package__:
    from .ship_eval import validate, digest, percent, summarize
else:
    from ship_eval import validate, digest, percent, summarize


def groups(gt, matches):
    counts = np.zeros((3, 2), dtype=int)
    for a in gt.dataset["annotations"]:
        if a["category_id"] == 1:
            if a.get("iscrowd") or a.get("ignore"):
                raise ValueError("Expected non-crowd annotations")
            i = 0 if a["area"] < 32**2 else 1 if a["area"] < 96**2 else 2
            counts[i, 0] += 1
            counts[i, 1] += int(a["id"] in matches)
    return {
        name: dict(
            total=int(total),
            matched=int(hit),
            recall=round(100 * int(hit) / int(total), 4) if total else None,
        )
        for name, (total, hit) in zip(["small", "medium", "large"], counts)
    }


def evaluate(gt, rows):
    preds = [
        dict(image_id=r["id"], category_id=1, bbox=b["bbox"], score=b["score"])
        for r in rows
        for b in r["items"]
        if b["cls"] == 0
    ]
    with redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(preds), "bbox")
        ev.params.catIds = [1]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, 0, 0, 2]
    result = dict(ap=percent(p), ap50=percent(p[0]), ap75=percent(p[5]), points=[])
    for threshold in (0.001, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7):
        matched = set()
        num = 0
        for e in ev.evalImgs:
            if not e or e["aRng"] != ev.params.areaRng[0]:
                continue
            keep = (np.asarray(e["dtScores"]) > threshold) & ~e["dtIgnore"][0]
            matched.update(int(i) for i in e["dtMatches"][0][keep] if i)
            num += int(keep.sum())
        detail = groups(gt, matched)
        total = sum(v["total"] for v in detail.values())
        tp = len(matched)
        result["points"].append(
            dict(
                threshold=threshold,
                tp=tp,
                fp=num - tp,
                fn=total - tp,
                precision=round(100 * tp / num, 4) if num else None,
                recall=round(100 * tp / total, 4),
                f1=round(200 * tp / (num + total), 4),
                area=detail,
            )
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ann", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    a = p.parse_args()
    gt = COCO(str(a.ann))
    gt.dataset.setdefault("info", {})
    if len(gt.imgs) != 687 or gt.cats[1]["name"] != "Ship":
        raise ValueError("Unexpected test split")
    report = dict(ann_sha256=digest(a.ann.read_bytes()), runs={})
    for path in a.runs:
        raw = path.read_bytes()
        rows = list(map(json.loads, raw.splitlines()))
        sha = validate(rows, gt.dataset["images"])
        if (
            sha != report.setdefault("manifest_sha256", sha)
            or path.stem in report["runs"]
        ):
            raise ValueError("Duplicate name or input mismatch")
        metrics = evaluate(gt, rows)
        report["runs"][path.stem] = dict(
            predictions_sha256=digest(raw), timing=summarize(rows), **metrics
        )
        print(path.stem, metrics["ap"], metrics["ap50"], flush=True)
    a.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
