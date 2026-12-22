"""Scores one model on the test clips, the way the final test was done (D-19).

    python src/score.py --weights weights/yolo11n_s2_final.pt --data data/irdds --run final

--data is the unzipped irdds_yolo_dataset.zip from notebook 01 (data.yaml, images/, labels/).
Files written to --out (default runs/score/<run>, which Git ignores):
    metrics.json     Ultralytics precision, recall, mAP, AP50 per class and times per image, and mAP50 per bin
    f1_rows.csv      F1 per distance bin with Svanstrom's protocol, as rows of results/f1_per_distance.csv
    per_clip.csv     what happened to the frames of each clip, at confidence 0.5
    frames.csv       one row per frame: label, strongest box, IoU, outcome (used by src/error_figures.py)
    detections.json  every box of every frame, from confidence 0.001 up

F1 is counted by two rules (D-22). "every box" is Svanstrom's: all boxes of a frame count. "paper" is the
rule used before D-22: one box per frame, the most confident. The thresholds are fixed, never chosen from
the test result: 0.5 as in the paper, then the best values of EXP-08 on the validation clips.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

from metrics import (BINS, CLASSES, all_boxes, average_precision, clip_of, counts, iou, mean_f1, read_labels,
                     scores_per_bin, strongest_boxes)

REPO = Path(__file__).resolve().parents[1]
THRESHOLDS = [("every box", 0.5, "all classes"), ("every box", 0.5, "drone"),
              ("every box, chosen on val", 0.40, "all classes"), ("every box, chosen on val", 0.30, "drone"),
              ("paper", 0.5, "all classes"), ("paper", 0.5, "drone"),
              ("chosen on val", 0.05, "all classes"), ("chosen on val", 0.20, "drone")]
CLASS_SETS = {"all classes": None, "drone": [CLASSES.index("drone")]}
YOLOV2 = {"all classes": 0.7601, "drone": 0.7848}  # Svanstrom's Table III, mean of the three bins
OUTCOMES = ["hit", "wrong class", "wrong place", "missed", "false alarm", "empty, no box"]


def outcome(targets, box, conf=0.5):
    """What the strongest box of one frame is worth at this confidence."""
    if box is not None and box[1] < conf:
        box = None
    if not targets:
        return "empty, no box" if box is None else "false alarm"
    if box is None:
        return "missed"
    ious = [iou(box[2], target) for c, target in targets if c == box[0]]
    if not ious:
        return "wrong class"
    return "hit" if max(ious) >= 0.5 else "wrong place"


def f1_rows(model, run, labels, boxes, clip_bin):
    """The rows of results/f1_per_distance.csv for this model."""
    rows, strongest = [], strongest_boxes(boxes)
    for rule, conf, classes in THRESHOLDS:
        n = counts(labels, boxes if rule.startswith("every box") else strongest, clip_bin, conf=conf)
        per_bin = scores_per_bin(n, CLASS_SETS[classes])
        start = {"model": model, "run": run, "conf_rule": rule, "conf": conf, "classes": classes}
        rows += [{**start, "bin": b, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
                 for b, (p, r, f) in per_bin.items()]
        rows.append({**start, "bin": "mean", "precision": "", "recall": "", "f1": round(mean_f1(per_bin), 4)})
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Score one model on the test clips (Svanstrom's protocol).")
    ap.add_argument("--weights", required=True, help="the .pt file to score")
    ap.add_argument("--data", required=True, help="folder of the unzipped irdds_yolo_dataset.zip")
    ap.add_argument("--run", required=True, help="name for the 'run' column, for example final")
    ap.add_argument("--model", default="yolo11n", help="name for the 'model' column")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--device", default="cpu", help="cpu, or 0 for the first GPU")
    ap.add_argument("--out", help="output folder (default runs/score/<run>)")
    args = ap.parse_args()
    data, out = Path(args.data).resolve(), Path(args.out or REPO / "runs" / "score" / args.run).resolve()
    out.mkdir(parents=True, exist_ok=True)
    clips = {r["clip"]: r for r in csv.DictReader(open(REPO / "configs/splits/clips.csv", encoding="utf-8"))}
    clip_bin = {name: r["bin"] for name, r in clips.items()}
    labels = read_labels(data / "labels" / args.split)
    model = YOLO(args.weights)

    # 1. Ultralytics' own metrics: every box from confidence 0.001 up
    m = model.val(data=str(data / "data.yaml"), split=args.split, imgsz=640, batch=16, device=args.device,
                  plots=False, verbose=False, project=str(out), name="ultralytics", exist_ok=True)
    ap50 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
    metrics = {"model": args.model, "run": args.run, "precision": m.box.mp, "recall": m.box.mr,
               "mAP50": m.box.map50, "mAP50_95": m.box.map,
               **{f"AP50_{c}": ap50.get(i) for i, c in enumerate(CLASSES)},
               **{f"ms_{k}": m.speed[k] for k in ("preprocess", "inference", "postprocess")}}

    # 2. F1 and mAP per distance bin, as in Svanstrom's papers
    boxes = all_boxes(YOLO(args.weights), data / "images" / args.split, imgsz=640, device=args.device)
    json.dump(boxes, open(out / "detections.json", "w"))
    for b in BINS:
        ap = [average_precision(labels, boxes, clip_bin, b, c) for c in range(len(CLASSES))]
        metrics[f"mAP50_{b}"], metrics[f"AP50_drone_{b}"] = sum(ap) / len(ap), ap[CLASSES.index("drone")]
    json.dump(metrics, open(out / "metrics.json", "w"), indent=1)
    print({k: round(float(v), 4) if isinstance(v, float) else v for k, v in metrics.items()})
    rows = f1_rows(args.model, args.run, labels, boxes, clip_bin)
    write_csv(out / "f1_rows.csv", rows)
    print(f"\nF1 on the {args.split} clips\n{'rule':25s}{'conf':>5s} {'classes':12s}"
          + "".join(f"{b:>9s}" for b in BINS + ["mean"]) + "   YOLOv2 mean")
    for rule, conf, classes in THRESHOLDS:
        f = [r["f1"] for r in rows if (r["conf_rule"], r["classes"]) == (rule, classes)]
        print(f"{rule:25s}{conf:5.2f} {classes:12s}" + "".join(f"{v:9.4f}" for v in f) + f"   {YOLOV2[classes]:.4f}")

    # 3. The most confident box frame by frame and clip by clip, at confidence 0.5
    strongest = strongest_boxes(boxes)
    frames, per_clip = [], defaultdict(lambda: dict.fromkeys(OUTCOMES, 0))
    confusion = {c: dict.fromkeys(CLASSES + ["no box"], 0) for c in CLASSES + ["empty"]}
    for name, targets in sorted(labels.items()):
        box, clip = next(iter(strongest[name]), None), clip_of(name)
        result = outcome(targets, box)
        label = max(targets, key=lambda t: iou(box[2], t[1]) if box else 0, default=None)  # the target nearest the box
        true_class = CLASSES[label[0]] if label else "empty"
        per_clip[clip][result] += 1
        confusion[true_class][CLASSES[box[0]] if box and box[1] >= 0.5 else "no box"] += 1
        frames.append({"frame": name, "clip": clip, "bin": clip_bin[clip], "true_class": true_class,
                       "true_box": [round(v, 4) for v in label[1]] if label else "",
                       "box_class": CLASSES[box[0]] if box else "", "box_conf": round(box[1], 4) if box else "",
                       "box": [round(v, 4) for v in box[2]] if box else "",
                       "iou": round(iou(box[2], label[1]), 3) if box and label else "", "outcome": result})
    write_csv(out / "frames.csv", frames)
    order = sorted(per_clip, key=lambda c: (clips[c]["cls"], BINS.index(clips[c]["bin"]), c))
    write_csv(out / "per_clip.csv", [{"clip": c, "class": clips[c]["cls"], "bin": clips[c]["bin"],
                                      "frames": sum(per_clip[c].values()), **per_clip[c]} for c in order])
    print("\nStrongest box at confidence 0.5 (rows: true class, columns: class of the box)")
    print(" " * 12 + "".join(f"{c:>11s}" for c in CLASSES + ["no box"]))
    for c, row in confusion.items():
        print(f"{c:12s}" + "".join(f"{n:11d}" for n in row.values()))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
