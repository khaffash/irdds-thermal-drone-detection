"""How much does the mean F1 depend on which clips are in the test set?

Draws the test clips again with replacement, 5,000 times, inside each class and distance, and calculates the
mean F1 each time (every box, confidence 0.5, as in src/score.py). It prints the 95 % range and the share of the
draws above YOLOv2. The draws show the effect of the clips for one trained model only: they treat clips as
independent, although several clips can come from one recording (D-25).

    python src/clip_draws.py --detections runs/score/<run>/detections.json --labels <data>/labels/test

`detections.json` is written by src/score.py. The labels are the test labels of the same run.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from metrics import BINS, CLASSES, clip_of, counts, read_labels
from score import YOLOV2

REPO = Path(__file__).resolve().parents[1]


def clip_counts(labels, boxes, clip_bin):
    """{clip: 4 x 3 array of TP, FP and FN, one row per class}."""
    frames = defaultdict(dict)
    for name, targets in labels.items():
        frames[clip_of(name)][name] = targets
    out = {}
    for clip, truth in sorted(frames.items()):
        n = counts(truth, boxes, clip_bin)
        out[clip] = np.array([n[(clip_bin[clip], c)] for c in range(len(CLASSES))], dtype=float)
    return out


def mean_f1(weights, table, bins):
    """Mean F1 (all classes, drones) of every row of `weights`: how often each clip was drawn."""
    f1 = lambda p, r: np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    scores = []
    for b in BINS:
        n = np.einsum("dk,kcs->dcs", weights[:, bins == b], table[bins == b])
        p = n[..., 0] / np.maximum(n[..., 0] + n[..., 1], 1e-12)
        r = n[..., 0] / np.maximum(n[..., 0] + n[..., 2], 1e-12)
        drone = CLASSES.index("drone")
        scores.append((f1(p.mean(1), r.mean(1)), f1(p[:, drone], r[:, drone])))
    return {name: np.mean([s[i] for s in scores], axis=0) for i, name in enumerate(("all classes", "drone"))}


def main():
    ap = argparse.ArgumentParser(description="Draw the test clips again and calculate the mean F1 each time.")
    ap.add_argument("--detections", required=True, help="detections.json of src/score.py")
    ap.add_argument("--labels", required=True, help="folder with the test labels of the same run")
    ap.add_argument("--draws", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    labels, boxes = read_labels(args.labels), json.load(open(args.detections, encoding="utf-8"))
    if set(labels) != set(boxes):
        raise SystemExit(f"{len(set(labels) ^ set(boxes))} pictures are only in the labels or only in the detections")
    rows = {r["clip"]: r for r in csv.DictReader(open(REPO / "configs/splits/clips.csv", encoding="utf-8"))}
    per_clip = clip_counts(labels, boxes, {name: r["bin"] for name, r in rows.items()})

    names = list(per_clip)
    table = np.stack([per_clip[c] for c in names])
    bins = np.array([rows[c]["bin"] for c in names])
    groups = defaultdict(list)
    for i, c in enumerate(names):
        groups[(rows[c]["bin"], rows[c]["cls"])].append(i)
    weights, rng = np.zeros((args.draws, len(names))), np.random.default_rng(args.seed)
    for draw in weights:
        for group in groups.values():
            np.add.at(draw, rng.choice(group, len(group)), 1)

    once, drawn = mean_f1(np.ones((1, len(names))), table, bins), mean_f1(weights, table, bins)
    print(f"{len(names)} clips, {len(labels):,} pictures, {args.draws:,} draws, seed {args.seed}")
    for name, f in drawn.items():
        low, high = np.percentile(f, [2.5, 97.5])
        print(f"{name:12s} mean F1 {once[name][0]:.4f} | 95 % of the draws {low:.3f} to {high:.3f} | "
              f"above YOLOv2 ({YOLOV2[name]}) in {100 * (f > YOLOV2[name]).mean():.1f} % of the draws")


if __name__ == "__main__":
    main()
