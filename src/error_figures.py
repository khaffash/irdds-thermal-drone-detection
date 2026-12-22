"""Pictures of the errors for docs/notes/error-analysis.md (issue #27).

    python src/error_figures.py --frames runs/score/final/frames.csv --images data/irdds/images/test

Reads frames.csv from src/score.py (strongest box per frame, confidence 0.5, IoU 0.5) and draws:
    false_alarms.png   a drone box with no drone under it (none in the frame, or IoU under 0.2 with it):
                       the most confident one of each clip, the 10 most confident clips
    missed_drones.png  a drone frame without a correct drone box: the middle one of each clip, for the
                       10 clips with the most of them
"""
import argparse
import ast
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

TEAL, VIOLET = "#00c7cb", "#938bdb"  # the demo's colours: drone boxes, boxes of the other classes
CROP = 96                            # side of the shown square, in pixels of the 320x256 frame


def read_frames(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        r["conf"] = float(r["box_conf"] or 0)
        r["iou"] = float(r["iou"] or 0)
        r["number"] = int(r["frame"].rsplit("_", 1)[1])
        for k in ("true_box", "box"):
            r[k] = ast.literal_eval(r[k]) if r[k] else None
    return rows


def pick(rows, best, clip_order, n=10):
    """One frame per clip: `best` picks it from the clip's rows, `clip_order` sorts the clips."""
    by_clip = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r)
    return [best(by_clip[c]) for c in sorted(by_clip, key=lambda c: clip_order(by_clip[c]))][:n]


def panel(ax, r, images, target):
    """The part of the frame around `target`, with the labelled box and the model's box."""
    image = cv2.cvtColor(cv2.imread(str(Path(images) / f"{r['frame']}.jpg")), cv2.COLOR_BGR2RGB)
    h, w = image.shape[:2]
    size = int(min(max(CROP, 1.6 * (target[2] - target[0]) * w), w, h))
    x = int(min(max((target[0] + target[2]) / 2 * w - size / 2, 0), w - size))
    y = int(min(max((target[1] + target[3]) / 2 * h - size / 2, 0), h - size))
    ax.imshow(image[y:y + size, x:x + size], extent=(x, x + size, y + size, y), interpolation="bicubic")
    seen = r["conf"] >= 0.5
    for box, colour, style in ((r["true_box"], "white", "--"),
                               (r["box"] if seen else None, TEAL if r["box_class"] == "drone" else VIOLET, "-")):
        if box:
            ax.add_patch(Rectangle((box[0] * w, box[1] * h), (box[2] - box[0]) * w, (box[3] - box[1]) * h,
                                   fill=False, edgecolor=colour, linewidth=1.6, linestyle=style, clip_on=True))
    ax.set_xlim(x, x + size)
    ax.set_ylim(y + size, y)
    ax.set_xticks([])
    ax.set_yticks([])
    text = f"{r['box_class']} {r['conf']:.2f}" if seen else "no box"
    other = r["box"] if target is r["true_box"] else r["true_box"]
    if seen and other and (other[2] * w < x or other[0] * w > x + size or other[3] * h < y or other[1] * h > y + size):
        text += ", elsewhere" if target is r["true_box"] else ", real drone elsewhere"
    ax.set_title(f"{r['clip']} ({r['bin']}), frame {r['number']}\n{text}", fontsize=7.5, loc="left")


def figure(path, title, rows, images, target):
    if not rows:
        print(path, "not drawn: there is no such frame")
        return
    columns = 5
    lines = -(-len(rows) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(12.5, 2.85 * lines + 0.5), squeeze=False,
                             layout="constrained")
    for ax, r in zip(axes.flat, rows):
        panel(ax, r, images, r[target])
    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")
    fig.suptitle(f"{title}\nDashed white: labelled box. Teal: drone box. Violet: box of another class. Confidence 0.5.",
                 x=0.005, ha="left", fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path, [f"{r['clip']} {r['number']}" for r in rows])


def main():
    ap = argparse.ArgumentParser(description="Draw 10 false alarms and 10 missed drones.")
    ap.add_argument("--frames", required=True, help="frames.csv from src/score.py")
    ap.add_argument("--images", required=True, help="folder with the scored frames")
    ap.add_argument("--out", default="results/figures/errors")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_frames(args.frames)

    false_alarms = [r for r in rows if r["box_class"] == "drone" and r["conf"] >= 0.5
                    and (r["true_class"] != "drone" or r["iou"] < 0.2)]
    figure(out / "false_alarms.png", "False alarms: a drone box with no drone under it, one per clip",
           pick(false_alarms, lambda v: max(v, key=lambda r: r["conf"]), lambda v: -max(r["conf"] for r in v)),
           args.images, "box")
    missed = [r for r in rows if r["true_class"] == "drone" and r["outcome"] != "hit"]
    figure(out / "missed_drones.png", "Missed drones: a drone frame without a correct drone box, one per clip",
           pick(missed, lambda v: v[len(v) // 2], lambda v: -len(v)), args.images, "true_box")


if __name__ == "__main__":
    main()
