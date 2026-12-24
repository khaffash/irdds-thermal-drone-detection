"""Camera views of the drone clips (D-20), and the drone F1 per view.

1. Find the views. Two clips have the same view if the median pictures of their videos agree (correlation above
   0.9 after a high-pass filter). The result is configs/splits/drone_views.csv:

    python src/camera_views.py --videos <dataset>/Data/Video_IR

2. Score one run per view and distance, from the pictures of the drone clips only (every box, confidence 0.5):

    python src/camera_views.py --detections runs/score/<run>/detections.json --labels <data>/labels/test
        --train configs/splits/train.txt configs/splits/val.txt

`--train` lists the training clips of that run. The example is EXP-11, which trained on both lists.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from metrics import BINS, CLASSES, clip_of, counts, f1, precision_recall, read_labels

REPO = Path(__file__).resolve().parents[1]
VIEWS = REPO / "configs/splits/drone_views.csv"
SAME_VIEW = 0.9


def median_picture(path):
    """Median of every 15th frame: the background without the drone."""
    import cv2
    video, frames, i = cv2.VideoCapture(str(path)), [], 0
    while True:
        ok, frame = video.read()
        if not ok:
            break
        if i % 15 == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        i += 1
    picture = np.median(np.stack(frames), axis=0).astype(np.uint8).astype(np.float32)
    picture -= cv2.GaussianBlur(picture, (0, 0), 15)   # keep the details, not the brightness
    picture = cv2.GaussianBlur(picture, (0, 0), 1.2)
    picture -= picture.mean()
    return (picture / (np.linalg.norm(picture) + 1e-6)).ravel()


def find_views(videos, clips):
    """{clip: number of its view}. The views are numbered in the order of the clip names."""
    pictures = np.stack([median_picture(Path(videos) / f"{c}.mp4") for c in clips])
    same, view, number = pictures @ pictures.T > SAME_VIEW, {}, 0
    for i in range(len(clips)):
        if clips[i] in view:
            continue
        number += 1
        view[clips[i]], waiting = number, [i]
        while waiting:                                 # follow all clips that agree with a clip of this view
            for j in np.flatnonzero(same[waiting.pop()]):
                if clips[j] not in view:
                    view[clips[j]] = number
                    waiting.append(j)
    return view


def main():
    ap = argparse.ArgumentParser(description="Find the camera views of the drone clips, or score a run per view.")
    ap.add_argument("--videos", help="folder Data/Video_IR of the dataset: find the views")
    ap.add_argument("--detections", help="detections.json of src/score.py: score a run")
    ap.add_argument("--labels", help="folder with the test labels of the same run")
    ap.add_argument("--train", nargs="+", default=[], help="text files with the training clips of the run")
    args = ap.parse_args()
    if not args.videos and not (args.detections and args.labels):
        ap.error("give --videos, or --detections and --labels")
    rows = {r["clip"]: r for r in csv.DictReader(open(REPO / "configs/splits/clips.csv", encoding="utf-8"))}
    if args.videos:
        view = find_views(args.videos, sorted(c for c, r in rows.items() if r["cls"] == "drone"))
        with open(VIEWS, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([("clip", "view"), *view.items()])
        print(f"{len(view)} drone clips, clips per view: {dict(sorted(Counter(view.values()).items()))}")
    if not args.detections:
        return

    view = {r["clip"]: int(r["view"]) for r in csv.DictReader(open(VIEWS, encoding="utf-8"))}
    train = Counter(view[c] for path in args.train for c in Path(path).read_text().split() if c in view)
    boxes, frames = json.load(open(args.detections, encoding="utf-8")), defaultdict(dict)
    for name, targets in read_labels(args.labels).items():
        clip = clip_of(name)
        if clip in view:
            frames[(BINS.index(rows[clip]["bin"]), view[clip])][name] = targets
    print("distance  view  training clips  test clips  drone F1")
    for (b, v), truth in sorted(frames.items()):
        n = counts(truth, boxes, {c: BINS[b] for c in view})
        p, r = precision_recall(*n[(BINS[b], CLASSES.index("drone"))])
        clips = len({clip_of(name) for name in truth})
        print(f"{BINS[b]:8s}  {v:4d}  {train[v] if args.train else '-':>14}  {clips:10d}  {f1(p, r):8.3f}")


if __name__ == "__main__":
    main()
