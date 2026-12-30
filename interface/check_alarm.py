"""Checks the alarm rule on whole clips (decision D-26).

Every frame of each clip goes through the same model, tracker and rule as in the monitor. The script notes when the
alarm rings for the first time. It does not check where in the picture the object was. On the laptop one list of 54
clips takes about eight minutes.

    python interface/check_alarm.py --clips PATH\\TO\\Data\\Video_IR --list configs/splits/test.txt
"""
import argparse
import csv
import statistics
from pathlib import Path

import cv2

from engine import ROOT, Engine
from objects import Objects


def first_alarm(engine, file):
    """The second of the clip in which the alarm rings for the first time, or None."""
    clip = cv2.VideoCapture(str(file))
    if not clip.isOpened():
        raise SystemExit(f"Not found: {file}")
    fps, objects, n = clip.get(cv2.CAP_PROP_FPS), Objects(clip.get(cv2.CAP_PROP_FRAME_WIDTH)), 0
    engine.model.predictor.trackers[0].reset()
    while (frame := clip.read()[1]) is not None:
        boxes, _ = engine.detect(frame)
        if any(event == "alarm" for event, _ in objects.update(n / fps, boxes)):
            return n / fps
        n += 1


def main():
    ap = argparse.ArgumentParser(description="On which clips does the drone alarm ring?")
    ap.add_argument("--clips", required=True, help="the folder Data/Video_IR of the dataset")
    ap.add_argument("--list", default="configs/splits/test.txt", help="a text file with one clip name per line")
    ap.add_argument("--model", default="weights/yolo11n_s2_final.onnx")
    ap.add_argument("--out", help="also write the table to this .csv file")
    args = ap.parse_args()

    engine = Engine(ROOT / args.model, [], None)
    engine.load()
    rows = []
    for clip in (ROOT / args.list).read_text().split():
        second = first_alarm(engine, Path(args.clips) / f"{clip}.mp4")
        rows.append((clip, "no" if second is None else "yes", "" if second is None else f"{second:.2f}"))
        print(*rows[-1])
    drones = [r for r in rows if "DRONE" in r[0]]
    others = [r for r in rows if "DRONE" not in r[0]]
    after = [float(r[2]) for r in drones if r[2]]
    print(f"\n{len(after)} of {len(drones)} drone clips ring, half of them within {statistics.median(after):.2f} s, "
          f"the slowest after {max(after):.2f} s\n{sum(r[1] == 'yes' for r in others)} of {len(others)} other clips "
          f"ring wrongly: {', '.join(r[0] for r in others if r[1] == 'yes')}")
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as file:
            csv.writer(file, lineterminator="\n").writerows([("clip", "alarm", "after_s"), *rows])


if __name__ == "__main__":
    main()
