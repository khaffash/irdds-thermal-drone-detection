"""Finds the original recording of every infrared clip and makes the split of EXP-13 (decision D-25).

    python src/recordings.py --dataset <folder of Drone-detection-dataset> --out <folder>      (about 5 minutes, CPU)

The dataset cuts its recordings into clips of about ten seconds and does not say which clips belong together.
This script finds it out in four steps and then chooses the test recordings by a fixed rule. No model is used.

1. Every mp4 file stores the time of the recording it was cut from ("Media created" in Windows). Clips with the
   same time come from the same recording.
2. 35 clips were edited by the authors before they were saved, so their stored time is that of the edit. Most of
   them are glued from parts of several recordings. They are cut at the joints, and each part is compared with
   all other clips: if both show the same picture without any shift (at least 15 matching SIFT key points, less
   than 1.5 pixels), the camera stood in the same position, so it is the same recording.
3. A part that shows the place of a clip, but from another camera position, gets only the place (at least 12
   matching key points). Some places were recognised by eye (BY_EYE).
4. Two recordings of one day that show the same picture without any shift, as in step 2, count as one.

The rule for the split:
- Whole recordings go to the test. None of them has a clip of the first validation set, which chose the recipe.
- The test has at least 5 clips (whole or in part) of every class and distance, or all there are.
- Of all such choices, the one that takes the fewest video frames away from training is used.
- A part whose recording is not found is never tested. It is used for training only if no test recording was made
  at its place on that day.
- If one part of a glued clip is in the test, its other parts are not used, so no clip name is in both sets.

Written to --out: parts.csv, one row per clip or part. recorded_at is the time of the recording, recording is the
name of the recording after step 4, use says where the frames go.
"""
import argparse
import csv
import datetime
import glob
import hashlib
import itertools
import math
import os
import struct
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
import numpy as np
import scipy.io
from mcos_decoder.stream import MatStream

REPO = Path(os.environ.get("IRDDS_REPO", Path(__file__).resolve().parents[1]))
CLASSES, BINS = ["airplane", "bird", "drone", "helicopter"], ["close", "medium", "distant"]
MIN_CLIPS = 5              # as in the second test (D-22) and in Svanstrom's test
SAME_POSITION = (15, 1.5)  # matching key points, pixels
SAME_PLACE = 12            # matching key points

# Parts (clip, first frame) without a key-point match whose place is clear to the eye
BY_EYE = {("IR_AIRPLANE_001", 161): "2020-03-22", ("IR_AIRPLANE_018", 248): "2020-03-22",      # airport fence
          ("IR_AIRPLANE_066", 152): "2020-04-16", ("IR_AIRPLANE_066", 271): "2020-04-16",      # fence at the runway
          ("IR_AIRPLANE_067", 141): "2020-04-16", ("IR_AIRPLANE_067", 285): "2020-04-16",
          ("IR_BIRD_009", 213): "2020-03-28", ("IR_BIRD_009", 244): "2020-03-28",              # harbour
          ("IR_BIRD_009", 274): "2020-03-28", ("IR_BIRD_023", 0): "2020-03-28",
          ("IR_BIRD_023", 145): "2020-03-28", ("IR_BIRD_024", 279): "2020-03-28",
          ("IR_HELICOPTER_054", 219): "2020-04-17", ("IR_HELICOPTER_055", 0): "2020-04-17",    # stones at the sea
          ("IR_HELICOPTER_055", 132): "2020-04-17"}
# Parts with the menu text of the camera in the picture. No other clip has it. They count as one recording
MENU_TEXT = {("IR_AIRPLANE_001", 0), ("IR_AIRPLANE_062", 0), ("IR_AIRPLANE_063", 0), ("IR_AIRPLANE_064", 166),
             ("IR_AIRPLANE_065", 0)}


def stored_times(path):
    """(time of the recording, time of saving) from the movie header of an mp4 file."""
    data = open(path, "rb").read()

    def boxes(start, end):
        while start + 8 <= end:
            size, kind = struct.unpack(">I4s", data[start:start + 8])
            head = 8
            if size == 1:
                size, head = struct.unpack(">Q", data[start + 8:start + 16])[0], 16
            if size < head:
                return
            yield kind, start + head, start + size
            start += size

    for kind, start, end in boxes(0, len(data)):
        if kind == b"moov":
            for kind2, start2, _ in boxes(start, end):
                if kind2 == b"mvhd":
                    created, saved = struct.unpack(">II", data[start2 + 4:start2 + 12])
                    zero = datetime.datetime(1904, 1, 1)
                    return zero + datetime.timedelta(seconds=created), zero + datetime.timedelta(seconds=saved)
    raise ValueError(f"no movie header in {path}")


def is_edited(created, saved):
    """True if the stored time is that of an edit: saved within 3 minutes, or stored at night (IR_DRONE_007)."""
    return (saved - created).total_seconds() < 180 or created.hour >= 20 or created.hour < 6


def read_labels(path):
    """[[(class id, x, y, w, h), ...], ...]: the targets of every video frame, as in notebook 01 (D-23)."""
    data = scipy.io.loadmat(path)["__function_workspace__"].tobytes()
    tables = []

    def walk(element, depth):
        if element.type_id == 14 and depth == 5:
            kind, size, _, *values = element.children
            tables.append((kind.as_array()[0] & 255, size.as_array()[0], values))
        else:
            for child in element.children:
                walk(child, depth + 1)

    for element in MatStream(data).walk():
        walk(element, 0)
    frames = []
    for i in range(len(tables) - 4):
        row = tables[i:i + 5]
        if [kind for kind, _, _ in row] == [13, 6, 6, 6, 6]:
            frames.append([(c, *box) for c, (_, n, values) in enumerate(row[1:]) if n
                           for box in values[0].as_array().reshape(4, n).T.tolist()])
    return frames


def key_points(picture, targets):
    """Positions and descriptors (length 1) of the SIFT key points, without the targets and the border."""
    picture = cv2.createCLAHE(4, (8, 8)).apply(cv2.GaussianBlur(picture, (0, 0), 1.6))
    picture = cv2.resize(picture, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    mask = np.zeros_like(picture)
    mask[12:-12, 12:-12] = 255
    for _, x, y, w, h in targets:
        cv2.rectangle(mask, (int(2 * x) - 12, int(2 * y) - 12), (int(2 * (x + w)) + 12, int(2 * (y + h)) + 12), 0, -1)
    sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.006, edgeThreshold=25)
    points, desc = sift.detectAndCompute(picture, mask)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    return np.float32([p.pt for p in points]) / 2, desc / np.maximum(np.linalg.norm(desc, axis=1, keepdims=True), 1e-6)


def read_clip(job):
    """Parts of a clip (cut at the joints if it was edited) with the key points of a few pictures of each part."""
    video, name, edited = job
    cv2.setNumThreads(1)
    capture, pictures = cv2.VideoCapture(f"{video}/{name}.mp4"), []
    while True:
        ok, picture = capture.read()
        if not ok:
            break
        pictures.append(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    labels = read_labels(f"{video}/{name}_LABELS.mat")
    assert len(labels) == len(pictures), name
    borders = [0]
    if edited:
        small = [cv2.resize(p, (80, 64), interpolation=cv2.INTER_AREA).astype(np.float32) for p in pictures]
        change = np.array([np.abs(a - b).mean() for a, b in zip(small[1:], small)])
        for i, c in enumerate(change):
            if c > 9 and c > 5 * np.median(change[max(0, i - 8):i + 9]) + 1 and i + 1 - borders[-1] >= 8:
                borders.append(i + 1)
    borders.append(len(pictures))
    parts = []
    for a, b in zip(borders, borders[1:]):
        chosen = sorted({a + 2, b - 3} if edited else {0, round((b - 1) * 0.6), b - 1})
        parts.append((a, b, [key_points(pictures[i], labels[i]) for i in chosen]))
    return name, parts


def compare(one, two):
    """(matching key points, shift in pixels) between two pictures, or (0, None)."""
    (points_a, desc_a), (points_b, desc_b) = one, two
    if min(len(points_a), len(points_b)) < 8:
        return 0, None
    likeness = desc_a @ desc_b.T
    first, rows = likeness.argmax(1), np.arange(len(likeness))
    best = likeness[rows, first]
    likeness[rows, first] = -1
    good = 2 - 2 * best < 0.64 * (2 - 2 * likeness.max(1))          # Lowe's ratio 0.8
    if good.sum() < 8:
        return 0, None
    cv2.setRNGSeed(0)
    turn, inliers = cv2.estimateAffinePartial2D(points_b[first[good]], points_a[good], method=cv2.RANSAC,
                                                ransacReprojThreshold=3)
    if turn is None or not 0.7 < math.hypot(turn[0, 0], turn[1, 0]) < 1.4:
        return 0, None
    return int(inliers.sum()), math.dist(turn @ (160, 200, 1), (160, 200))


def compare_many(job):
    """The best match over all pairs of pictures, and the best one without a shift."""
    key, pictures_a, pictures_b = job
    cv2.setNumThreads(1)
    best = still = 0
    for a in pictures_a:
        for b in pictures_b:
            n, shift = compare(a, b)
            best = max(best, n)
            if n and shift < SAME_POSITION[1]:
                still = max(still, n)
    return key, best, still


def choose_test(groups, day_of, unknown, old_val):
    """The rule: the cheapest set of whole recordings with enough clips of every class and distance."""
    cells = [(c, b) for c in CLASSES for b in BINS]
    free = sorted(g for g in groups if g not in old_val)
    clips = {g: [len({p["clip"] for p in groups[g] if (p["class"], p["distance"]) == cell}) for cell in cells]
             for g in free}
    frames = {g: sum(p["frames"] for p in groups[g]) for g in free}
    need = tuple(min(MIN_CLIPS, sum(clips[g][i] for g in free)) for i in range(len(cells)))
    best = (math.inf, [])
    days = sorted({day_of[g] for g in free})
    for n in range(len(days) + 1):
        for some in itertools.combinations(days, n):                 # the days with a test recording
            if any(sum(clips[g][i] for g in free if day_of[g] in some) < need[i] for i in range(len(cells))):
                continue
            lost = sum(unknown[d] for d in some)                     # their parts without a recording cannot be used
            state = {(0,) * len(cells): (lost, [()])}
            for g in (g for g in free if day_of[g] in some):
                new = dict(state)
                for have, (cost, sets) in state.items():
                    now = tuple(min(a, b + c) for a, b, c in zip(need, have, clips[g]))
                    if now not in new or cost + frames[g] < new[now][0]:
                        new[now] = (cost + frames[g], [s + (g,) for s in sets])
                    elif cost + frames[g] == new[now][0]:
                        new[now] = (new[now][0], new[now][1] + [s + (g,) for s in sets])
                state = new
            if need in state and state[need][0] <= best[0]:
                cost, sets = state[need]
                best = (cost, sorted(set(sets) | set(best[1] if cost == best[0] else [])))
    return dict(zip(cells, need)), best


def main():
    parser = argparse.ArgumentParser(description="Find the recordings and make the split of EXP-13.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    videos = f"{args.dataset}/Data/Video_IR"
    clips = {r["clip"]: r for r in csv.DictReader(open(REPO / "configs/splits/clips.csv", encoding="utf-8"))}
    names = sorted(Path(p).stem for p in glob.glob(f"{videos}/IR_*.mp4"))
    times = {n: stored_times(f"{videos}/{n}.mp4") for n in names}
    edited = {n for n in names if is_edited(*times[n])}
    recording = {n: str(times[n][0]) for n in names if n not in edited}
    print(len(names), "clips,", len(set(recording.values())), "recordings from the stored times,", len(edited),
          "edited clips")

    with ProcessPoolExecutor() as pool:
        data = dict(pool.map(read_clip, [(videos, n, n in edited) for n in names], chunksize=4))
        parts = [(n, a, b, pictures) for n in sorted(edited) for a, b, pictures in data[n]]
        jobs = (((i, k), pictures, data[k][0][2]) for i, (n, a, b, pictures) in enumerate(parts) for k in recording)
        found = defaultdict(list)
        for (i, k), best, still in pool.map(compare_many, jobs, chunksize=40):
            found[i].append((still, best, k))

        # 4. recordings of one day whose pictures match without a shift
        by_time = defaultdict(list)
        for n, t in recording.items():
            by_time[t].append(n)
        jobs = (((s, t), [data[a][0][2][0], data[a][0][2][-1]], [data[b][0][2][0], data[b][0][2][-1]])
                for s, t in itertools.combinations(sorted(by_time), 2) if s[:10] == t[:10]
                for a in by_time[s] for b in by_time[t])
        one, points = {t: t for t in by_time}, defaultdict(int)
        for pair, _, still in pool.map(compare_many, jobs, chunksize=40):
            points[pair] = max(points[pair], still)
    for (s, t), n in sorted(points.items()):
        if n >= SAME_POSITION[0]:
            print(f"counted as one recording: {s} and {t[11:]} ({n} key points without a shift)")
            old, new = one[t], one[s]
            one = {k: new if v == old else v for k, v in one.items()}

    rows = []
    for n in names:
        if n in clips and n not in edited:
            rows.append({"clip": n, "first": 0, "end": data[n][0][1], "recorded_at": recording[n],
                         "recording": one[recording[n]], "found_by": "time in the file", "day": recording[n][:10]})
    for i, (n, a, b, _) in enumerate(parts):
        if n not in clips:
            continue
        still, _, clip = max(found[i])
        best, place = max((best, k) for _, best, k in found[i])
        row = {"clip": n, "first": a, "end": b, "recorded_at": "", "recording": "", "found_by": "not found", "day": ""}
        if (n, a) in MENU_TEXT:
            row.update(recording="camera menu text", found_by="menu text in the picture", day="camera menu text")
        elif still >= SAME_POSITION[0]:
            row.update(recorded_at=recording[clip], recording=one[recording[clip]], found_by="camera position",
                       day=recording[clip][:10])
        elif best >= SAME_PLACE:
            row.update(found_by="place only (key points)", day=recording[place][:10])
        elif (n, a) in BY_EYE:
            row.update(found_by="place only (by eye)", day=BY_EYE[n, a])
        rows.append(row)
    rows.sort(key=lambda r: (r["clip"], r["first"]))
    groups, unknown, old_val, day_of = defaultdict(list), Counter(), set(), {}
    for r in rows:
        info = clips[r["clip"]]
        r.update({"class": info["cls"], "distance": info["bin"], "first_split": info["split"],
                  "frames": r["end"] - r["first"]})
        if r["recording"]:
            groups[r["recording"]].append(r)
            day_of[r["recording"]] = r["day"]
            if r["first_split"] == "val":
                old_val.add(r["recording"])
        else:
            unknown[r["day"]] += r["frames"]
    need, (cost, answers) = choose_test(groups, day_of, unknown, old_val)
    print("clips needed:", {" ".join(k): v for k, v in need.items()})
    print(len(answers), "answer(s) of the rule, frames taken away from training:", cost + unknown[""])
    test = set(answers[0])
    test_days = {day_of[g] for g in test}
    test_clips = {r["clip"] for r in rows if r["recording"] in test}
    for r in rows:
        if r["recording"] in test:
            r["use"] = "test"
        elif r["clip"] in test_clips or not r["recording"] and (not r["day"] or r["day"] in test_days):
            r["use"] = "not used"
        else:
            r["use"] = "training"

    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["clip", "class", "distance", "first_split", "first", "end", "frames", "recorded_at", "recording",
              "found_by", "day", "use"]
    with open(args.out / "parts.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for column in ("recording", "clip"):
        both = {r[column] for r in rows if r["use"] == "test"} & {r[column] for r in rows if r["use"] == "training"}
        assert not both, both
    print("no recording and no clip is in both sets")
    print("frames:", {u: sum(r["frames"] for r in rows if r["use"] == u) for u in ("training", "test", "not used")})
    print("test recordings:")
    for g in sorted(test):
        print("  ", g, dict(Counter(f"{r['class']} {r['distance']}" for r in groups[g])))
    print("md5 of parts.csv:", hashlib.md5((args.out / "parts.csv").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
