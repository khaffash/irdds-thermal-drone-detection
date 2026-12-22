"""Detection scores per distance bin, the way Svanstrom et al. (ICPR 2020) report them.

Used by src/score.py. notebooks/03_evaluation.ipynb (issue #26) holds an older copy with
one box and one target per frame, because Kaggle cannot import from this private repository.

- A box counts only if its confidence is at least `conf` (0.5 in the paper).
- It is a true positive (TP) if its class is right and its IoU with a labelled
  target is at least 0.5. If several boxes are right on the same target, one TP is
  counted and the others are not used. Every other counted box is a false positive
  (FP) for the class it names. A target without a TP is a false negative (FN).
- Precision and recall are computed per class, then averaged over the 4 classes in
  each distance bin. F1 comes from the averaged precision and recall.

Every box of a frame counts, as in Svanstrom's papers (D-22). Scores before D-22 count
only the most confident box: pass the boxes through `strongest_boxes` first.

All boxes are (x1, y1, x2, y2) in normalised image coordinates (0 to 1). IoU does
not change when x and y are scaled to pixels, so no image size is needed.
"""

from pathlib import Path

CLASSES = ["airplane", "bird", "drone", "helicopter"]
BINS = ["close", "medium", "distant"]


def iou(a, b):
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def clip_of(frame):
    """'IR_DRONE_001_0042' -> 'IR_DRONE_001'."""
    return frame.rsplit("_", 1)[0]


def read_labels(label_dir):
    """{frame: [(class_id, (x1, y1, x2, y2)), ...]} from YOLO .txt files, one entry per target."""
    truth = {}
    for path in sorted(Path(label_dir).glob("*.txt")):
        truth[path.stem] = []
        for line in path.read_text().splitlines():
            c, xc, yc, w, h = map(float, line.split())
            truth[path.stem].append((int(c), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
    return truth


def all_boxes(model, image_dir, imgsz=640, device="cpu", batch=32):
    """{frame: [(class_id, confidence, (x1, y1, x2, y2)), ...]}, the most confident box first.

    Predicts once at confidence 0.001, so any threshold can be applied afterwards.
    """
    images = sorted(str(p) for p in Path(image_dir).glob("*.jpg"))
    out = {}
    for i in range(0, len(images), batch):
        for r in model.predict(images[i:i + batch], imgsz=imgsz, conf=0.001, device=device,
                               verbose=False):
            boxes = [(int(c), float(s), tuple(float(v) for v in xyxy))
                     for c, s, xyxy in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
            out[Path(r.path).stem] = sorted(boxes, key=lambda b: -b[1])
    return out


def strongest_boxes(boxes):
    """Only the most confident box of each frame, from the output of all_boxes()."""
    return {frame: b[:1] for frame, b in boxes.items()}


def match(targets, boxes, iou_min=0.5):
    """The found targets and the right boxes of one frame, as two sets of indices.

    Each target is paired with one box of its class, the highest IoU first. A second right box on a
    found target is in the set of right boxes too, so it is no false positive.
    """
    pairs = sorted(((iou(box, target), i, j) for i, (c, _, box) in enumerate(boxes)
                    for j, (t, target) in enumerate(targets) if c == t), reverse=True)
    pairs = [p for p in pairs if p[0] >= iou_min]
    used, found = set(), set()
    for _, i, j in pairs:
        if i not in used and j not in found:
            used.add(i)
            found.add(j)
    return found, {i for _, i, _ in pairs}


def counts(truth, boxes, clip_bin, conf=0.5, iou_min=0.5):
    """{(bin, class_id): [TP, FP, FN]}. `boxes` comes from all_boxes()."""
    n = {(b, c): [0, 0, 0] for b in BINS for c in range(len(CLASSES))}
    for frame, targets in truth.items():
        b = clip_bin[clip_of(frame)]
        shown = [box for box in boxes.get(frame, []) if box[1] >= conf]
        found, right = match(targets, shown, iou_min)
        for j, (c, _) in enumerate(targets):
            n[(b, c)][0 if j in found else 2] += 1
        for i, (c, _, _) in enumerate(shown):
            if i not in right:
                n[(b, c)][1] += 1
    return n


def average_precision(truth, boxes, clip_bin, bin_, class_id, iou_min=0.5):
    """Area under the precision-recall curve of one class in one distance bin.

    The mean over the 4 classes is the mAP of Svanstrom's Table 5 (journal version, 2022).
    """
    n_targets, ranked = 0, []
    for frame, targets in truth.items():
        if clip_bin[clip_of(frame)] != bin_:
            continue
        left = [target for c, target in targets if c == class_id]
        n_targets += len(left)
        for c, s, box in boxes.get(frame, []):  # the most confident first
            if c == class_id:
                best = max(left, key=lambda target: iou(box, target), default=None)
                hit = best is not None and iou(box, best) >= iou_min
                ranked.append((s, hit))
                if hit:
                    left.remove(best)  # one hit per target
    ranked.sort(key=lambda r: -r[0])
    hits = area = 0
    for k, (_, hit) in enumerate(ranked, 1):
        if hit:
            hits += 1
            area += hits / k
    return area / n_targets if n_targets else 0.0


def precision_recall(tp, fp, fn):
    """Precision and recall; 0 when there is nothing to divide by."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def scores_per_bin(n, classes=None):
    """{bin: (precision, recall, F1)}, precision and recall averaged over `classes`.

    classes=None averages all 4 classes (Svanstrom's table); classes=[2] gives drones only.
    """
    classes = range(len(CLASSES)) if classes is None else classes
    out = {}
    for b in BINS:
        pr = [precision_recall(*n[(b, c)]) for c in classes]
        p = sum(x[0] for x in pr) / len(pr)
        r = sum(x[1] for x in pr) / len(pr)
        out[b] = (p, r, f1(p, r))
    return out


def mean_f1(per_bin):
    """Average of the three bins' F1, as in Svanstrom's Table III (0.7601 for YOLOv2)."""
    return sum(v[2] for v in per_bin.values()) / len(per_bin)
