"""Detection scores per distance bin, the way Svanstrom et al. (ICPR 2020) report them.

Used by src/score.py. notebooks/03_evaluation.ipynb (issue #26) holds an older copy with
the one-box rule only, because Kaggle cannot import from this private repository.

What is the same in both rules below:
- A box counts only if its confidence is at least `conf` (0.5 in the paper).
- It is a true positive (TP) if its class is right and its IoU with the labelled
  box is at least 0.5. Every other counted box is a false positive (FP) for the
  class it names. A labelled target without a TP is a false negative (FN).
- Precision and recall are computed per class, then averaged over the 4 classes in
  each distance bin. F1 comes from the averaged precision and recall.

Which boxes of a frame count:
- `counts_every_box`: all of them, as in Svanstrom's papers (D-22). If several boxes
  are right on the same target, one TP is counted and the others are not used.
- `counts`: only the most confident one. All scores before D-22 use this rule.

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
    """{frame: (class_id, (x1, y1, x2, y2))} from YOLO .txt files; None for empty frames."""
    truth = {}
    for path in sorted(Path(label_dir).glob("*.txt")):
        text = path.read_text().split()
        if not text:
            truth[path.stem] = None
            continue
        c, xc, yc, w, h = map(float, text[:5])  # one box per frame in this dataset
        truth[path.stem] = (int(c), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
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
    """{frame: the most confident box, or None}, from the output of all_boxes()."""
    return {frame: b[0] if b else None for frame, b in boxes.items()}


def counts(truth, dets, clip_bin, conf=0.5, iou_min=0.5):
    """{(bin, class_id): [TP, FP, FN]}, one box per frame. `dets` comes from strongest_boxes()."""
    n = {(b, c): [0, 0, 0] for b in BINS for c in range(len(CLASSES))}
    for frame, gt in truth.items():
        b = clip_bin[clip_of(frame)]
        det = dets.get(frame)
        if det is not None and det[1] < conf:
            det = None
        hit = (det is not None and gt is not None and det[0] == gt[0]
               and iou(det[2], gt[1]) >= iou_min)
        if hit:
            n[(b, gt[0])][0] += 1
        else:
            if det is not None:
                n[(b, det[0])][1] += 1
            if gt is not None:
                n[(b, gt[0])][2] += 1
    return n


def counts_every_box(truth, boxes, clip_bin, conf=0.5, iou_min=0.5):
    """{(bin, class_id): [TP, FP, FN]}, every box counted. `boxes` comes from all_boxes()."""
    n = {(b, c): [0, 0, 0] for b in BINS for c in range(len(CLASSES))}
    for frame, gt in truth.items():
        b = clip_bin[clip_of(frame)]
        hit = False
        for c, s, box in boxes.get(frame, []):
            if s < conf:
                continue
            if gt is not None and c == gt[0] and iou(box, gt[1]) >= iou_min:
                hit = True
            else:
                n[(b, c)][1] += 1
        if gt is not None:
            n[(b, gt[0])][0 if hit else 2] += 1
    return n


def average_precision(truth, boxes, clip_bin, bin_, class_id, iou_min=0.5):
    """Area under the precision-recall curve of one class in one distance bin, every box counted.

    The mean over the 4 classes is the mAP of Svanstrom's Table 5 (journal version, 2022).
    """
    targets, ranked = 0, []
    for frame, gt in truth.items():
        if clip_bin[clip_of(frame)] != bin_:
            continue
        gt_box = gt[1] if gt is not None and gt[0] == class_id else None
        targets += gt_box is not None
        for c, s, box in boxes.get(frame, []):
            if c == class_id:
                hit = gt_box is not None and iou(box, gt_box) >= iou_min
                ranked.append((s, hit))
                if hit:
                    gt_box = None  # one hit per target
    ranked.sort(key=lambda r: -r[0])
    hits = area = 0
    for k, (_, hit) in enumerate(ranked, 1):
        if hit:
            hits += 1
            area += hits / k
    return area / targets if targets else 0.0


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
