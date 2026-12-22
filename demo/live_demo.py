"""Live demo of the IRDDS drone detector on thermal (infrared) video.

Plays infrared clips as if they came from a camera. Each frame goes through the YOLO model, and
ByteTrack links the boxes from frame to frame, so each object keeps one ID. The window shows each
box with its class, confidence and track ID, the frames per second, and the time of each step.

Run it from the repository folder with the virtual environment active (see demo/README.md):
    python demo/live_demo.py --source clips
    python demo/live_demo.py --source clips/IR_DRONE_128.mp4 --save videos/IR_DRONE_128.mp4 --no-show

Keys in the window: Space pauses, N goes to the next clip, Q or Esc quits.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from speed_test import cpu_name

NAMES = ["airplane", "bird", "drone", "helicopter"]
DRONE = 2
TEAL, VIOLET = (203, 199, 0), (219, 139, 147)  # BGR of #00c7cb (drones) and #938bdb (other classes)
BAR = (35, 25, 16)                               # BGR of #101923, the status bar
TRACKER = Path(__file__).with_name("bytetrack_irdds.yaml")
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}


def video_list(source):
    """A camera number, one video file, or every video in a folder, sorted by name."""
    if source.isdigit():
        return [int(source)]
    path = Path(source)
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.suffix.lower() in VIDEO_TYPES)
        if not files:
            raise SystemExit(f"No videos in {path}")
        return files
    if not path.exists():
        raise SystemExit(f"Not found: {path}")
    return [path]


def draw(result, zoom, fps, title, tracking, cpu):
    """The frame enlarged `zoom` times, with each box, its label and a status bar."""
    img = cv2.resize(result.orig_img, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    boxes = result.boxes
    if tracking and boxes.id is None:  # no active track: Ultralytics leaves the raw weak boxes here
        boxes = boxes[:0]
    ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
    for (x1, y1, x2, y2), c, conf, i in zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(),
                                            boxes.conf.tolist(), ids):
        colour = TEAL if c == DRONE else VIOLET
        p1, p2 = (round(x1 * zoom), round(y1 * zoom)), (round(x2 * zoom), round(y2 * zoom))
        cv2.rectangle(img, p1, p2, colour, 2)
        label = f"{NAMES[c]} {conf:.2f}" + (f" #{i}" if i is not None else "")
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = p1[1] - 6 if p1[1] - h - 10 > 24 else p2[1] + h + 8  # above the box, or below it near the top
        cv2.rectangle(img, (p1[0] - 1, y - h - 4), (p1[0] + w + 6, y + 4), colour, -1)
        cv2.putText(img, label, (p1[0] + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    s = result.speed
    status = (f"{title} | {fps:4.1f} FPS | preprocess {s['preprocess']:.1f} ms, "
              f"inference {s['inference']:.1f} ms, postprocess {s['postprocess']:.1f} ms | {cpu}")
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), BAR, -1)
    cv2.putText(img, status, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description="Live demo of the IRDDS drone detector on thermal video.")
    ap.add_argument("--model", default="weights/yolo11n_s2_final.onnx",
                    help="weights: .onnx (faster on a CPU) or .pt")
    ap.add_argument("--source", default="clips", help="a video file, a folder of videos, or a camera number")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="network input size for .pt weights (trained at 640); an .onnx file keeps its own")
    ap.add_argument("--no-track", action="store_true",
                    help="no tracking: boxes of each frame at confidence 0.5 or more, as in the evaluation")
    ap.add_argument("--zoom", type=int, default=3, help="show the 320x256 frames this many times larger")
    ap.add_argument("--save", help="also write the annotated video to this .mp4 file (one clip only)")
    ap.add_argument("--no-show", action="store_true", help="no window, for example to only save a video")
    args = ap.parse_args()

    sources = video_list(args.source)
    if args.save and len(sources) > 1:
        raise SystemExit("--save writes one clip: give one video as --source")
    track = not args.no_track
    # ByteTrack also needs the weak boxes (0.1 to 0.5) to keep tracks alive; new tracks need 0.5 (TRACKER)
    conf = 0.1 if track else 0.5
    model, cpu = YOLO(args.model, task="detect"), cpu_name()
    print(f"Model {args.model} | image size {args.imgsz} | tracking {'ByteTrack' if track else 'off'} | CPU {cpu}")

    totals, frames, work = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}, 0, 0.0
    writer, quit_all = None, False
    for src in sources:
        title = f"camera {src}" if isinstance(src, int) else src.stem
        capture = cv2.VideoCapture(src if isinstance(src, int) else str(src))
        src_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.release()
        options = dict(source=src if isinstance(src, int) else str(src), stream=True, imgsz=args.imgsz,
                       conf=conf, device="cpu", verbose=False)
        stream = model.track(tracker=str(TRACKER), **options) if track else model.predict(**options)
        fps, start = 0.0, time.perf_counter()
        for n, result in enumerate(stream):
            img = draw(result, args.zoom, fps, title, track, cpu)
            if args.save:
                if writer is None:
                    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                             (img.shape[1], img.shape[0]))
                writer.write(img)
            spent = time.perf_counter() - start  # reading, the model, tracking, drawing
            fps = 1 / spent if fps == 0 else 0.9 * fps + 0.1 / spent
            if n > 0:  # the first frame of a clip also opens the video and warms the model up
                for k in totals:
                    totals[k] += result.speed[k]
                work += spent
                frames += 1
            key = -1
            if not args.no_show:
                cv2.imshow("IRDDS live demo", img)
                wait = 1000 / src_fps - spent * 1000  # never play faster than the clip's own frame rate
                key = cv2.waitKey(max(1, int(wait))) & 0xFF
                if key == ord(" "):
                    while (key := cv2.waitKey(0) & 0xFF) not in (ord(" "), ord("n"), ord("q"), 27):
                        pass
            start = time.perf_counter()
            if key in (ord("q"), 27):
                quit_all = True
            if key in (ord("n"), ord("q"), 27):
                break
        stream.close()
        if quit_all:
            break
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    if frames:
        ms = {k: v / frames for k, v in totals.items()}
        print(f"{frames} frames | preprocess {ms['preprocess']:.1f} ms, inference {ms['inference']:.1f} ms, "
              f"postprocess {ms['postprocess']:.1f} ms | model {1000 / sum(ms.values()):.1f} FPS, "
              f"end to end (reading, model, tracking, drawing) {frames / work:.1f} FPS")


if __name__ == "__main__":
    main()
