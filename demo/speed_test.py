"""Speed of the detector on this computer's CPU, for results/speed.csv (issue #28).

Runs the model on every frame of one clip, after 10 warm-up frames, and reports the mean
preprocess, inference and postprocess times in ms, the frames per second they allow, and the CPU.
Each image size is timed `--runs` times; every run adds one row to results/speed.csv.

Run it from the repository folder with the virtual environment active (see demo/README.md):
    python demo/speed_test.py --source clips/IR_DRONE_128.mp4
    python demo/speed_test.py --model weights/yolo11n_s2_final_320.onnx --imgsz 320
"""
import argparse
import csv
import datetime
import platform
import statistics
from pathlib import Path

import cv2
import psutil

COLUMNS = ["date", "machine", "processor", "ram_gb", "power", "runtime", "model", "weights", "imgsz",
           "input_shape", "run", "preprocess_ms", "inference_ms", "postprocess_ms", "total_ms", "fps",
           "source", "notes"]


def cpu_name():
    """The processor's name, for example '13th Gen Intel(R) Core(TM) i3-1315U'."""
    if platform.system() == "Windows":
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown CPU"


def read_frames(path):
    """Every frame of a video, as BGR images."""
    capture, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise SystemExit(f"No frames read from {path}")
    return frames


def main():
    ap = argparse.ArgumentParser(description="Time the detector on this computer's CPU.")
    ap.add_argument("--model", default="weights/yolo11n_s2_final.onnx", help=".onnx or .pt weights")
    ap.add_argument("--imgsz", type=int, default=640, help="network input size for .pt weights; an .onnx file keeps its own")
    ap.add_argument("--arch", default="yolo11n", help="for the model column")
    ap.add_argument("--source", default="clips/IR_DRONE_128.mp4", help="the video to time")
    ap.add_argument("--runs", type=int, default=3, help="how many times to time the whole clip")
    ap.add_argument("--machine", default="laptop", help="for the machine column, e.g. laptop or school PC")
    ap.add_argument("--power", default="plugged in", help="for the power column, e.g. plugged in or battery")
    ap.add_argument("--notes", default="", help="anything else to keep with the rows")
    ap.add_argument("--csv", default="results/speed.csv", help="the table the rows are added to")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO, __version__ as ultralytics_version
    frames = read_frames(args.source)
    model = YOLO(args.model, task="detect")
    if args.model.endswith(".onnx"):
        import onnxruntime
        runtime = f"ONNX Runtime {onnxruntime.__version__} (Ultralytics {ultralytics_version})"
    else:
        runtime = f"PyTorch {torch.__version__} (Ultralytics {ultralytics_version})"
    for frame in frames[:10]:  # warm-up: the first frames are slower
        model.predict(frame, imgsz=args.imgsz, conf=0.1, device="cpu", verbose=False)
    shape = tuple(model.predictor.preprocess([frames[0]]).shape[2:])  # the letterboxed network input, h x w
    imgsz = max(model.predictor.imgsz)  # an .onnx file replaces --imgsz with the size it was exported at

    rows = []
    for run in range(1, args.runs + 1):
        times = {"preprocess": [], "inference": [], "postprocess": []}
        for frame in frames:
            speed = model.predict(frame, imgsz=imgsz, conf=0.1, device="cpu", verbose=False)[0].speed
            for k in times:
                times[k].append(speed[k])
        ms = {k: statistics.mean(v) for k, v in times.items()}
        total = sum(ms.values())
        rows.append({
            "date": datetime.date.today().isoformat(), "machine": args.machine,
            "processor": f"{cpu_name()} ({psutil.cpu_count(logical=False)} cores / {psutil.cpu_count()} threads)",
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "power": args.power, "runtime": runtime,
            "model": args.arch,
            "weights": Path(args.model).name, "imgsz": imgsz, "input_shape": f"{shape[0]}x{shape[1]}",
            "run": run, "preprocess_ms": round(ms["preprocess"], 1), "inference_ms": round(ms["inference"], 1),
            "postprocess_ms": round(ms["postprocess"], 1), "total_ms": round(total, 1),
            "fps": round(1000 / total, 1), "source": f"{Path(args.source).name} ({len(frames)} frames)",
            "notes": args.notes})
        r = rows[-1]
        print(f"run {run}: preprocess {r['preprocess_ms']} ms, inference {r['inference_ms']} ms, "
              f"postprocess {r['postprocess_ms']} ms, total {r['total_ms']} ms = {r['fps']} FPS")

    out = Path(args.csv)
    new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows added to {out} | {rows[0]['processor']}, {rows[0]['ram_gb']} GB RAM | {runtime}")


if __name__ == "__main__":
    main()
