"""Saves what happens in sessions/<date and time>/: events.csv, speed.csv and the pictures.

Every row is written at once, so nothing is lost when the laptop goes off. Git ignores the folder, because the
pictures come from the dataset.
"""
import csv
import datetime
import time
from pathlib import Path

import cv2

EVENTS = ["time", "video", "second", "event", "object", "class", "confidence", "picture"]
SPEED = ["time", "video", "frames", "skipped", "preprocess_ms", "inference_ms", "postprocess_ms",
         "all_ms", "fps", "processor"]


def now():
    return datetime.datetime.now().astimezone()


class Session:
    def __init__(self, folder):
        while True:
            self.folder = Path(folder) / now().strftime("%Y-%m-%d_%H-%M-%S")
            try:
                (self.folder / "pictures").mkdir(parents=True)
                break
            except FileExistsError:  # the program was started twice in the same second
                time.sleep(0.2)
        self.lines = []  # the same events in words, for the page
        # both files stay open, so Excel can show them meanwhile but cannot lock them
        self.files = {name: open(self.folder / name, "w", newline="", encoding="utf-8-sig")
                      for name in ("events.csv", "speed.csv")}
        self.row("events.csv", EVENTS)
        self.row("speed.csv", SPEED)

    def row(self, name, values):
        csv.writer(self.files[name]).writerow(values)
        self.files[name].flush()

    def event(self, event, text, video, second, thing=None, pictures=()):
        """One event. thing: (object number, class, confidence). pictures: the whole picture, then a close-up."""
        at, names = now(), []
        for image, kind in zip(pictures, ("", "_close")):
            names.append(f"{len(self.lines) + 1:04d}_{event}{kind}.jpg")
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            (self.folder / "pictures" / names[-1]).write_bytes(jpeg.tobytes())
        self.row("events.csv", [at.isoformat(timespec="milliseconds"), video, f"{second:.2f}", event,
                                *(thing or ("", "", "")), names[0] if names else ""])
        self.lines.append({"time": at.strftime("%H:%M:%S"), "event": event, "text": text, "pictures": names})

    def speed(self, video, frames, skipped, times, processor):
        """The mean times per frame in ms: preprocess, inference, postprocess, and everything together."""
        self.row("speed.csv", [now().isoformat(timespec="seconds"), video, frames, skipped,
                               *(f"{t:.1f}" for t in times), f"{1000 / times[-1]:.1f}", processor])
