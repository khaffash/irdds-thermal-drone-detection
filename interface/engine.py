"""The detector behind the page: plays a video, finds and follows the objects, and hands out one message per frame.

It runs in its own thread, so the web server (app.py) can answer the page while the model works. What the operator
clicks arrives as an order such as {"do": "pause"} in the queue `orders`.
"""
import json
import queue
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from objects import DRONE, LAST, NAMES, NEED, Objects

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "demo"))
from speed_test import cpu_name  # noqa: E402  (the same helper as in the demo)

TRACKER = ROOT / "demo" / "bytetrack_irdds.yaml"
TEAL, VIOLET = (203, 199, 0), (219, 139, 147)  # BGR of #00c7cb (drones) and #938bdb (other classes)
WORDS = {                                      # each event in the words of the log
    "alarm": "Drone alarm: object {0}, confidence {2}",
    "object": "Object {0}: {1}, confidence {2}",
    "left": "Object {0} left the picture",
    "confirmed": "Operator: object {0} is a drone",
    "false alarm": "Operator: object {0} is a false alarm",
    "withdrawn": "Operator: answer for object {0} withdrawn",
    "not answered": "Alarm not answered: object {0}"}
ANSWERS = {"drone": "confirmed", "false": "false alarm", "open": "withdrawn"}


class Video:
    """A video file or a camera, played in real time: frames whose time is already over are skipped."""

    def __init__(self, name, source, live):
        self.name, self.live, self.camera = name, live, isinstance(source, int)
        self.capture = cv2.VideoCapture(source)
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.frames = 0 if self.camera else int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.length = max(0, self.frames) / self.fps  # in seconds, 0 where nobody knows it (a camera)
        self.index, self.skipped = -1, 0  # the number of the frame on the screen, and how many were left out
        self.resume()

    @property
    def second(self):
        return max(0, self.index) / self.fps

    def resume(self):
        """Sets the clock so that the next frame is due now."""
        self.zero = time.perf_counter() - (self.index + 1) / self.fps

    def wait(self):
        """Seconds until the next frame is due."""
        return 0 if self.camera else max(0, self.zero + (self.index + 1) / self.fps - time.perf_counter())

    def read(self):
        """The frame that a camera would show now, or None at the end of the video."""
        due = int((time.perf_counter() - self.zero) * self.fps)
        if self.camera:
            self.index = max(self.index, due - 1)
        elif self.live:
            while self.index + 1 < due and self.capture.grab():
                self.index += 1
                self.skipped += 1
        elif self.index + 1 < due:
            self.resume()  # every frame is shown, so a slow computer plays the video slower
        ok, frame = self.capture.read()
        self.index += ok
        return frame if ok else None

    def jump(self, second):
        self.index = min(max(0, round(second * self.fps)), max(0, self.frames - 1)) - 1
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.index + 1)
        self.resume()


def draw(frame, things):
    """The frame, about 960 pixels wide, with the box, class, confidence and number of each object."""
    zoom = max(1, round(960 / frame.shape[1]))
    image = cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    for thing in things:
        x1, y1, x2, y2 = (round(v * zoom) for v in thing.box)
        colour = TEAL if thing.cls == DRONE else VIOLET
        label = f"{NAMES[thing.cls]} {thing.confidence:.2f} #{thing.number}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = y1 - 6 if y1 > h + 12 else y2 + h + 8
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
        cv2.rectangle(image, (x1 - 1, y - h - 4), (x1 + w + 6, y + 4), colour, -1)
        cv2.putText(image, label, (x1 + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def close_up(frame, box):
    """The object and what is around it, enlarged to 400 x 320 pixels."""
    height, width = frame.shape[:2]
    w = min(width, 1.25 * height, max(width / 7, 2.2 * (box[2] - box[0]), 2.75 * (box[3] - box[1])))
    h = w * 0.8
    x = min(max(0, (box[0] + box[2] - w) / 2), width - w)
    y = min(max(0, (box[1] + box[3] - h) / 2), height - h)
    part = frame[int(y):int(y + h), int(x):int(x + w)]
    return cv2.resize(part, (400, 320), interpolation=cv2.INTER_CUBIC)


class Engine(threading.Thread):
    def __init__(self, model, videos, session, live=True):
        super().__init__(daemon=True)
        self.model_file, self.videos, self.session, self.live = Path(model), list(videos), session, live
        self.orders = queue.Queue()
        self.send = lambda message: None    # set by app.py: hands a message to the open pages
        self.message = None                 # the newest message, for a page that opens later
        self.problem = ""                   # why nothing plays
        self.playing, self.start_at = True, 0.5
        self.video, self.number, self.run_number = None, -1, 0
        self.processor = cpu_name()

    # ---- the loop ----

    def run(self):
        try:
            self.load()
            self.open(0)
            while True:
                try:
                    order = self.orders.get(timeout=self.video.wait() if self.video and self.playing else None)
                except queue.Empty:
                    self.step()
                    continue
                if order["do"] == "stop":
                    return self.close()
                self.obey(order)
                self.publish()
        except Exception as error:  # say it on the page instead of showing a frozen picture
            self.problem = str(error)
            self.video = None
            self.publish()
            if not isinstance(error, FileNotFoundError):
                raise

    def load(self):
        if not self.model_file.exists():
            raise FileNotFoundError(f"{self.model_file} is missing. See interface/README.md, \"Set up once\"")
        from ultralytics import YOLO  # here, because it takes seconds and the window should open before
        self.model = YOLO(str(self.model_file), task="detect")
        for _ in range(3):            # the first frames are slow, so they are not taken from a video
            self.detect(np.zeros((256, 320, 3), np.uint8))

    def detect(self, frame):
        """The tracked boxes of a frame, with the settings of demo/live_demo.py: weak boxes (0.1 and more) only
        keep a track alive, a new track needs 0.5."""
        result = self.model.track(frame, persist=True, tracker=str(TRACKER), conf=0.1, imgsz=640, device="cpu",
                                  verbose=False)[0]
        boxes = result.boxes
        tracks = boxes.id.int().tolist() if boxes.id is not None else []  # no track: Ultralytics leaves raw boxes
        return list(zip(tracks, boxes.cls.int().tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())), result.speed

    def step(self):
        """One frame: read, detect, follow, tell, send."""
        began = time.perf_counter()
        frame = self.video.read()
        if frame is None:
            if self.frames == 0:
                self.refuse(self.number)
            return self.open(self.number + (self.frames > 0))  # the next one, after the last the first again
        self.frame = frame
        boxes, ms = self.detect(frame)
        for event, thing in self.objects.update(self.video.second, boxes, self.start_at):
            self.tell(event, thing)
        height, width = frame.shape[:2]
        small = frame if width <= 960 else cv2.resize(frame, (960, round(960 * height / width)))
        self.jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        self.frames += 1
        self.publish()
        self.recent.append((began, ms["preprocess"], ms["inference"], ms["postprocess"],
                            1000 * (time.perf_counter() - began)))
        if self.frames > 1:  # the first frame also opens the video, so it is left out, as in the demo
            self.sums = [a + b for a, b in zip(self.sums, self.recent[-1][1:])]

    # ---- videos ----

    def open(self, number):
        """Plays video `number`. A file that cannot be read is taken off the list."""
        self.close()
        self.video = None
        while self.videos and not self.video:
            number %= len(self.videos)
            video = Video(*self.videos[number], self.live)
            if video.capture.isOpened():
                self.video, self.number = video, number
            else:
                self.refuse(number)
        if not self.video:
            self.problem = "There is no video. Put one into the folder clips, or press Open video."
            return self.publish()
        self.problem, self.playing, self.jpeg = "", True, None
        self.run_number += 1
        self.marks, self.frames, self.sums, self.recent = [], 0, [0, 0, 0, 0], deque(maxlen=30)
        self.objects = Objects(video.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.model.predictor.trackers[0].reset()  # nothing from another video is mixed in
        self.session.event("video", f"Video: {video.name}", video.name, 0)

    def refuse(self, number):
        name, _ = self.videos.pop(number)
        self.session.event("problem", f"{name} is not a video that can be played", name, 0)

    def close(self):
        """Ends the video: open alarms are logged as not answered, and the mean times are saved."""
        if not self.video:
            return
        for thing in self.objects.unanswered():
            self.tell("not answered", thing)
        if self.frames > 30:
            means = [s / (self.frames - 1) for s in self.sums]
            self.session.speed(self.video.name, self.frames, self.video.skipped, means, self.processor)
        self.video.capture.release()

    # ---- the operator ----

    def obey(self, order):
        do = order["do"]
        if do == "add":
            self.videos.append((order["name"], order["path"]))
            if cv2.VideoCapture(order["path"]).isOpened():
                self.open(len(self.videos) - 1)
            else:
                self.refuse(-1)
        elif do == "start":
            self.start_at = min(max(0.5, float(order["value"])), 0.8)
        elif do == "open":
            self.open(int(order["number"]))
        elif not self.video or not self.frames:
            return  # nothing is on the screen yet
        elif do in ("play", "pause"):
            self.playing = do == "play"
            self.video.resume()
            self.recent.clear()
        elif do == "jump" and self.video.length:
            for thing in self.objects.unanswered():
                self.tell("not answered", thing)
            self.video.jump(float(order["second"]))
            self.objects.listed, self.objects.by_track = [], {}  # the tracker starts again: objects get new numbers
            self.model.predictor.trackers[0].reset()
            self.recent.clear()
            self.session.event("jump", f"Jump to {order['second']:.1f} s", self.video.name, order["second"])
            self.step()  # show the new place, also while paused
        elif do == "answer":
            thing = self.objects.answer(order["object"], order["value"])
            if thing:
                self.tell(ANSWERS[order["value"]], thing)
        elif do == "snapshot":
            here = [t for t in self.objects.listed if t.last == self.video.second]
            self.session.event("snapshot", f"Snapshot at {self.video.second:.1f} s", self.video.name,
                               self.video.second, pictures=[draw(self.frame, here)])

    def tell(self, event, thing):
        """Writes an event of an object into the log, an alarm with its pictures."""
        what = (thing.number, NAMES[thing.cls], f"{thing.confidence:.2f}")
        pictures = [draw(self.frame, [thing]), close_up(self.frame, thing.box)] if event == "alarm" else []
        self.session.event(event, WORDS[event].format(*what), self.video.name, self.video.second, what, pictures)
        if event == "alarm":
            self.marks.append(round(self.video.second, 2))

    # ---- the page ----

    def publish(self):
        """Sends one message: 4 bytes with the length of the text, the text (JSON), and the picture (JPEG).
        Picture and boxes travel together, so a box can never belong to another picture."""
        state, jpeg = {"problem": self.problem, "videos": len(self.videos), "log": len(self.session.lines)}, b""
        if self.video and self.jpeg:
            video, second, recent = self.video, self.video.second, self.recent
            fps = (len(recent) - 1) / (recent[-1][0] - recent[0][0]) if len(recent) > 9 else 0  # 0: not known yet
            ms = [round(sum(r[i] for r in recent) / len(recent), 1) for i in range(1, 5)] if recent else [0] * 4
            jpeg = self.jpeg
            state |= {"video": video.name, "number": self.number, "run": self.run_number,
                      "second": round(second, 3), "length": round(video.length, 3),
                      "size": [self.frame.shape[1], self.frame.shape[0]], "playing": self.playing,
                      "start": self.start_at, "fps": round(fps, 1), "ms": ms, "skipped": video.skipped,
                      "shown": self.frames, "marks": self.marks,
                      "objects": [t.state(second) for t in self.objects.listed],
                      "lanes": [[NAMES[t.cls], [[round(a, 2), round(b, 2)] for a, b in t.bars]]
                                for t in self.objects.all[-200:]] if video.length else []}
        text = json.dumps(state).encode()
        self.message = struct.pack("<I", len(text)) + text + jpeg
        self.send(self.message)

    def about(self):
        """What does not change from frame to frame."""
        return {"videos": [name for name, _ in self.videos], "model": self.model_file.name,
                "processor": self.processor, "need": NEED, "last": LAST, "folder": str(self.session.folder)}
