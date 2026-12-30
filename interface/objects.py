"""Follows the objects of one video and decides when the drone alarm rings.

ByteTrack gives every box a track number. Here the boxes of one number become one object, with a class and
a confidence that do not flicker, a trail, and an alarm that waits for the operator's answer.
This file knows nothing about videos, models or windows, so its rules can be tested alone (test_interface.py).
"""
from collections import deque
from math import dist

NAMES = ["airplane", "bird", "drone", "helicopter"]
DRONE = 2
NEED, LAST = 8, 15  # the alarm rule (decision D-26): called a drone in at least 8 of its last 15 frames
KEEP = 1.0          # seconds that an object stays listed after it left the picture
NEAR = 1 / 8        # a new track this close to a lost object (in picture widths) is the same object


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class Object:
    """One flying object, from its first frame to its last. Times are seconds of the video."""

    def __init__(self, number, second):
        self.number, self.first, self.last = number, second, second
        self.frames = 0                        # in how many frames it was found
        self.votes = deque(maxlen=LAST)        # its class in each of the last frames, None where it was not found
        self.confidences = deque(maxlen=LAST)
        self.trail = deque(maxlen=45)          # the centres of its last boxes
        self.bars = []                         # [from, to] of each stretch in which it was found, for the timeline
        self.alarm = None                      # None, "open", "drone" (confirmed) or "false" (a false alarm)
        self.left = False                      # it left the picture more than KEEP seconds ago

    def found(self, second, cls, confidence, box):
        """The object was found in this frame."""
        if self.bars and second - self.bars[-1][1] < 0.2:
            self.bars[-1][1] = second
        else:
            self.bars.append([second, second])
        self.last, self.box, self.left = second, box, False
        self.frames += 1
        self.votes.append(cls)
        self.confidences.append(confidence)
        self.trail.append(centre(box))
        votes = [v for v in self.votes if v is not None]
        self.cls = max(sorted(set(votes)), key=votes.count)                 # the class it got most often
        self.confidence = sum(self.confidences) / len(self.confidences)     # the mean of the same frames

    def state(self, second):
        """What the page needs to draw it."""
        return {"number": self.number, "name": NAMES[self.cls], "confidence": round(self.confidence, 2),
                "box": [round(v, 1) for v in self.box], "trail": [[round(x, 1), round(y, 1)] for x, y in self.trail],
                "here": self.last == second, "seen": round(second - self.first, 2), "gone": round(second - self.last, 2),
                "votes": ["" if v is None else NAMES[v] for v in self.votes], "drone": self.votes.count(DRONE),
                "sure": self.frames >= NEED, "alarm": self.alarm}


class Objects:
    """All objects of one video. update() takes the boxes of each frame."""

    def __init__(self, width):
        self.near = NEAR * width
        self.listed = []    # in the picture now, just gone, or gone with an open alarm
        self.all = []       # every object of this video, for the timeline
        self.by_track = {}  # track number -> object

    def update(self, second, boxes, start=0.5):
        """boxes: (track number, class, confidence, (x1, y1, x2, y2)) of one frame. An object starts only from a
        box with confidence `start` or more. Returns what is new, as (event, object)."""
        news = []
        busy = {self.by_track.get(track) for track, *_ in boxes}  # objects that have a box in this frame
        for track, cls, confidence, box in boxes:
            thing = self.by_track.get(track)
            if thing is None:
                if confidence < start:
                    continue
                away = {o: dist(o.trail[-1], centre(box)) for o in self.listed
                        if o not in busy and second - o.last <= KEEP}
                thing = min(away, key=away.get, default=None)
                if thing is None or away[thing] >= self.near:
                    thing = Object(len(self.all) + 1, second)
                    self.all.append(thing)
                busy.add(thing)
                self.by_track = {t: o for t, o in self.by_track.items() if o is not thing} | {track: thing}
            if thing not in self.listed:
                self.listed.append(thing)
            thing.found(second, cls, confidence, box)
        for thing in self.listed:
            here = thing.last == second
            if not here:
                thing.votes.append(None)
            if here and thing.frames == NEED and thing.cls != DRONE:
                news.append(("object", thing))
            if thing.alarm is None and thing.votes.count(DRONE) >= NEED:
                thing.alarm = "open"
                news.append(("alarm", thing))
            if not thing.left and second - thing.last > KEEP:
                thing.left = True
                if thing.frames >= NEED:
                    news.append(("left", thing))
        self.listed = [o for o in self.listed if not o.left or o.alarm == "open"]
        return news

    def answer(self, number, value):
        """The operator's answer to an alarm: "drone", "false", or "open" to take it back. Returns the object."""
        for thing in self.listed:
            if thing.number == number and thing.alarm and thing.alarm != value and value in ("drone", "false", "open"):
                thing.alarm = value
                return thing

    def unanswered(self):
        return [o for o in self.listed if o.alarm == "open"]
