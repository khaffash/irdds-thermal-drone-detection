"""Tests of the alarm rule, the object numbers and the log. They need no model and no video:
    python interface/test_interface.py
"""
import csv
import tempfile
import unittest

import numpy as np

from objects import Objects
from session import Session


def play(objects, frames, first=0, track=1, x=100, confidence=0.7, start=0.5):
    """Feeds one frame per letter: d = called a drone, b = called a bird, . = not found.
    Returns [(frame number, event), ...]."""
    news = []
    for n, letter in enumerate(frames, first):
        boxes = [] if letter == "." else [(track, "abdh".index(letter), confidence, (x - 10, 90, x + 10, 110))]
        news += [(n, event) for event, _ in objects.update(n / 30, boxes, start)]
    return news


class Alarm(unittest.TestCase):
    def setUp(self):
        self.objects = Objects(width=320)

    def test_rings_once_in_the_eighth_drone_frame(self):
        self.assertEqual(play(self.objects, "d" * 40), [(7, "alarm")])

    def test_seven_of_fifteen_frames_are_not_enough(self):
        self.assertEqual(play(self.objects, "dddddddbbbbbbbb" * 4), [])

    def test_frames_without_the_object_count_against_it(self):
        self.assertEqual(play(self.objects, "d.." * 20), [])  # 5 of 15

    def test_a_bird_does_not_ring(self):
        self.assertEqual(play(self.objects, "b" * 40), [(7, "object")])

    def test_an_open_alarm_waits_for_the_answer(self):
        news = play(self.objects, "d" * 20 + "." * 60)  # the object is gone for 2 seconds
        self.assertEqual(news, [(7, "alarm"), (50, "left")])
        self.assertEqual([o.number for o in self.objects.unanswered()], [1])
        self.objects.answer(1, "false")
        play(self.objects, ".", first=80)
        self.assertEqual(self.objects.listed, [])

    def test_an_answer_can_be_taken_back(self):
        play(self.objects, "d" * 8)
        for value in ("drone", "open", "false"):
            self.objects.answer(1, value)
            self.assertEqual(self.objects.listed[0].alarm, value)

    def test_without_an_alarm_there_is_nothing_to_answer(self):
        play(self.objects, "b" * 8)
        self.assertIsNone(self.objects.answer(1, "drone"))


class Numbers(unittest.TestCase):
    def setUp(self):
        self.objects = Objects(width=320)
        play(self.objects, "d" * 20)
        self.objects.answer(1, "false")

    def test_a_lost_object_keeps_its_number_and_its_answer(self):
        """ByteTrack gives it a new track number after 0.5 seconds, 20 pixels further."""
        self.assertEqual(play(self.objects, "." * 15 + "d" * 20, first=20, track=2, x=120), [])
        self.assertEqual([(o.number, o.alarm) for o in self.objects.listed], [(1, "false")])

    def test_far_away_it_is_a_new_object(self):
        self.assertEqual(play(self.objects, "." * 15 + "d" * 8, first=20, track=2, x=150), [(42, "alarm")])

    def test_later_than_a_second_it_is_a_new_object(self):
        news = play(self.objects, "." * 40 + "d" * 8, first=20, track=2)
        self.assertEqual(news, [(50, "left"), (67, "alarm")])

    def test_two_objects_at_the_same_time_stay_two(self):
        box = {track: (track, 2, 0.7, (x, 90, x + 20, 110)) for track, x in ((1, 90), (2, 100))}
        self.objects.update(20 / 30, [box[1], box[2]])
        self.assertEqual([o.number for o in self.objects.listed], [1, 2])

    def test_a_weak_box_keeps_an_object_but_starts_none(self):
        play(self.objects, "d" * 5, first=20, confidence=0.2)
        play(self.objects, "d" * 5, first=25, track=2, x=300, confidence=0.4)
        self.assertEqual([o.frames for o in self.objects.all], [25])

    def test_a_higher_start_value_starts_fewer_objects(self):
        play(self.objects, "d" * 5, first=20, track=2, x=300, start=0.8)
        self.assertEqual(len(self.objects.all), 1)


class Log(unittest.TestCase):
    def test_events_pictures_and_two_starts_in_one_second(self):
        with tempfile.TemporaryDirectory() as folder:
            session, second = Session(folder), Session(folder)
            self.assertNotEqual(session.folder, second.folder)
            picture = np.zeros((256, 320, 3), np.uint8)
            session.event("video", "Video: IR_DRONE_128", "IR_DRONE_128", 0)
            session.event("alarm", "Drone alarm", "IR_DRONE_128", 0.233, (1, "drone", "0.71"), [picture, picture])
            with open(session.folder / "events.csv", encoding="utf-8-sig", newline="") as file:
                video, alarm = csv.DictReader(file)
            self.assertEqual((video["event"], video["object"]), ("video", ""))
            self.assertEqual([alarm[k] for k in ("video", "second", "event", "object", "class", "confidence")],
                             ["IR_DRONE_128", "0.23", "alarm", "1", "drone", "0.71"])
            self.assertTrue((session.folder / "pictures" / alarm["picture"]).exists())
            self.assertEqual(len(session.lines[1]["pictures"]), 2)
            for file in [*session.files.values(), *second.files.values()]:
                file.close()


if __name__ == "__main__":
    unittest.main()
