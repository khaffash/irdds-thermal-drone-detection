# Drone monitor

The monitor is a screen for an operator. It plays thermal video, draws a box around every object it finds, and rings
an alarm when an object is a drone. The operator answers each alarm with "Confirm drone" or "False alarm". It uses the
model, the tracker and the settings of [`demo/live_demo.py`](../demo/live_demo.py) and finds the same boxes.

<p align="center">
  <img src="../docs/assets/monitor.png" width="100%" alt="The monitor during an alarm. On the left a thermal video with a box around a drone, on the right the alarm with the buttons Confirm drone and False alarm, a close-up of the drone, and the event log.">
</p>

## Start it

Double-click `start_interface.bat` in the folder of the repository. The monitor opens in a window of its own and plays
the videos in `clips\`, one after the other. To stop it, close the window.

The first start installs three packages (`requirements-interface.txt`) and the small ones they need into `.venv`, about
4 MB together, which needs the internet. After that, the monitor works without internet.

### Set up once

The monitor needs the same `.venv`, model and clips as the demo. If the demo runs on this computer, everything is
there. If not, follow "Set up once" in [`demo/README.md`](../demo/README.md).

## What you see

| On the screen | What it means |
| --- | --- |
| "Drone alarm" with a flashing red triangle | An object was called a drone in 8 of its last 15 frames. It waits for your answer. |
| Teal box, violet box | A drone, and any other class. The label shows the class, the confidence and the number of the object. |
| Thin line behind a box | The way the object came. |
| Small squares on the card of an object | Its last 15 frames: teal = called a drone, violet = another class, empty = not found. |
| Bar under the video | When each object was found, with a red triangle at each alarm. Click on it to jump. |
| Event log | What happened, with a picture of each alarm. Click on a picture to make it larger. |
| "Detector", top right | The frames per second. Click on it for the times in ms, the model and the processor. |

Keys: **Space** pauses, **N** plays the next video, **C** confirms the drone, **X** marks a false alarm, **S** saves a
snapshot. The screen of the laptop does not go dark while the monitor is visible.

"Open video" plays a video of your own. In "Settings" you can turn on an alarm sound, hide the trails, and ask for more
confidence before a new object starts: from 0.50, the value of the evaluation, up to 0.80.

The class and the confidence do not jump from frame to frame, because they come from the last 15 frames: the class
that the object got most often, and the mean confidence.

## When does the alarm ring?

1. The model finds the boxes of each frame, and ByteTrack gives the boxes of one object the same number.
2. An object rings when it was called a drone in at least 8 of its last 15 frames. A frame in which it was not found
   counts as "no".
3. It rings once and waits for the answer. "Undo" takes the answer back. An alarm that nobody answered is saved as
   "not answered".
4. An object that gets lost keeps its number and its answer if it comes back within 1 second and less than 1/8 of the
   picture width away.

The rule was chosen on the 54 validation clips and then checked once on the 54 clips of the first test set (D-26):

| Clips | Drone clips that ring | Other clips that ring wrongly | Half of the drones ring within | The slowest |
| --- | --- | --- | --- | --- |
| Validation, model of EXP-08 | 23 of 23 | 4 of 31 | 0.23 s | 5.13 s |
| First test set, final model | 23 of 23 | 4 of 31 | 0.23 s | 5.03 s |

Every clip is in [`results/alarm_val.csv`](../results/alarm_val.csv) and
[`results/alarm_test.csv`](../results/alarm_test.csv). What these numbers do not show:

- **The place.** A clip counts if any object in it rings. Nobody checked where the box was.
- **New places.** These clips share recordings with the training clips (D-25), so expect worse results elsewhere.
- **A cure for wrong alarms.** In 5 of the 8 clips that ring wrongly, the model calls the object a drone in 86 % to
  100 % of its frames. No rule can repair that. This is why a person answers each alarm.

## Speed

A video plays in real time, as if it came from a camera. If the computer is slower than the video, the monitor skips
frames, so the picture is never late. The target is at least 10 frames per second on the laptop. The 23 FPS in the
picture above are from the cloud computer on which the picture was made, not from the laptop. On battery, Windows can
make a laptop slower, so plug it in for a demonstration.

## What it saves

Each start makes a folder `sessions\<date and time>\`. Git ignores it, and you can delete it at any time.

| File | Content |
| --- | --- |
| `events.csv` | Every alarm, answer, new object, jump and snapshot, with the time and the second of the video |
| `speed.csv` | For each video: frames shown and skipped, the mean preprocess, inference and postprocess times in ms, the time for everything together, the frames per second this allows, and the processor |
| `pictures\` | The whole picture and a close-up for each alarm, and the snapshots |

## How it works

```
video or camera -> model and tracker -> alarm rule -> message with picture and boxes -> page
                   engine.py            objects.py    app.py                            page/
```

| File | Task |
| --- | --- |
| `objects.py` | The rules: which boxes are one object, its class and confidence, and when it rings |
| `engine.py` | Plays the video, runs the model and the tracker, and obeys the operator |
| `session.py` | Writes the log and the pictures |
| `app.py` | A small web server and the window. It listens only on this computer (127.0.0.1), so no other computer can open the page. |
| `page/` | The page in the window: `index.html`, `app.css`, `app.js`, and the Mechatron design system |
| `test_interface.py` | Tests of the rules, the numbers and the log: `python interface\test_interface.py` |
| `check_alarm.py` | Plays whole clips and lists where the alarm rings (the table above) |

The detector and the page are two parts on purpose. The detector never waits for the page, and picture and boxes travel
in one message, so a box can never sit on the wrong picture.

## Options

In PowerShell, in the folder of the repository:

| Command | What it does |
| --- | --- |
| `.\start_interface.bat --source 0` | A camera instead of videos |
| `.\start_interface.bat --source D:\my_videos` | Another folder, or one video |
| `.\start_interface.bat --every-frame` | Skips no frame. A slow computer then plays the video in slow motion. |
| `.\start_interface.bat --model weights\yolo11n_s2_final.pt` | PyTorch weights instead of ONNX (slower on a CPU) |

If the monitor does not start on the day it matters, the demo needs none of this: `python demo\live_demo.py`.
