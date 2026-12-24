# Error analysis of the final model (issue #27)

The final model (EXP-11, `last.pt`) on the 54 test clips: 2,857 frames, of which 1,209 show a drone.
As in the F1 scores, each frame counts one box, the one with the highest confidence. A box counts from
confidence 0.5 and is right if its class is right and its IoU with the label is at least 0.5.
The numbers come from `src/score.py`, the pictures from `src/error_figures.py`. Svanström counts every box of
a frame (D-22); by his rule the drone found by a second box also counts, in 117 of the frames missed below.
The 67 frames "without a label" do show birds: our label reader lost them (D-23). With the full labels no
number about drones below changes. The errors on the second and the third test set are in `docs/experiments.md`
(EXP-12 and EXP-13).

## Confusion matrix

Frames by true class (rows) and class of the strongest box (columns), at confidence 0.5. The IoU does
not count here, so a "drone" box in a drone frame can still be in the wrong place.

| True class | airplane | bird | drone | helicopter | no box | Frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| airplane | **305** | 162 | 0 | 0 | 117 | 584 |
| bird | 72 | **215** | 49 | 51 | 181 | 568 |
| drone | 21 | 0 | **998** | 6 | 184 | 1,209 |
| helicopter | 23 | 0 | 45 | **236** | 125 | 429 |
| no label | 15 | 33 | 2 | 1 | 16 | 67 |

No airplane is called a drone. A bird is called a drone in 49 of 568 frames (8.6 %) and a helicopter in
45 of 429 (10.5 %), all in four clips: IR_BIRD_070, IR_BIRD_067, IR_HELICOPTER_054 and IR_HELICOPTER_055.

## False alarms

The model draws 1,094 drone boxes: 704 are right, 108 are on the drone but fail the IoU rule, and 282
have no drone under them (none in the frame, or IoU under 0.2).

![Ten false alarms](../../results/figures/errors/false_alarms.png)

| False alarm | Boxes | Clips | Likely cause |
| --- | ---: | --- | --- |
| Faint, still spot just above the clouds, while the real drone is elsewhere in the frame | 186 | IR_DRONE_138 to 140 and 151 to 156 | The spots never move: in 138 to 140 the box is always at (9, 165) px, in 151 to 153 and 155 at (145, 162) px. The only training clip of this field, IR_DRONE_142 (51 frames), shows the drone as the same kind of faint dot in the same dark strip. EXP-08, trained without clip 142, finds the real drone in 45 of 52 frames of clip 139, the final model in 2. |
| Bird called a drone | 51 | IR_BIRD_070, IR_BIRD_067 | The bird is one small bright streak with no visible wings. |
| Helicopter called a drone | 45 | IR_HELICOPTER_054, IR_HELICOPTER_055 | The outline is clear to a person. The 13 close helicopter clips in training come from a few recordings, and by eye none of them shows a helicopter like this one. |

The two bird clips each include one frame without a label.

## Missed drones

505 of the 1,209 drone frames have no right box: 184 have no box at all, 294 have a drone box that fails
the IoU rule and 27 have a box of another class.

![Ten missed drones](../../results/figures/errors/missed_drones.png)

| Missed drone | Frames | Clips | Likely cause |
| --- | ---: | --- | --- |
| Box on the drone, IoU 0.2 to 0.5 | 108 | 102 of them in IR_DRONE_128, 129, 130 and 137 | The labels in these clips are much bigger than the drone. In clip 129 the box fits the drone, but the median IoU with the label is 0.41, so all 54 frames fail. |
| Drone box on a still spot elsewhere | 186 | IR_DRONE_138 to 140 and 151 to 156 | See the false alarms: only the strongest box counts, so the spot hides the real drone. |
| No box, faint drone | 110 | mostly distant clips IR_DRONE_151 to 154 | In 217 drone frames the drone is less than 80 grey levels (of 255) brighter than the sky around it. The model draws no box in half of them and is right in 13 %. For brighter drones these shares are 7 % and 68 %. |
| Drone larger than any in training | 23 | IR_DRONE_157, from frame 156 on | The clip switches to a drone 58 to 113 px wide. No training drone is wider than 58 px. Only 3 of these 26 frames are right; with the small drone at the start of the clip, all 26 are. |

## The other classes

- **Airplane called a bird: 162 frames**, all in IR_AIRPLANE_056, 057, 073 and 074. The airplane is a round
  bright dot of about 10 px in a noisy sky, with no visible wings.
- **Bird called an airplane or a helicopter:** 50 frames of IR_BIRD_079 (airplane) and 51 of IR_BIRD_077
  (helicopter). Both show one small bright streak.
- **A target without a label:** IR_BIRD_071 and IR_BIRD_072 have 57 frames without a label. In 44 of them the
  model draws a box, and in each of the 44 a small bright target is visible in the box. The score counts them
  as false alarms. The mistake was in our labels, not in the model: these frames show one or two birds (D-23).
- **Too faint:** the helicopter of IR_HELICOPTER_049 is 18 grey levels brighter than the sky, and the model
  misses it in all 55 frames.

## What would help

- More places. The 152 drone clips show only 6 camera views (D-20). Of the 505 missed drone frames, 375 are in
  the 14 clips of the field, which training shows in one clip only.
- Time. A still spot and a moving drone look alike in one frame, but not over a second of video. The demo's
  tracker (ByteTrack) links boxes from frame to frame, but it does not drop boxes that never move.
- Bigger drones in training, for example with stronger scale augmentation.
- Tighter labels. About 100 of the 505 misses are correct finds with a loose label.
