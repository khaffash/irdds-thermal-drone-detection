# Dataset notes: Halmstad drone-detection dataset, thermal IR subset

Written on 5 December 2026 from the run of `notebooks/01_data_preparation.ipynb` (issue #8). The label
facts were corrected on 22 December 2026 (D-23).

## Source

- Svanström, Alonso-Fernandez and Englund (2021), *A dataset for multi-sensor drone detection*, Data in Brief.
- GitHub: <https://github.com/DroneDetectionThesis/Drone-detection-dataset> (free to use).
- The full dataset has 365 IR videos, 285 visible videos and 90 audio clips. This project uses only the 365 IR videos (66 MB), downloaded with a sparse `git clone` of `Data/Video_IR`.

## From video to frames to boxes

| Item | What it is |
| --- | --- |
| Video | `IR_<CLASS>_<NNN>.mp4`, for example `IR_DRONE_001.mp4`. 320 × 256 pixels, 30 fps, about 300 frames (10 seconds) |
| Label file | `IR_<CLASS>_<NNN>_LABELS.mat`, one per video: a MATLAB `groundTruth` object made with the MATLAB Video Labeler |
| Label row | One row per video frame, in all 365 files: a time stamp and one table of boxes for each class (airplane, bird, drone, helicopter). 4 of the 114,095 frames have no target; 4,598 have two or more, up to 7 birds |
| Box | `(x, y, w, h)` in pixels: left edge, top edge, width, height |
| Reading labels in Python | `read_labels()` in notebook 01, on top of the file walker of `mcos-decoder` 0.1.0. The package's own `load_groundtruth()` loses every frame with more than one target (D-23) |
| Pixel origin | MATLAB counts pixels from 1, Python from 0, so every box is shifted by −0.5 pixel when converted |

Example: `IR_DRONE_001.mp4` has 301 frames and 301 labels. The first box is (26.8, 118.3, 28.6, 15.3): a drone 27 px from the left edge, 118 px from the top, 29 × 15 px in size.

## How each clip is tagged

`Data/Video_dataset_description.xlsx` has one row per video. Note that the column name `DISTANCE  BIN` contains two spaces.

| Column | Meaning | Used for |
| --- | --- | --- |
| SENSOR | `IR` (thermal, 365 clips) or `V` (visible, 285 clips) | Keep IR only |
| CLASS | AIRPLANE, BIRD, DRONE or HELICOPTER | The YOLO class |
| NUMBER | Clip number: 1 is `IR_<CLASS>_001` | File name and split order |
| DISTANCE BIN | CLOSE, MEDIUM or DISTANT | Split and F1 per distance |
| INTER BIN NUMBER | Count of the clip within its class and bin | Not used |
| DRONE TYPE / INTERNET SOURCE | Drone clips: the model (F450, Phantom 4 Pro or Hubsan H107D+). 49 other clips: the YouTube channel they come from | Not used |

The papers say that 11 airplane and 38 helicopter clips come from the YouTube channel "Virtual Airfield operated by SK678387". In this file all 49 are visible-light clips (V_AIRPLANE 038 to 048 and V_HELICOPTER 019 to 056), so none of the IR clips used here comes from YouTube.

The distance bins follow the Detect, Recognize, Identify (DRI) requirements built on the Johnson criteria (Svanström et al. 2020, ICPR, Section IV). They are set by the target's width in the 320 × 256 IR image:

| Bin | Target width | What an operator can do |
| --- | --- | --- |
| Close | more than 15 px | Identify the model |
| Medium | 5 to 15 px | Recognise it as a drone |
| Distant | less than 5 px | Detect that something is there |

## Why birds, airplanes and helicopters are included

In a thermal image they look like drones: small warm objects against the sky. Labelling them as their own classes teaches the model to tell them apart from drones, which cuts false alarms.

## Clips per class and distance bin

All 365 IR clips:

| Class | Close | Medium | Distant | Total |
| --- | ---: | ---: | ---: | ---: |
| Airplane | 9 | 25 | 40 | 74 |
| Bird | 10 | 23 | 46 | 79 |
| Drone | 24 | 94 | 39 | 157 |
| Helicopter | 15 | 20 | 20 | 55 |
| **Total** | **58** | **162** | **145** | **365** |

## Excluded clips

Seven clips show two birds or two drones in every frame. Our first label reader found no boxes in them, so they were left out (decision D-08). They stay out, so that the split does not change:

`IR_BIRD_007`, `IR_BIRD_038`, `IR_DRONE_143`, `IR_DRONE_144`, `IR_DRONE_145`, `IR_DRONE_146`, `IR_DRONE_147`

That leaves **358 usable clips**: airplane 74, bird 77, drone 152, helicopter 55.

18 of the 358 clips have frames with several targets: 15 bird clips, and the drone clips 096, 101 and 104, where a bird flies past the drone.

## Split

Whole clips are split 70 / 15 / 15 inside each (class, distance bin) group (decision D-03). The clip lists are in `configs/splits/`.

| Set | Clips |
| --- | ---: |
| Train | 250 |
| Validation | 54 |
| Test | 54 |
| **Total** | **358** |

## Recordings

The clips are pieces of longer recordings, and the dataset does not say which ones belong together. Each video file stores the time of the recording it was cut from ("Media created" in the file properties in Windows). For 323 of the 358 usable clips this gives 50 recordings. The authors edited the other 35, so these store the time of the edit, and 26 of them are glued from several pieces.

`src/recordings.py` finds the recording of each piece, and `configs/splits/parts.csv` lists them. Clips of one recording are often in different sets: at least 35 of the 54 test clips share a recording with a training or validation clip, and at least 48 of the 60 clips in the second test set with a training clip. In the split of EXP-13 no recording is in both sets (D-25).

## Frames

Up to EXP-07, every 6th frame was kept in all clips (30 fps down to 5 fps, decision D-09): **18,811 frames** (13,104 train, 2,850 val, 2,857 test), of which 18,381 have a box and 430 have an empty label file (labels from before D-23). That dataset is about 395 MB zipped.

From EXP-08 on (D-15), the training clips keep every 2nd frame (15 fps) and the validation and test clips still keep every 6th:

| Split | Frame stride | Frames | Boxes | Frames without a target | Empty label files before D-23 |
|---|---|---|---|---|---|
| train | 2 | 39,050 | 40,227 | 2 | 807 |
| val | 6 | 2,850 | 2,938 | 0 | 60 |
| test | 6 | 2,857 | 2,913 | 0 | 67 |
| all | | 44,757 | 46,078 | 2 | 934 |

The second test set (EXP-12, D-22) has 60 clips: 3,150 frames with 3,353 boxes, and 38,159 training frames with 38,896 boxes; the validation clips are the same. Set `SECOND_TEST = True` in notebook 01 to make it. EXP-01 to EXP-12 trained on the label files from before D-23.

The third test set (EXP-13, D-25) has 84 clips, 5 of them only in part: 4,207 frames with 4,233 boxes. Its training set has 266 clips, 7 of them only in part: 35,963 frames with 37,147 boxes, with the corrected labels. `notebooks/06_new_split.ipynb` makes the training frames and `notebooks/07_score_new_split.ipynb` the test frames.

The val and test frames are the same files as before, and the stride-6 training frames are exactly the stride-2 frames whose frame number is a multiple of 6 (13,104 of the 39,050), so no frame changed split. The zip is about 895 MB. Both versions are kept as outputs of the Kaggle notebook, not in this repository. The counts come from runs of `notebooks/01_data_preparation.ipynb` in the Claude session (19 December 2026, and 22 December 2026 for the boxes).

`results/figures/label_check.png` (from the Kaggle run) shows 20 random training frames with their converted boxes. Every box sits on its target.

## Extra data tried: Anti-UAV infrared videos (EXP-09, not kept)

The infrared videos of the Anti-UAV benchmark were added to the training set in EXP-09 and dropped afterwards (D-17), so the final model does not use them.

- **Source:** [Anti-UAV paper](https://arxiv.org/abs/2101.08466) (318 RGB-infrared video pairs, released for academic research); [GitHub](https://github.com/ucas-vg/Anti-UAV). Used through the Kaggle copy `huseyincavus/anti-uav-rgbt-300`: 318 infrared videos in the benchmark's train, val and test folders (160, 67 and 91), each with `infrared.mp4` and `infrared.json` (per frame `exist` and `gt_rect` = [x, y, w, h]).
- **Videos:** 640×512 at 20 fps (first video, 1,000 frames; the paper says 25 fps), with on-screen text, filmed in mid-wave infrared; the Halmstad IR camera is long-wave, 320×256 ([cross-dataset comparison](https://arxiv.org/abs/2611.16724), Table 1).
- **Conversion** (`notebooks/04_anti_uav_data.ipynb`, Kaggle CPU): every 50th infrared frame (one every 2.5 s), shrunk to 320×256 with `cv2.INTER_AREA`; each drone box becomes class 2 (drone); frames with the drone out of view stay as empty background frames; frames with the drone in view but no usable box are skipped. The ucas-vg repository notes that sequence `20190925_130434_1_2` starts at frame 16, so its earlier frames are skipped. All 318 videos go to the training split only; val and test stay Halmstad.
- **Result:** 5,972 frames: 5,899 with a drone, 73 background, 5 skipped. Drone box width at 320×256: median 24 px; 5,123 boxes wider than 15 px, 772 from 5 to 15 px, 4 under 5 px. So the videos add mostly large drones and new backgrounds (buildings, clouds), and almost no small, distant drones. Zip 95 MB.
- **Label check:** 20 random frames with their boxes; every box sits where the label says. In one of them (`20190925_133630_1_6`, frame 200) the drone is not visible at 320×256 against a warm roof.
