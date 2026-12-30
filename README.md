<p align="center">
  <img src="docs/assets/hero.png" width="100%" alt="IRDDS, real-time drone detection in thermal video. Six thermal frames in three columns, close, medium and distant, over a tree line and over a field with clouds; in each, the model has drawn a box labelled drone with its confidence.">
</p>

<p align="center">
  <a href="requirements.txt"><img alt="Python 3.13" src="https://img.shields.io/badge/Python-3.13-2b659b?logo=python&logoColor=white&labelColor=172635"></a>
  <a href="https://docs.ultralytics.com/"><img alt="Ultralytics 8.4.227" src="https://img.shields.io/badge/Ultralytics-8.4.227-2b659b?logo=ultralytics&logoColor=white&labelColor=172635"></a>
  <a href="notebooks/"><img alt="Trained on a Kaggle T4 GPU" src="https://img.shields.io/badge/Kaggle-T4%20GPU-2b659b?logo=kaggle&logoColor=white&labelColor=172635"></a>
  <a href="https://claude.com/claude-code"><img alt="Built with Claude" src="https://img.shields.io/badge/Built%20with-Claude-2b659b?logo=claude&logoColor=white&labelColor=172635"></a>
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/License-MIT-2b659b?labelColor=172635"></a>
</p>

Senior design project (MCHT497). A YOLO model finds drones in thermal (infrared) video and tells them
apart from birds, airplanes and helicopters. It is trained on the infrared videos of the Halmstad
drone-detection dataset and compared with the YOLOv2 detector of Svanström et al. (ICPR 2020).
The project is software only: training runs in Kaggle notebooks, and the demo runs on a laptop.
The trained models and recordings of the demo are in the
[v1.0 release](https://github.com/khaffash/irdds-thermal-drone-detection/releases/tag/v1.0).

<p align="center">
  <img src="docs/assets/demo.gif" width="642" alt="Thermal video of a drone in the sky above a tree line; YOLO11n with ByteTrack draws a box labelled drone with its confidence and track ID on every frame, and a zoom panel shows the drone 3 times larger.">
  <br>
  <sub>The final model with ByteTrack on the first 6 seconds of test clip <code>IR_DRONE_130</code>, which it never saw in
  training. This is what the live demo shows: class, confidence and track ID on each box. The zoom panel shows the drone
  3 times larger. The model does well on this clip; its scores on all test clips are under <a href="#results">Results</a>.</sub>
</p>

## How it works

```mermaid
flowchart LR
    video["Thermal video<br/>320×256 px"] --> frame["Frames<br/>read with OpenCV"]
    frame --> model["YOLO11n<br/>4 classes"]
    model --> det["Detections<br/>box, class and<br/>confidence"]
    det --> track["ByteTrack<br/>one ID per object"]
    track --> view["Live view<br/>boxes, IDs, FPS"]
    classDef step fill:#1b2d3e,stroke:#000000,color:#ffffff
    classDef yolo fill:#00c7cb,stroke:#000000,color:#080c11
    class video,frame,det,track,view step
    class model yolo
```

Each frame of the thermal video goes through the detector on its own. The model draws a box around
each object it finds and labels it drone, bird, airplane or helicopter with a confidence score. All the
scores in this README are for these single-frame detections. The live demo then links the boxes from
frame to frame with ByteTrack, so each object keeps one ID. A new track needs a detection with
confidence 0.5 or more; weaker boxes, down to 0.1, only keep an existing track alive.

## Results

On test clips from recordings that the model never saw, YOLO11n does not beat Svanström's YOLOv2:

| Mean F1 | Test clips | Clips from a recording that is also in training | Drones | All classes |
| --- | --- | --- | --- | --- |
| YOLOv2 (Svanström) | his own 60, not listed in his papers | not known | 0.785 | 0.760 |
| **YOLO11n (EXP-13)**, main result | third test set, 84 clips | none | **0.755** | **0.527** |
| YOLO11n, final model (EXP-11) | first test set, 54 clips | at least 35 | 0.533 | 0.558 |
| YOLO11n (EXP-12) | second test set, 60 random clips | at least 48 | 0.862 | 0.785 |

F1 is the mean over the close, medium and distant bins, at confidence 0.5 and IoU 0.5, with every box counted
as in Svanström's papers (D-22, `src/metrics.py`). All three models use the same recipe, each on its own training
clips.

The dataset cuts its recordings into clips of about ten seconds. EXP-12 is above YOLOv2, but most of its test clips
come from recordings that it also trained on, so its scores are too high for new recordings. For EXP-13, every
recording is used for training or for the test, never for both (D-25). The second and the third test set share 19
clips. In these, EXP-12 found 91 % of the targets and EXP-13 45 %.

The first test set says more about new places: 14 of its 23 drone clips show a place that the training clips barely
show (D-20). Its errors and their causes are in [`docs/notes/error-analysis.md`](docs/notes/error-analysis.md).

The drone scores at each distance, from [`results/f1_per_distance.csv`](results/f1_per_distance.csv):

<p align="center">
  <img src="results/figures/f1_vs_yolov2.png" width="100%" alt="Bar chart of drone F1 at close, medium and distant range and their mean. YOLOv2: 0.897, 0.847, 0.611, mean 0.785. YOLO11n on 84 test clips from new recordings (EXP-13): 0.840, 0.732, 0.694, mean 0.755. YOLO11n on the first test set (EXP-11): 0.339, 0.863, 0.398, mean 0.533.">
</p>

In the new recordings, YOLO11n is ahead of YOLOv2 on distant drones and behind on close and medium ones. Most of the
drones it misses do have a drone box, but the box is too large to count. The score over all classes is lower,
because airplanes, birds and helicopters often get the wrong class or a confidence below 0.5. The third test does
not show how the model works in new places: all its 33 drone clips show one place that training shows too. The two
detectors were not tested on the same clips, because Svanström does not list his. All numbers are in
[`docs/experiments.md`](docs/experiments.md), under "Third test set".

The final model on one clip per class from the first test set:

<p align="center">
  <img src="results/figures/sample_detections.png" width="100%" alt="Four thermal test frames with YOLO11n detections: a drone, a bird, an airplane and a helicopter.">
</p>

The recipe was chosen on the validation set:

| Run | What changed | Val drone F1 | Val all-class F1 | Kept |
| --- | --- | --- | --- | --- |
| EXP-06 | YOLO11n, every 6th frame | 0.757 | 0.606 | base |
| EXP-08 | every 2nd training frame | 0.817 | 0.601 | yes (D-15) |
| EXP-09 | plus Anti-UAV infrared videos | 0.804 | 0.559 | no (D-17) |
| EXP-10 | YOLO11s instead of YOLO11n | 0.402 | 0.418 | no (D-18) |

These scores are from before the labels were corrected (D-23); with the full labels every choice stays the same.
EXP-11 repeats EXP-08 on the training and validation clips (D-19). Every run is in
[`docs/experiments.md`](docs/experiments.md), and every choice in [`docs/decisions.md`](docs/decisions.md).

## How it runs

The notebooks run on Kaggle, in this order:

1. `notebooks/01_data_preparation.ipynb` (CPU): downloads the infrared videos, splits them by clip and
   writes the frames and labels as `irdds_yolo_dataset.zip`. `SECOND_TEST = True` makes the split of EXP-12.
2. `notebooks/02_training.ipynb` (T4 GPU): trains one model and saves `<run>_run.zip`. The copy here is set
   for the final run (`FINAL = True`); set `FINAL = False` to train on the training clips only, and keep
   `EXTRA_DATA = False` (D-17).
3. `notebooks/03_evaluation.ipynb`: scored the three baselines on the first test set with the old counting rule,
   one box per frame (D-22). New scores come from `src/score.py`, which runs on a CPU.

`src/score.py` scored EXP-11, EXP-12 and EXP-13, and `src/error_figures.py` drew the errors of EXP-11.
`src/clip_draws.py` and `src/camera_views.py` read the boxes that `src/score.py` saves. They give the 95 % ranges and
the drone scores per camera view.

`notebooks/04_anti_uav_data.ipynb` made the extra Anti-UAV frames for EXP-09; they are not used.

`notebooks/06_new_split.ipynb` (T4 GPU) works without the others. It downloads the videos, splits them by whole
recordings and trains EXP-13. No recording is in both training and test (D-25). `src/recordings.py` found the
recordings and made this split, and `configs/splits/parts.csv` lists it. `notebooks/07_score_new_split.ipynb` (CPU,
about 8 minutes) takes the zip of notebook 06 and calculates the scores of EXP-13 again. There is no notebook 05: its
plan was replaced (D-24).

Settings are in `configs/`, and the package versions are pinned in `requirements.txt`.

The live demo runs on a laptop CPU, on test clips the model never saw: see [`demo/README.md`](demo/README.md).
On an Intel Core i3-1315U laptop without a GPU it runs at 21.2 frames per second with reading, tracking and drawing.
The time to show the window is not included; the target was at least 10. The model alone takes 40.8 ms per frame at image size 640 with ONNX Runtime:
3.4 ms preprocess, 36.4 ms inference and 1.1 ms postprocess ([`docs/notes/compute.md`](docs/notes/compute.md)).

The drone monitor is the same detector with a screen for an operator. It rings when an object is called a drone in at
least 8 of its last 15 frames, and the operator confirms the drone or marks a false alarm. Double-click
`start_interface.bat` to start it: see [`interface/README.md`](interface/README.md).

## Repository layout

```
configs/    dataset, split and training settings (clip lists in configs/splits/)
notebooks/  the Kaggle notebooks, numbered in run order
src/        scores per distance bin (score.py, metrics.py), error pictures (error_figures.py), the split by
            whole recordings (recordings.py), 5,000 draws of the test clips (clip_draws.py) and the scores per
            camera view (camera_views.py)
results/    score tables (CSV), figures, and one folder per training run
docs/       experiments, decisions, dataset and compute notes, literature notes, README images
demo/       the live demo (detection and tracking) and the CPU speed test
interface/  the drone monitor: a screen for an operator, with an alarm and a log
```

## Data

The infrared videos come from the Halmstad drone-detection dataset
(Svanström et al., Data in Brief, 2021):
[github.com/DroneDetectionThesis/Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset).
The videos, zip files and model weights are not stored in this repository, and the only frames in it are those
in the images of this README, in the picture of the monitor and in `results/figures/`. The banner shows six frames of the first test set,
which the final model never trained on: clips `IR_DRONE_157` and `137` (close), `150` and `132` (medium), and
`156` and `155` (distant), with the boxes of the final model. The frames were picked among its correct
detections, to show different distances and backgrounds.

## License

The code is under the MIT License. The models were trained with Ultralytics YOLO11 and carry its license,
AGPL-3.0. The dataset is in the public domain (CC0 1.0), and its authors ask to be cited.
