# IRDDS: drone detection in thermal video with YOLO

Senior design project (MCHT497). A YOLO model finds drones in thermal (infrared) video and tells them
apart from birds, airplanes and helicopters. It is trained on the infrared videos of the Halmstad
drone-detection dataset and compared with the YOLOv2 detector of Svanström et al. (ICPR 2020).
The project is software only: training runs in Kaggle notebooks, and the demo runs on a laptop.

## Status (22 December 2026)

The baselines (EXP-02 to EXP-07) were scored on the test set. Since EXP-08 the final model is chosen
on the validation set, and only the final model gets a test run, at the end.

| Run | What changed | Val drone F1 | Val all-class F1 | Kept |
| --- | --- | --- | --- | --- |
| EXP-06 | YOLO11n, every 6th frame | 0.757 | 0.606 | base |
| EXP-08 | every 2nd training frame | 0.817 | 0.601 | yes (D-15) |
| EXP-09 | plus Anti-UAV infrared videos | 0.804 | 0.559 | no (D-17) |
| EXP-10 | YOLO11s instead of YOLO11n | 0.402 | 0.418 | no (D-18) |

F1 is the mean over the close, medium and distant bins, at confidence 0.5 and IoU 0.5
(Svanström's protocol, `src/metrics.py`). The target is YOLOv2's test-set F1: 0.785 for drones
and 0.760 over all classes. YOLO11s finds the drones but mostly with a confidence under 0.5 (D-18).
The final run trains YOLO11n with EXP-08's settings on the training and validation clips (D-19). Every run is in
[`docs/experiments.md`](docs/experiments.md), and every choice in [`docs/decisions.md`](docs/decisions.md).

## How it runs

The notebooks run on Kaggle, in this order:

1. `notebooks/01_data_preparation.ipynb` (CPU): downloads the infrared videos, splits them by clip and
   writes the frames and labels as `irdds_yolo_dataset.zip`.
2. `notebooks/02_training.ipynb` (T4 GPU): trains one model and saves `<run>_run.zip`. The copy here is set
   for the final run (`FINAL = True`); set `FINAL = False` to train on the training clips only, and keep
   `EXTRA_DATA = False` (D-17).
3. `notebooks/03_evaluation.ipynb`: scores a model with Svanström's protocol.

`notebooks/04_anti_uav_data.ipynb` made the extra Anti-UAV frames for EXP-09; they are not used.
Settings are in `configs/`, and the package versions are pinned in `requirements.txt`.

## Repository layout

```
configs/    dataset, split and training settings (clip lists in configs/splits/)
notebooks/  the Kaggle notebooks, numbered in run order
src/        metrics.py: precision, recall and F1 per distance bin
results/    score tables (CSV), figures, and one folder per training run
docs/       experiments, decisions, dataset and compute notes, literature notes
demo/       the live demo (in progress)
```

## Data

The infrared videos come from the Halmstad drone-detection dataset
(Svanström et al., Data in Brief, 2021):
[github.com/DroneDetectionThesis/Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset).
Frames, videos, zip files and model weights are not stored in this repository.

## License

The code is under the MIT License. The dataset keeps its own terms.
