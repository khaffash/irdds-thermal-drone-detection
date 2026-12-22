# IRDDS: drone detection in thermal video with YOLO

Senior design project (MCHT497). A YOLO model finds drones in thermal (infrared) video and tells them
apart from birds, airplanes and helicopters. It is trained on the infrared videos of the Halmstad
drone-detection dataset and compared with the YOLOv2 detector of Svanström et al. (ICPR 2020).
The project is software only: training runs in Kaggle notebooks, and the demo runs on a laptop.

## Status (22 December 2026)

The final model (EXP-11, YOLO11n) was scored once on the test set. It does not beat YOLOv2:

| Mean F1 on the test set | Drones | All classes |
| --- | --- | --- |
| YOLOv2 (Svanström, on his own test clips) | 0.785 | 0.760 |
| **Final model (EXP-11)** | **0.501** | **0.553** |
| Best run before it | 0.544 (EXP-03) | 0.381 (EXP-06) |

F1 is the mean over the close, medium and distant bins, at confidence 0.5 and IoU 0.5 (Svanström's
protocol, `src/metrics.py`). 14 of our 23 drone test clips show a place that the training clips barely
show (D-20). The errors and their causes are in [`docs/notes/error-analysis.md`](docs/notes/error-analysis.md).

The recipe was chosen on the validation set:

| Run | What changed | Val drone F1 | Val all-class F1 | Kept |
| --- | --- | --- | --- | --- |
| EXP-06 | YOLO11n, every 6th frame | 0.757 | 0.606 | base |
| EXP-08 | every 2nd training frame | 0.817 | 0.601 | yes (D-15) |
| EXP-09 | plus Anti-UAV infrared videos | 0.804 | 0.559 | no (D-17) |
| EXP-10 | YOLO11s instead of YOLO11n | 0.402 | 0.418 | no (D-18) |

EXP-11 repeats EXP-08 on the training and validation clips (D-19). Every run is in
[`docs/experiments.md`](docs/experiments.md), and every choice in [`docs/decisions.md`](docs/decisions.md).

## How it runs

The notebooks run on Kaggle, in this order:

1. `notebooks/01_data_preparation.ipynb` (CPU): downloads the infrared videos, splits them by clip and
   writes the frames and labels as `irdds_yolo_dataset.zip`.
2. `notebooks/02_training.ipynb` (T4 GPU): trains one model and saves `<run>_run.zip`. The copy here is set
   for the final run (`FINAL = True`); set `FINAL = False` to train on the training clips only, and keep
   `EXTRA_DATA = False` (D-17).
3. `notebooks/03_evaluation.ipynb`: compares the three baselines on the test set with Svanström's protocol.

`src/score.py` scored the final model on a CPU, and `src/error_figures.py` drew its errors.

`notebooks/04_anti_uav_data.ipynb` made the extra Anti-UAV frames for EXP-09; they are not used.
Settings are in `configs/`, and the package versions are pinned in `requirements.txt`.

## Repository layout

```
configs/    dataset, split and training settings (clip lists in configs/splits/)
notebooks/  the Kaggle notebooks, numbered in run order
src/        score.py and metrics.py: scores per distance bin; error_figures.py: pictures of the errors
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
