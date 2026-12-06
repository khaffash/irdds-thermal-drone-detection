# Experiments

One entry per training run, newest last, following `docs/templates/experiment.md`.
Settings are in `configs/train.yaml`; each run's full argument list, curves and
plots are in `results/training/<run>/`. Weights (`*.pt`) stay out of Git and are
kept in the Kaggle version's output and in Google Drive.

All runs use the dataset from `notebooks/01_data_preparation.ipynb`:
13,104 train, 2,850 val and 2,857 test frames (see `docs/notes/dataset.md`).
Scores below are on the **validation** set; the test set is only used in notebook 03.

## EXP-01: yolo26n, quick test of the training pipeline (#20)
- **Date:** 2026-12-06
- **Commit:** 2b5c9cc (repository state when the run was made; notebook 02 is added in the same pull request as this log)
- **Where:** Kaggle notebook `irdds-02-training`, saved version "yolo26n quick test", one Tesla T4
- **Model:** yolo26n, COCO-pretrained (2.39 M parameters, 5.4 GFLOPs)
- **Settings:** `QUICK_TEST = True`: imgsz=320, epochs=1, batch=16, seed=0, deterministic, optimizer auto (AdamW, lr0 0.00125), all 13,104 training images
- **Training time:** 101 s for the epoch including validation (85 s of training); 0.69 GB GPU memory
- **Metrics:** P=0.440 R=0.568 mAP50=0.444 mAP50-95=0.211 (cell 5: `best.pt` on the val set; `results.csv` agrees within 0.001)

| Class | Val boxes | P | R | AP50 | AP50-95 |
|---|---|---|---|---|---|
| airplane | 576 | 0.281 | 0.426 | 0.281 | 0.147 |
| bird | 581 | 0.370 | 0.558 | 0.327 | 0.150 |
| drone | 1,210 | 0.506 | 0.927 | 0.767 | 0.341 |
| helicopter | 423 | 0.605 | 0.362 | 0.399 | 0.207 |
| all | 2,790 | 0.440 | 0.568 | 0.444 | 0.211 |

- **Files:** `results/training/yolo26n_quicktest/` (`results.csv`, `args.yaml`, `results.png`, `BoxPR_curve.png`, `confusion_matrix_normalized.png`)
- **Observations:**
  - The pipeline runs end to end on Kaggle without errors: unzip, train, validate, plots, zip. This is the goal of issue #20.
  - With one epoch there is no loss trend across epochs yet; the full run (EXP-02) shows it.
  - Drone is already the strongest class (recall 0.927, AP50 0.767): it has the most examples (1,210 of 2,790 val boxes). In the normalised confusion matrix, 94 % of true drones are predicted as drones.
  - The other classes are mixed up: 54 % of true birds are predicted as airplanes, 29 % of helicopters as birds, and 26 % of airplanes are missed. More epochs at 640 px should separate them.
  - Reproducible: the same notebook run interactively in the editor gave the same numbers to the third decimal (seed 0, `deterministic=True`).
  - A CPU run of the same code, made while writing the guide, reached mAP50 0.603. After only one epoch, small numerical differences (the GPU trains in mixed precision) change the score a lot, so the quick test is a pipeline check, not a result.
  - Changed from the plan in #20: the quick test uses all training images at 320 px instead of a small subset, because Ultralytics' `fraction=` takes the first files in name order, which are almost all airplanes.
  - The log shows a harmless Ray Tune warning (`get_trial_id ... Returning None`) after the epoch, because Kaggle has Ray installed. It does not affect training.
