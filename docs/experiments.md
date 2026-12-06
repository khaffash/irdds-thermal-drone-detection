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

## EXP-02: yolo26n, full training run (#21)
- **Date:** 2026-12-06
- **Commit:** ef8dd37 (notebook 02 as merged in #44, run with `QUICK_TEST = False`)
- **Where:** Kaggle notebook `irdds-02-training`, interactive editor session (the saved versions stayed "Queued", see `docs/notes/compute.md`), one Tesla T4
- **Model:** yolo26n, COCO-pretrained
- **Settings:** `configs/train.yaml`: imgsz=640, time=1.25 h (`epochs=60` is only the start value), batch=32 (gradients accumulated to 64), patience=15, seed=0, deterministic, AMP, close_mosaic=10, optimizer auto (MuSGD, lr0 0.01; the classification head gets 3 × lr0). All values are in `args.yaml`.
- **Training time:** 3,447 s (57.4 min) for 27 epochs including validation, about 128 s per epoch. Stopped early, 17.6 min before the 1.25 h limit.
- **Metrics:** P=0.692 R=0.601 mAP50=0.557 mAP50-95=0.273 (cell 5: `best.pt`, from epoch 12, on the val set; `results.csv` for epoch 12 gives 0.691 / 0.600 / 0.554 / 0.273)

| Class | Val boxes | P | R | AP50 | AP50-95 | AP50 in EXP-01 |
|---|---|---|---|---|---|---|
| airplane | 576 | 0.454 | 0.486 | 0.456 | 0.234 | 0.281 |
| bird | 581 | 0.521 | 0.678 | 0.511 | 0.226 | 0.327 |
| drone | 1,210 | 0.903 | 0.884 | 0.862 | 0.396 | 0.767 |
| helicopter | 423 | 0.891 | 0.355 | 0.398 | 0.238 | 0.399 |
| all | 2,790 | 0.692 | 0.601 | 0.557 | 0.273 | 0.444 |

- **Files:** `results/training/yolo26n/` (`results.csv`, `args.yaml`, `results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`)
- **Observations:**
  - **Why it stopped: early stopping.** The best mAP50-95 (0.2729) came at epoch 12, and epochs 13 to 27 did not beat it, so patience 15 ended the run after epoch 27. The 1.25 h budget was not the limit for YOLO26n.
  - **Overfitting after epoch 12.** From epoch 1 to 27 the training losses kept falling (box 1.96 to 1.13, cls 4.83 to 0.38), but the validation box loss rose from 1.79 (epoch 2) to 2.07, and val mAP50-95 fell from 0.273 (epoch 12) to 0.244 (epoch 27). Likely cause: the 13,104 training frames come from only 250 clips, and frames of one clip look almost the same, so the model learns those scenes. `best.pt` is from epoch 12, so the scores above are not affected; `last.pt` (epoch 27) is worse and is not used.
  - mAP50 was highest at epoch 8 (0.580), but `best.pt` is chosen by mAP50-95 only (Ultralytics' fitness), so epoch 12 was kept.
  - Epoch 4 dropped to mAP50 0.134 (val cls loss 4.19) right after the 3 warm-up epochs, when the learning rate was near its highest. It recovered by epoch 6 (0.566).
  - Epoch 27 was the first epoch without mosaic augmentation (close_mosaic=10 counts back from the refitted schedule of about 36 epochs, which the logged learning rates fit). This explains the sudden drop in training loss in the last epoch.
  - **Drone** improved from AP50 0.767 to 0.862. In the confusion matrix (`best.pt`), 1,128 of 1,210 true drones (93 %) are predicted as drones and 24 (2 %) are missed.
  - **Helicopter recall did not improve** (0.355; 0.362 in EXP-01). Of 423 helicopters, 160 (38 %) are found as helicopters, 156 (37 %) are called birds and 92 (22 %) airplanes. When the model says "helicopter" it is usually right (P 0.891).
  - Birds: 398 of 581 (69 %) correct, 151 (26 %) called airplanes (54 % in EXP-01). Airplanes: 286 of 576 (50 %) correct, 150 (26 %) missed, 90 called birds, 49 called drones.
  - The confusion matrix is made at the validator's confidence 0.001, so its background column (for example 4,370 false drone boxes) counts very weak boxes too and does not show the false alarms at a working threshold.
  - **Confidence threshold.** In `BoxF1_curve.png` the best F1 over all classes is 0.61 at confidence 0.323. Drone F1 peaks at about 0.89 near confidence 0.3 and falls to about 0.65 at 0.5, and no class keeps boxes above about 0.8 (read from the plot). Notebook 03 should pick the threshold on the validation set rather than use a fixed 0.5.
  - The run was made in the editor, where Kaggle deletes `/kaggle/working` when the session stops, so the output zip (`yolo26n_run.zip`, with `best.pt` and `last.pt`, 5.4 MB each) was downloaded from the Output panel first. Weights stay out of Git.
