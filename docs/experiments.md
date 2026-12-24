# Experiments

One entry per training run, newest last, following `docs/templates/experiment.md`.
Settings are in `configs/train.yaml`; each run's full argument list, curves and
plots are in `results/training/<run>/`. Weights (`*.pt`) stay out of Git and are
kept in the Kaggle version's output and in Google Drive.

All runs up to EXP-12 use the dataset from `notebooks/01_data_preparation.ipynb` (see `docs/notes/dataset.md`).
EXP-13 uses the split by whole recordings in `notebooks/06_new_split.ipynb` (D-25).
EXP-01 to EXP-07 trained on every 6th frame (13,104 train frames, D-09); from EXP-08 on, the
training clips give every 2nd frame (39,050 train frames, D-15). Val (2,850 frames) and test
(2,857 frames) keep every 6th frame in all runs, so their scores stay comparable.
Scores below are on the **validation** set, except in the sections named "Test set": the baselines were
scored there in notebook 03, and the final model (EXP-11) once at the end. EXP-12 is scored on a second
test set (D-22). EXP-13 is scored on a third one, which shares no recording with its training; it is the main
comparison with YOLOv2 (D-25). All scores above the section "Second test set" use the labels from before D-23.
From EXP-09 on, a change is kept if it raises the drone-only mean F1 on the validation set
and lowers the all-class mean F1 by no more than 0.02 (D-16). A bigger model (YOLO11s) must
raise the drone-only mean F1 by at least 0.03.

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

## EXP-03: yolo11n, full training run (#22)
- **Date:** 2026-12-06
- **Commit:** ef8dd37 (notebook 02 as merged in #44, run with `QUICK_TEST = False` and `MODEL = "yolo11n"`)
- **Where:** Kaggle notebook `irdds-02-training`, interactive editor session, one Tesla T4
- **Model:** yolo11n, COCO-pretrained (2.60 M parameters, 6.4 GFLOPs at 640 px)
- **Settings:** the same as EXP-02 (`configs/train.yaml`): imgsz=640, time=1.25 h, batch=32, patience=15, seed=0, deterministic, close_mosaic=10, optimizer auto (MuSGD, lr0 0.01). All values are in `args.yaml`.
- **Training time:** 2,373 s (39.6 min) for 21 epochs including validation, about 113 s per epoch. Stopped early, 35.4 min before the 1.25 h limit.
- **Metrics:** P=0.759 R=0.577 mAP50=0.607 mAP50-95=0.303 (`best.pt`, from epoch 6, re-validated on the val set with Ultralytics 8.4.227 on a CPU in the Claude session, because cell 5's output was not saved. The same re-validation of EXP-02's `best.pt` reproduced its cell 5 numbers exactly. `results.csv` for epoch 6 gives 0.759 / 0.577 / 0.608 / 0.303.)

| Class | Val boxes | P | R | AP50 | AP50-95 | AP50 in EXP-02 |
|---|---|---|---|---|---|---|
| airplane | 576 | 0.651 | 0.488 | 0.510 | 0.239 | 0.456 |
| bird | 581 | 0.493 | 0.556 | 0.512 | 0.241 | 0.511 |
| drone | 1,210 | 0.904 | 0.875 | 0.884 | 0.429 | 0.862 |
| helicopter | 423 | 0.988 | 0.389 | 0.522 | 0.304 | 0.398 |
| all | 2,790 | 0.759 | 0.577 | 0.607 | 0.303 | 0.557 |

- **Files:** `results/training/yolo11n/` (`results.csv`, `args.yaml`, `results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`)
- **Observations:**
  - **Why it stopped: early stopping.** The best mAP50-95 (0.3033) came at epoch 6, and epochs 7 to 21 did not beat it, so patience 15 ended the run after epoch 21.
  - **The best epoch is early and may be partly luck.** Epoch 6 is only 3 epochs after warm-up, when the learning rate is still near its peak. From epoch 6 to 21, val mAP50 moved between 0.335 and 0.608 from one epoch to the next, so a single epoch's score is noisy (the 2,850 val frames come from only 54 clips). The test set in notebook 03 gives the fairer ranking.
  - Higher than YOLO26n on every class, most of all helicopter (AP50 0.522 against 0.398) and airplane (0.510 against 0.456). Drone: AP50 0.884 against 0.862.
  - **Overfitting, as in EXP-02:** training losses kept falling (box 1.95 to 1.32, cls 2.20 to 0.69 from epoch 1 to 21), but val box loss rose from 1.82 to 1.95 and val DFL loss from 1.21 to 1.45.
  - Two sharp dips: epoch 3 (mAP50 0.212, val cls loss 4.04), right after warm-up as in EXP-02, and epoch 14 (mAP50 0.335, val cls loss 3.32). Both recovered at the next epoch.
  - Confusion matrix (`best.pt`): 1,133 of 1,210 drones (94 %) correct and 23 (2 %) missed. Helicopters: 186 of 423 (44 %) correct, 188 (44 %) called birds, 41 missed. Birds: 403 of 581 (69 %) correct, 155 (27 %) called airplanes. Airplanes: 381 of 576 (66 %) correct, 114 called birds, 74 missed.
  - **Confidence threshold:** in `BoxF1_curve.png` the best F1 over all classes is 0.63 at confidence 0.389. Drone F1 stays at about 0.89 from confidence 0.38 to 0.50 and drops after 0.55 (read from the plot), so YOLO11n's drone scores are higher than YOLO26n's (whose drone F1 is about 0.65 at 0.5).
  - Epochs were faster than YOLO26n's (113 s against 128 s), although YOLO11n has more GFLOPs (6.4 against 5.4).

## EXP-04: yolov8n, full training run (#22)
- **Date:** 2026-12-06
- **Commit:** ef8dd37 (notebook 02 as merged in #44, run with `QUICK_TEST = False` and `MODEL = "yolov8n"`)
- **Where:** Kaggle notebook `irdds-02-training`, interactive editor session, one Tesla T4
- **Model:** yolov8n, COCO-pretrained (3.01 M parameters, 8.2 GFLOPs, from the training log)
- **Settings:** the same as EXP-02 and EXP-03 (`configs/train.yaml`): imgsz=640, time=1.25 h, batch=32, patience=15, seed=0, deterministic, close_mosaic=10, optimizer auto (MuSGD, lr0 0.01). All values are in `args.yaml`.
- **Training time:** 2,336 s (38.9 min) for 23 epochs including validation, about 102 s per epoch. Stopped early, 36.1 min before the 1.25 h limit.
- **Metrics:** P=0.708 R=0.572 mAP50=0.551 mAP50-95=0.282 (`best.pt`, from epoch 8, re-validated on a CPU in the Claude session as for EXP-03; `results.csv` for epoch 8 gives 0.706 / 0.572 / 0.550 / 0.281)

| Class | Val boxes | P | R | AP50 | AP50-95 | AP50 in EXP-03 |
|---|---|---|---|---|---|---|
| airplane | 576 | 0.536 | 0.526 | 0.478 | 0.242 | 0.510 |
| bird | 581 | 0.542 | 0.561 | 0.500 | 0.243 | 0.512 |
| drone | 1,210 | 0.867 | 0.851 | 0.830 | 0.385 | 0.884 |
| helicopter | 423 | 0.887 | 0.348 | 0.398 | 0.257 | 0.522 |
| all | 2,790 | 0.708 | 0.572 | 0.551 | 0.282 | 0.607 |

- **Files:** `results/training/yolov8n/` (`results.csv`, `args.yaml`, `results.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, `confusion_matrix.png`, `confusion_matrix_normalized.png`)
- **Observations:**
  - **Why it stopped: early stopping.** The best mAP50-95 (0.2810) came at epoch 8, and epochs 9 to 23 did not beat it, so patience 15 ended the run after epoch 23.
  - The most unstable of the three runs: mAP50 dropped to 0.111 at epoch 3 (after warm-up, as in the other runs), to 0.168 at epoch 6 and to 0.364 at epoch 11, each time with a val cls loss jump (4.47, 4.40, 2.89).
  - **Overfitting, as in EXP-02 and EXP-03:** training losses kept falling (box 1.96 to 1.26, cls 1.88 to 0.65 from epoch 1 to 23), while val box loss stayed between 1.77 and 2.04 and ended at 1.95.
  - Confusion matrix (`best.pt`): 1,141 of 1,210 drones (94 %) correct and 20 (2 %) missed. Helicopters: 153 of 423 (36 %) correct, 102 called birds, 95 called airplanes, **22 called drones** (YOLO26n: 1, YOLO11n: 0), 51 missed. Birds: 418 of 581 (72 %) correct, 136 (23 %) called airplanes. Airplanes: 360 of 576 (63 %) correct, 108 missed.
  - **Confidence threshold:** in `BoxF1_curve.png` the best F1 over all classes is 0.61 at confidence 0.357. Drone F1 peaks at about 0.86 near 0.38 and is about 0.6 at 0.5 (read from the plot).
  - The fastest epochs of the three (102 s), although it is the largest model (8.2 GFLOPs).

## Full runs compared (validation set)

All three models had the same data, settings and 1.25 h budget on one Kaggle T4 (D-12). Scores are for each run's `best.pt` on the 2,850 validation frames; the test set is used only in notebook 03.

| Run | Model | Params (M) | Best epoch / last | Time used (min) | P | R | mAP50 | mAP50-95 | Drone AP50 | Best F1 (at conf) |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP-02 | yolo26n | 2.39 | 12 / 27 | 57.4 | 0.692 | 0.601 | 0.557 | 0.273 | 0.862 | 0.61 (0.323) |
| EXP-03 | yolo11n | 2.60 | 6 / 21 | 39.6 | 0.759 | 0.577 | **0.607** | **0.303** | **0.884** | **0.63** (0.389) |
| EXP-04 | yolov8n | 3.01 | 8 / 23 | 38.9 | 0.708 | 0.572 | 0.551 | 0.282 | 0.830 | 0.61 (0.357) |

- **First look (#22): YOLO11n has the best validation mAP50 (0.607)**, and it leads on every column above. YOLO26n and YOLOv8n are close to each other (mAP50 0.557 and 0.551).
- The lead is not final. From one epoch to the next, each run's val mAP50 moved by up to 0.1 or more, and the val set has only 54 clips. The ranking that counts is on the test set, with Svanström's F1 per distance bin (notebook 03).
- **Early stopping ended all three runs** after 39 to 57 of the 75 minutes, before the last low-learning-rate, mosaic-off epochs of the schedule. YOLO26n reached one mosaic-off epoch, the other two none. So the runs had the same budget but did not use it all.
- All three find about 94 % of the val drones (confusion matrices). They differ most on helicopters (AP50 0.398 to 0.522) and on airplanes.

## Test set: the early-stopped runs (notebook 03, #25 #26)
- **Date:** 2026-12-07
- **Commit:** d9c36d6 (notebook 03 as merged in #52), run with `RUN_TAG = "early-stop"`
- **Where:** Kaggle notebook `irdds-03-evaluation`, interactive editor session, one Tesla T4. The same notebook on a CPU in the Claude session gave the same numbers to 4 decimals.
- **Models:** the `best.pt` of EXP-02 (yolo26n), EXP-03 (yolo11n) and EXP-04 (yolov8n)
- **Test set:** 54 clips, 2,857 frames, 2,790 labelled boxes (67 frames without a target)
- **Files:** `results/metrics_overall.csv`, `results/f1_per_distance.csv`, `results/imgsz_check_val.csv`, `results/figures/f1_per_distance_early-stop.png`, `results/eval_settings_early-stop.json`. The strongest-box detections (`detections/` in the output zip, 3.4 MB) stay out of Git; they feed the error analysis (#27).

**Standard metrics** (Ultralytics validation on the test split, `metrics_overall.csv`):

| Model | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter | Inference (ms/image, T4) |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n | 0.548 | 0.528 | 0.388 | 0.169 | 0.297 | 0.467 | 0.489 | 0.300 | 3.6 |
| yolo11n | 0.492 | 0.507 | **0.391** | **0.172** | 0.316 | 0.274 | **0.691** | 0.282 | 3.7 |
| yolov8n | 0.413 | 0.374 | 0.300 | 0.133 | 0.397 | 0.201 | 0.445 | 0.159 | 3.8 |

**F1 per distance bin**, scored like Svanström et al. (2020): strongest box per frame, confidence 0.5, IoU 0.5, precision and recall averaged over the 4 classes in each bin (`f1_per_distance.csv`, rows `conf_rule = paper`). YOLOv2's values are from his Table III and come from his own 60 held-out infrared clips, 5 per class and distance group, not from our 54. (The journal version of the paper, arXiv 2207.01927, says 60; the ICPR paper says 120, for infrared and visible clips each.)

| Model | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean |
|---|---|---|---|---|---|---|---|---|
| YOLOv2 (Svanström, his test clips) | 0.8844 | 0.7785 | 0.6175 | 0.7601 | 0.8971 | 0.8468 | 0.6105 | 0.7848 |
| yolo26n (EXP-02) | 0.3464 | 0.4949 | 0.1732 | 0.3382 | 0.1079 | 0.5016 | 0.0000 | 0.2032 |
| yolo11n (EXP-03) | 0.2962 | 0.3739 | 0.0686 | 0.2462 | 0.8579 | 0.7730 | 0.0000 | 0.5436 |
| yolov8n (EXP-04) | 0.1600 | 0.2292 | 0.1252 | 0.1715 | 0.1710 | 0.4590 | 0.0000 | 0.2100 |

- **Observations:**
  - **Far below validation and below YOLOv2.** Test mAP50 is 0.30 to 0.39 (validation: 0.55 to 0.61). The best mean F1 over all classes is 0.338 (yolo26n), against 0.7601 for YOLOv2; the best drone-only mean is 0.544 (yolo11n), against 0.7848.
  - **Main cause: one recording that training never saw.** The split (D-03) gives each set blocks of neighbouring clip numbers, so 14 test drone clips (138 to 141 and 148 to 157) come from one recording; the training drone clips stop at 124. In those 730 frames the strongest box is an "airplane" with confidence 0.5 or more in 91 % of frames for yolo26n, 68 % for yolo11n and 83 % for yolov8n. In clips 138 to 149 the models find the drone but call it an airplane (yolo26n median IoU 0.55 to 0.78). In clips 150 to 157 a bright, motionless blob in the sky, most likely a sunlit cloud, takes the strongest box, so the small drone never counts: drone F1 in the distant bin is 0 for all three models. Svanström also names sunlit clouds as the most common false alarm of his IR detector.
  - **No single winner.** yolo26n leads on precision, recall and F1 over all classes; yolo11n on mAP50, drone AP50 and drone F1 (0.858 close, 0.773 medium). yolov8n is last on almost every column. The final choice waits for the full-time re-runs (D-13, #51).
  - **Confidence chosen on the validation set** (rows `conf_rule = chosen on val`): 0.05 for yolo26n, 0.15 for yolo11n and yolov8n. With one box per frame, a lower threshold mostly turns misses into hits. Test mean F1 over all classes rises to 0.448, 0.397 and 0.371.
  - **Image size 320 against 640** (validation set only, `imgsz_check_val.csv`): mean F1 over all classes is lower at 320 for all three (yolo26n 0.512 to 0.408, yolo11n 0.471 to 0.423, yolov8n 0.458 to 0.419). Drone-only mean F1 is about the same or higher at 320 (0.511 to 0.500, 0.818 to 0.839, 0.478 to 0.869), because at 320 the models call more objects drones: frames whose strongest box is a drone (confidence 0.5 or more) go from 628 to 788 for yolo26n, 1,074 to 1,100 for yolo11n and 585 to 1,173 for yolov8n. Relevant to the laptop speed (#28).

## EXP-05 to EXP-07: the three models again, early stopping off (#51, D-13)
- **Date:** 2026-12-08
- **Commit:** 8e2b6f0 (notebook 02 as merged in #44, with `PATIENCE = 0` set in cell 1; `QUICK_TEST = False`)
- **Where:** Kaggle notebook `irdds-02-training`, interactive editor sessions, one Tesla T4
- **Settings:** the same as EXP-02 to EXP-04 except `patience=0`, which turns early stopping off in Ultralytics 8.4.227 (the three `args.yaml` files differ from the earlier runs only in that line)
- **Files:** `results/training/yolo26n_p0/`, `results/training/yolo11n_p0/`, `results/training/yolov8n_p0/` (same files as the earlier runs)
- **Metrics:** `best.pt` re-validated on a CPU in the Claude session (the `results.csv` row of the best epoch agrees to 0.002)

| Run | Model | Epochs (best) | Time (s) | s/epoch | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EXP-05 | yolo26n | 35 (9) | 4,513 | 129 | 0.699 | 0.612 | 0.575 | 0.287 | 0.424 | 0.577 | **0.896** | 0.404 |
| EXP-06 | yolo11n | 41 (20) | 4,512 | 110 | **0.728** | **0.621** | **0.598** | **0.290** | **0.494** | 0.518 | 0.840 | **0.539** |
| EXP-07 | yolov8n | 43 (13) | 4,512 | 105 | 0.723 | 0.541 | 0.560 | 0.278 | 0.376 | 0.486 | 0.862 | 0.515 |

- **Observations:**
  - **All three used the whole 1.25 h**, so the budget of D-12 is now met.
  - **The extra epochs did not help.** The best epoch came early again (9, 20 and 13). In the last 10 epochs (mosaic off, lowest learning rate) the best mAP50-95 was 0.259, 0.252 and 0.256, below each run's best (0.287, 0.290, 0.278), and the last epoch was lower still (0.222, 0.244, 0.251).
  - **Overfitting is the limit, not training time.** From epoch 1 to the last, train box loss fell from about 1.95 to 0.82 to 0.89 and train cls loss to 0.29 to 0.41, while val box loss rose from 1.84 to 1.93 at the best epoch to 2.04 to 2.18 at the end. More varied data (plan steps 2 to 4) is the next lever.
  - **Against the early-stopped runs** (validation `best.pt`): mAP50-95 0.287 vs 0.273 (yolo26n), 0.290 vs 0.303 (yolo11n), 0.278 vs 0.282 (yolov8n). Epoch 1 is identical to the earlier runs (same losses and val scores), and the runs drift apart from epoch 2 on: the time limit refits the epoch count from the measured epoch times, and the epoch count sets the learning-rate schedule.

## Test set: the full-time runs (notebook 03, #51)
- **Date:** 2026-12-08
- **Where:** notebook 03 (as merged in #52) with `RUN_TAG = "full-time"`, run on a CPU in the Claude session (4-core Xeon 2.1 GHz). For the early-stopped runs the same notebook gave identical numbers on the CPU and on Kaggle's T4.
- **Files:** rows with `run = full-time` in `results/metrics_overall.csv`, `results/f1_per_distance.csv` and `results/imgsz_check_val.csv`; `results/figures/f1_per_distance_full-time.png`; `results/eval_settings_full-time.json`

**Standard metrics** (test set):

| Model | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter | mAP50 of the early-stopped run |
|---|---|---|---|---|---|---|---|---|---|
| yolo26n (EXP-05) | 0.597 | 0.495 | **0.499** | **0.223** | **0.647** | 0.414 | 0.540 | **0.395** | 0.388 |
| yolo11n (EXP-06) | 0.556 | 0.446 | 0.368 | 0.163 | 0.541 | 0.352 | 0.383 | 0.196 | 0.391 |
| yolov8n (EXP-07) | **0.622** | 0.447 | 0.469 | 0.210 | 0.476 | **0.528** | **0.583** | 0.287 | 0.300 |

**F1 per distance bin**, Svanström's protocol (confidence 0.5, IoU 0.5):

| Model | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean |
|---|---|---|---|---|---|---|---|---|
| YOLOv2 (Svanström, his test clips) | 0.8844 | 0.7785 | 0.6175 | 0.7601 | 0.8971 | 0.8468 | 0.6105 | 0.7848 |
| yolo26n (EXP-05) | 0.1687 | 0.5087 | 0.2696 | 0.3156 | 0.1811 | 0.7292 | 0.0000 | 0.3035 |
| yolo11n (EXP-06) | 0.3919 | 0.4910 | 0.2589 | 0.3806 | 0.3510 | 0.7908 | 0.0000 | 0.3806 |
| yolov8n (EXP-07) | 0.2820 | 0.4147 | 0.2206 | 0.3058 | 0.2857 | 0.6573 | 0.0000 | 0.3143 |

- **Observations:**
  - **Still far below YOLOv2.** The best mean F1 over all classes is 0.381 (yolo11n), against 0.7601. Drone F1 in the distant bin is still 0 for all three: the unseen recording (clips 150 to 157) fails as before.
  - **Large run-to-run swings on the test set.** Between the two runs of the same model, test mAP50 moved by -0.02 to +0.17 (yolov8n 0.300 to 0.469) while validation mAP50 moved by -0.01 to +0.02. One run per model is not enough to rank the models on the test set; the choice is made on validation (D-14).
  - **Confidence chosen on validation:** 0.05, 0.35 and 0.25; test mean F1 over all classes becomes 0.477, 0.399 and 0.396.
  - **Validation, image size 640, mean F1 (all classes / drones):** yolo26n 0.512 / 0.554, yolo11n **0.606** / 0.757, yolov8n 0.511 / 0.614. The early-stopped runs had 0.512 / 0.511, 0.471 / **0.818** and 0.458 / 0.478.
  - **Image size 320 on validation:** mean F1 over all classes drops for yolo26n (0.512 to 0.402) and yolo11n (0.606 to 0.529) and rises for yolov8n (0.511 to 0.550); drone-only F1 rises for all three (to 0.723, 0.849 and 0.874).

## EXP-08: yolo11n on every 2nd training frame (plan step 2, D-15)
- **Date:** 2026-12-20
- **Commit:** the notebooks as run are added in the same pull request as this entry: notebook 01 with `FRAME_STRIDE = {"train": 2, "val": 6, "test": 6}`, notebook 02 with `RUN_NAME`, `CLOSE_MOSAIC` and `FINAL` in cell 1. The Kaggle notebooks were edited by hand to the same cells (part 4 of the build guide).
- **Where:** Kaggle notebook `irdds-02-training`, one Tesla T4
- **Data:** 39,050 training frames (every 2nd frame of the 250 training clips, 3 times the 13,104 of EXP-01 to EXP-07); val 2,850 and test 2,857 frames as before
- **Settings:** the same as EXP-06 except `close_mosaic=3` (default 10): on 3 times the frames only about 15 epochs fit in 1.25 h, and the default would have turned mosaic off for most of them. `args.yaml` differs from `yolo11n_p0` only in `name`, `close_mosaic` and `save_dir`.
- **Training time:** 15 epochs in 4,513 s, about 316 s per epoch (EXP-06: 110 s); the time limit stopped epoch 15 after 46 s. Mosaic was off in epochs 13 to 15.
- **Files:** `results/training/yolo11n_s2/` (same files as EXP-06); validation F1 in `results/val_scores.csv`
- **Metrics:** `best.pt` (epoch 6, best val mAP50-95) and `last.pt` (epoch 15) scored on the validation set on a CPU in the Claude session, with `src/metrics.py` (the code of notebook 03). The EXP-06 row was scored again the same way and matches its earlier numbers.

| Run | Weights | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|---|
| EXP-06 (every 6th frame) | `best.pt`, epoch 20 | 0.728 | **0.621** | **0.598** | 0.290 | **0.494** | 0.518 | 0.840 | **0.539** |
| EXP-08 (every 2nd frame) | `best.pt`, epoch 6 | **0.776** | 0.528 | 0.596 | **0.301** | 0.441 | **0.586** | **0.847** | 0.510 |
| EXP-08 | `last.pt`, epoch 15 | 0.699 | 0.561 | 0.490 | 0.241 | 0.403 | 0.379 | 0.811 | 0.366 |

**F1 per distance bin on the validation set**, Svanström's protocol (strongest box per frame, confidence 0.5, IoU 0.5, image size 640). The last column is the confidence chosen on the validation set (grid 0.05 to 0.95) with its all-class mean F1.

| Run | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean | Chosen conf (all: mean) |
|---|---|---|---|---|---|---|---|---|---|
| EXP-06 `best.pt` | **0.6025** | **0.8089** | 0.4062 | **0.6059** | 0.6364 | 0.8922 | 0.7432 | 0.7572 | 0.35 (0.6308) |
| EXP-08 `best.pt` | 0.5913 | 0.7682 | **0.4428** | 0.6008 | **0.7667** | 0.8669 | **0.8179** | **0.8172** | 0.05 (0.6144) |
| EXP-08 `last.pt` | 0.5258 | 0.7712 | 0.3556 | 0.5509 | 0.6391 | **0.9119** | 0.6895 | 0.7469 | 0.15 (0.5595) |

- **Observations:**
  - **A tie on the measure that decides.** All-class mean F1 is 0.601 against 0.606 for EXP-06, so the plan's rule (keep a change only if this rises) is not met, by 0.005. That gap is small next to the difference between two YOLO11n runs that differed only in early stopping (0.471 in EXP-03, 0.606 in EXP-06).
  - **Drones clearly better.** Drone-only mean F1 rose from 0.757 to 0.817: close 0.636 to 0.767, distant 0.743 to 0.818, medium 0.892 to 0.867. Over all classes, F1 rose in the distant bin (0.406 to 0.443) and fell in the close (0.603 to 0.591) and medium (0.809 to 0.768) bins.
  - **Higher precision, lower recall** (0.776 and 0.528, against 0.728 and 0.621). Bird AP50 rose (0.518 to 0.586), airplane (0.494 to 0.441) and helicopter (0.539 to 0.510) fell, drone stayed about the same (0.840 to 0.847).
  - **The same overfitting, reached sooner.** The best epoch, 6, came after 234,300 training images, about as many as EXP-06's best epoch (20 epochs of 13,104 = 262,080). After it, val box loss rose from 1.86 to 2.08 while train box loss kept falling (1.82 in epoch 1, 0.89 at the end). Frames 1/15 s apart are near-duplicates (D-09), so 3 times the frames from the same 250 clips mostly shows the model the same scenes again. New scenes (Anti-UAV videos, plan step 3) are the next test.
  - **Mosaic off did not help**, as in EXP-05 to EXP-07: val mAP50-95 was 0.234 to 0.242 in epochs 13 to 15, against 0.301 at epoch 6.
  - **`last.pt` is much worse than `best.pt`** (all-class mean F1 0.551 against 0.601, mAP50-95 0.241 against 0.301). The final run (plan step 6) trains on train + val and keeps `last.pt`, with no fair val set to choose an epoch, so its epoch count has to be set from curves like these rather than left to the time limit.
  - **Kept (D-15):** training stays on every 2nd frame, because drones are the class the system is built for. The next steps are measured against EXP-08's validation scores: 0.601 over all classes, 0.817 for drones.

## EXP-09: yolo11n on every 2nd frame plus Anti-UAV infrared videos (plan step 3, D-17)
- **Date:** 2026-12-20
- **Commit:** the notebooks as run are added in the same pull request as this entry: `notebooks/04_anti_uav_data.ipynb` (new: converts the Anti-UAV videos) and notebook 02 with `EXTRA_DATA = True` and `RUN_NAME = "yolo11n_s2_auav"` in cell 1. The Kaggle notebooks were made or edited by hand from part 5 of the build guide.
- **Where:** Kaggle notebook `irdds-04-anti-uav-data` (CPU) for the frames, then `irdds-02-training` on one Tesla T4
- **Data:** the 39,050 stride-2 training frames of EXP-08 plus 5,972 Anti-UAV frames, 45,022 in all; val and test unchanged. The Anti-UAV frames are every 50th frame of all 318 infrared videos of the Anti-UAV benchmark (Kaggle copy `huseyincavus/anti-uav-rgbt-300`), shrunk from 640×512 to 320×256, each drone box labelled class 2: 5,899 frames with a drone, 73 background frames, 5 skipped (drone in view but no usable box). See `docs/notes/dataset.md`.
- **Settings:** the same as EXP-08. `args.yaml` differs from `yolo11n_s2` only in `data` (`data_run.yaml`, whose train line lists both folders), `name` and `save_dir`.
- **Training time:** 13 epochs in 4,512 s, about 358 s per epoch (EXP-08: 316 s); the time limit stopped epoch 13 after 161 s. Mosaic was off in epochs 11 to 13. Best epoch 8 (val mAP50-95 0.281).
- **Files:** `results/training/yolo11n_s2_auav/` (same files as EXP-08); validation scores in `results/val_scores.csv`
- **Metrics:** `best.pt` scored on the validation set as for EXP-08. `last.pt` was not scored, because the run is not kept.

| Run | Weights | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|---|
| EXP-08 (stride 2) | `best.pt`, epoch 6 | **0.776** | 0.528 | **0.596** | **0.301** | **0.441** | **0.586** | **0.847** | 0.510 |
| EXP-09 (stride 2 + Anti-UAV) | `best.pt`, epoch 8 | 0.713 | **0.570** | 0.573 | 0.281 | 0.374 | 0.516 | 0.836 | **0.565** |

**F1 per distance bin on the validation set**, Svanström's protocol (confidence 0.5, IoU 0.5, image size 640). The last column is the confidence that gives the best drone-only mean F1 on the validation set (grid 0.05 to 0.95), with that F1.

| Run | Drone: close | Drone: medium | Drone: distant | Drone: mean | All: close | All: medium | All: distant | All: mean | Best conf for drones (drone: mean) |
|---|---|---|---|---|---|---|---|---|---|
| EXP-08 `best.pt` | **0.7667** | 0.8669 | **0.8179** | **0.8172** | **0.5913** | **0.7682** | **0.4428** | **0.6008** | 0.20 (0.8330) |
| EXP-09 `best.pt` | 0.7464 | **0.8697** | 0.7949 | 0.8037 | 0.5139 | 0.7606 | 0.4015 | 0.5587 | 0.05 (0.8460) |

- **Observations:**
  - **Not kept, by both parts of D-16.** Drone-only mean F1 fell from 0.817 to 0.804 (it had to rise), and all-class mean F1 fell from 0.601 to 0.559 (the floor was 0.581). The rule was set before this result was seen.
  - **Where it lost:** drone recall fell in the close (0.776 to 0.729) and distant (0.732 to 0.693) bins while drone precision stayed about the same; all-class F1 fell most in the close bin (0.591 to 0.514). Airplane and bird AP50 fell, helicopter AP50 rose.
  - **Likely reasons, not tested:** the Anti-UAV drones are mostly large (median width 24 px at 320×256; 5,123 of the 5,899 are wider than 15 px), so they add few small, distant drones; they come from a different infrared camera, with on-screen text and other backgrounds; and drone videos now give half of the training frames (22,539 of 45,022, against 16,567 of 39,050), which may cost the other classes.
  - **Small next to run-to-run swings.** Two YOLO11n runs on the same data differed by 0.061 in drone-only F1 (0.818 in EXP-03, 0.757 in EXP-06), so one run cannot show whether the extra data hurts a little or does nothing. It does not help.
  - **At each run's best threshold the runs are close.** With the confidence chosen on the validation set for drone F1, drone-only mean F1 is 0.858 for EXP-06 (at 0.35), 0.833 for EXP-08 (0.20) and 0.846 for EXP-09 (0.05). So the differences at confidence 0.5 come partly from how confident each model is. D-16 uses 0.5, as Svanström does; the test set will report both.
  - **Next (D-17):** the following runs train on the 39,050 stride-2 frames only (`EXTRA_DATA = False`).

## EXP-10: yolo11s on every 2nd training frame (plan step 5, #23, D-18)
- **Date:** 2026-12-21
- **Commit:** Kaggle notebook `irdds-02-training` with cell 1 edited by hand from part 6 of the build guide: `MODEL = "yolo11s"`, `RUN_NAME = "yolo11s_s2"`, `EXTRA_DATA = False`, `TIME_H = 2.5`, everything else as in EXP-08. The copy of notebook 02 in this pull request is already the version for the final run (D-19).
- **Where:** Kaggle notebook `irdds-02-training`, one Tesla T4
- **Data:** the 39,050 stride-2 training frames of EXP-08; val 2,850 and test 2,857 frames as before
- **Settings:** the same as EXP-08 with YOLO11s (9.4 M parameters, 21.4 GFLOPs, against 2.6 M and 6.4 for YOLO11n) and twice the time. `args.yaml` differs from `yolo11n_s2` only in `model`, `time`, `name` and `save_dir`. Batch 32 fit in the T4's memory.
- **Training time:** 18 epochs in 9,018 s, about 507 s per epoch: 1.6 times YOLO11n's 316 s, so 18 epochs fit where the guide expected about 10. The time limit stopped epoch 18 after 348 s. Mosaic was off in epochs 16 to 18. Best epoch 4 (val mAP50-95 0.285).
- **Files:** `results/training/yolo11s_s2/` (same files as EXP-08); validation scores in `results/val_scores.csv`
- **Metrics:** `best.pt` (epoch 4) and `last.pt` (epoch 18) scored on the validation set as for EXP-08.

| Run | Weights | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|---|
| EXP-08 (YOLO11n) | `best.pt`, epoch 6 | **0.776** | 0.528 | **0.596** | **0.301** | **0.441** | **0.586** | **0.847** | 0.510 |
| EXP-10 (YOLO11s) | `best.pt`, epoch 4 | 0.639 | 0.568 | 0.561 | 0.286 | 0.438 | 0.479 | 0.813 | **0.513** |
| EXP-10 | `last.pt`, epoch 18 | 0.693 | **0.594** | 0.515 | 0.245 | 0.410 | 0.482 | 0.791 | 0.374 |

**F1 per distance bin on the validation set**, Svanström's protocol (confidence 0.5, IoU 0.5, image size 640). The last column is the confidence that gives the best drone-only mean F1 on the validation set (grid 0.05 to 0.95), with that F1.

| Run | Drone: close | Drone: medium | Drone: distant | Drone: mean | All: close | All: medium | All: distant | All: mean | Best conf for drones (drone: mean) |
|---|---|---|---|---|---|---|---|---|---|
| EXP-08 `best.pt` | **0.7667** | 0.8669 | **0.8179** | **0.8172** | 0.5913 | **0.7682** | **0.4428** | **0.6008** | 0.20 (0.8330) |
| EXP-10 `best.pt` | 0.0268 | 0.4221 | 0.7575 | 0.4021 | 0.3062 | 0.5738 | 0.3751 | 0.4183 | 0.25 (**0.8726**) |
| EXP-10 `last.pt` | 0.6539 | **0.9168** | 0.7518 | 0.7742 | **0.6345** | 0.7462 | 0.3740 | 0.5849 | 0.25 (0.7930) |

**The strongest box on the validation drone frames**, at any confidence: how often it is the right box (class drone, IoU at least 0.5), its median confidence, and how often it is right with confidence 0.5 or more.

| Bin (drone frames) | Right box: EXP-08 | Right box: EXP-10 | Median conf: EXP-08 | Median conf: EXP-10 | Right at conf ≥ 0.5: EXP-08 | Right at conf ≥ 0.5: EXP-10 |
|---|---|---|---|---|---|---|
| close (214) | 0.897 | 0.897 | 0.620 | 0.379 | 0.776 | 0.014 |
| medium (683) | 0.946 | 0.960 | 0.611 | 0.467 | 0.854 | 0.274 |
| distant (313) | 0.799 | 0.773 | 0.561 | 0.553 | 0.732 | 0.649 |

- **Observations:**
  - **Not kept, by both parts of D-16 (D-18).** `best.pt` reaches a drone-only mean F1 of 0.402 (it needed 0.847) and an all-class mean F1 of 0.418 (floor 0.581). `last.pt` does better at confidence 0.5 (0.774 and 0.585) but also misses the drone target.
  - **Right boxes, low confidence.** Epoch 4 finds the right drone box as often as EXP-08 (table above), but gives it less confidence: on close drones the median is 0.38 against 0.62, so at confidence 0.5 only 1.4 % of close drones count, against 77.6 %. At its best validation threshold for drones (0.25) it reaches 0.873, the highest of all runs, but D-16 judges at 0.5, as Svanström does.
  - **Best epoch by mAP50-95 is not best at confidence 0.5.** Ultralytics picks `best.pt` by mAP50-95, which depends only on how the boxes are ranked, not on whether their confidence reaches 0.5. Here the later, more confident `last.pt` scores higher at 0.5 although its mAP50-95 is lower (0.245 against 0.286). For YOLO11n in EXP-08 the two measures agreed (`best.pt` 0.817 against 0.747 for `last.pt`).
  - **Overfitting even sooner.** Val box loss was lowest at epoch 4 (1.80) and rose to 2.13 by epoch 18 while train box loss fell from 1.78 to 0.68. Mosaic off did not help again: val mAP50-95 was 0.244 to 0.247 in epochs 16 to 18.
  - **Next (D-19):** the final run uses YOLO11n with EXP-08's settings on the training and validation clips, stopped after epoch 6. YOLO11m is not trained (D-18).

## EXP-11: final run, yolo11n on the training and validation clips (plan step 6, D-19)
- **Date:** 2026-12-22
- **Commit:** notebook 02 as merged in #59 (`MODEL = "yolo11n"`, `RUN_NAME = "yolo11n_s2_final"`, `TIME_H = 1.34`, `FINAL = True`, `STOP_EPOCH = 6`), entered by hand in the Kaggle notebook from part 7 of the build guide
- **Where:** Kaggle notebook `irdds-02-training`, one Tesla T4
- **Data:** 41,900 training frames: the 39,050 of EXP-08 plus the 2,850 validation frames. Test 2,857 frames as before.
- **Settings:** the same as EXP-08. `args.yaml` differs from `yolo11n_s2` only in `data` (the training list includes the validation frames), `time`, `name` and `save_dir`.
- **Training time:** 6 epochs in 2,028 s, about 338 s per epoch, then the notebook stopped the run as planned.
- **Files:** `results/training/yolo11n_s2_final/` (same files as EXP-08). Its curves and validation scores are measured on clips the model trained on, so they say nothing about new clips.
- **Model:** `last.pt` (epoch 6). SHA-256 starts with `01742a138f53`.
- **Metrics:** none on the validation set, which is part of the training here. The test scores follow.
- **Observations:** the training box loss at epoch 6 is 1.441, close to EXP-08's 1.429 at the same epoch, so the run repeated EXP-08's schedule as D-19 intended.

## Test set: the final model, scored once (D-19, D-20)
- **Date:** 2026-12-22
- **Where:** `src/score.py` on a CPU in the Claude session (4-core Xeon 2.1 GHz). From the stored boxes of EXP-03 and EXP-06, the same functions (`src/metrics.py`) give their earlier test scores again.
- **Models:** EXP-11 `last.pt`, the final model, and EXP-08 `best.pt`, the check of D-20: the same recipe without the validation clips
- **Files:** rows with `run = final` and `run = EXP-08` in `results/f1_per_distance.csv` and `results/metrics_overall.csv`; errors in `docs/notes/error-analysis.md`

**F1 per distance bin**, Svanström's protocol (strongest box per frame, confidence 0.5, IoU 0.5):

| Model | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean |
|---|---|---|---|---|---|---|---|---|
| YOLOv2 (Svanström, his test clips) | 0.8844 | 0.7785 | 0.6175 | 0.7601 | 0.8971 | 0.8468 | 0.6105 | 0.7848 |
| **Final model (EXP-11)** | 0.5094 | 0.6110 | 0.5376 | **0.5527** | 0.3389 | 0.7973 | 0.3656 | **0.5006** |
| Check: EXP-08 `best.pt` | 0.2679 | 0.4712 | 0.2567 | 0.3319 | 0.5208 | 0.8438 | 0.0000 | 0.4549 |

At the thresholds EXP-08's validation set chose (rows `conf_rule = chosen on val`), the final model reaches 0.6126 over all classes (confidence 0.05) and 0.5434 for drones (0.20). EXP-08 reaches 0.4212 and 0.4436.

**Standard metrics** (test set):

| Model | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|
| **Final model (EXP-11)** | 0.613 | **0.667** | **0.618** | **0.300** | **0.738** | **0.433** | **0.675** | **0.628** |
| Check: EXP-08 `best.pt` | **0.622** | 0.413 | 0.420 | 0.190 | 0.632 | 0.400 | 0.516 | 0.132 |

- **Observations:**
  - **YOLOv2 is not beaten.** The final model stays 0.28 below it for drones (0.501 against 0.785) and 0.21 below over all classes (0.553 against 0.760).
  - **The best test scores of the project except for drone F1.** mAP50 rises from 0.499 (EXP-05, the best before) to 0.618 and all-class mean F1 from 0.381 (EXP-06) to 0.553. For drones, EXP-03 stays higher (0.544 against 0.501).
  - **The validation clips are worth more than any change of recipe.** The same recipe without them scores 0.332 over all classes and 0.455 for drones. Drones in the distant bin go from 0 to 0.366: those test clips show the field that only validation clip 142 shows (D-20).
  - **The field decides the drone score.** In its 14 test clips the final model is right in 355 of 730 frames (49 %), in the 9 clips of the tree line in 349 of 479 (73 %). On the tree line it puts a box on the drone in 94 % of the frames, but in 21 % the box fails the IoU rule, mostly because the label is much bigger than the drone.
  - **The two tests are not like for like.** Svanström picked 5 clips per class and distance group for his test set and does not mention keeping recordings apart. Our split puts blocks of clip numbers into each set (D-03), so most of our drone test clips come from a place that training barely shows.
  - Causes and pictures of the errors: `docs/notes/error-analysis.md`.

## Test set: the same models, every box counted (D-22)
- **Date:** 2026-12-22, after the test scores above were known. No model was trained or chosen again.
- **Why:** Svanström counts every box with confidence 0.5 or more. The tables above count one box per frame, the most confident (D-22).
- **Where:** the functions of `src/score.py` on a CPU in the Claude session, from new predictions with the same weights. All rows of the old rule come out the same as before.
- **Files:** rows `conf_rule = every box` in `results/f1_per_distance.csv`. The rows `paper` keep the old rule.

**F1 per distance bin**, every box counted, confidence 0.5, IoU 0.5:

| Model | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean |
|---|---|---|---|---|---|---|---|---|
| YOLOv2 (Svanström, his test clips) | 0.8844 | 0.7785 | 0.6175 | 0.7601 | 0.8971 | 0.8468 | 0.6105 | 0.7848 |
| yolo26n (EXP-02) | 0.3390 | 0.4904 | 0.1732 | 0.3342 | 0.1079 | 0.5016 | 0.0000 | 0.2032 |
| yolo11n (EXP-03) | 0.2893 | 0.4144 | 0.0639 | 0.2559 | 0.8500 | 0.9026 | 0.0000 | 0.5842 |
| yolov8n (EXP-04) | 0.1614 | 0.2286 | 0.1190 | 0.1697 | 0.1778 | 0.4707 | 0.0000 | 0.2162 |
| yolo26n (EXP-05) | 0.1780 | 0.5101 | 0.2670 | 0.3183 | 0.1765 | 0.7240 | 0.0000 | 0.3002 |
| yolo11n (EXP-06) | 0.3812 | 0.4978 | 0.2540 | 0.3777 | 0.3427 | 0.7938 | 0.0031 | 0.3799 |
| yolov8n (EXP-07) | 0.3107 | 0.4312 | 0.2188 | 0.3202 | 0.3846 | 0.7672 | 0.0000 | 0.3840 |
| **Final model (EXP-11)** | 0.5094 | 0.6131 | 0.5427 | 0.5551 | 0.3389 | 0.8626 | 0.3980 | 0.5332 |
| Check: EXP-08 `best.pt` | 0.2675 | 0.4652 | 0.2534 | 0.3287 | 0.5174 | 0.7995 | 0.0000 | 0.4389 |

- **Observations:**
  - **YOLOv2 stays ahead.** The final model gets 0.533 for drones (0.501 by the old rule) and 0.555 over all classes (0.553).
  - **The drone score rises because of the still spots** (`docs/notes/error-analysis.md`): in 117 drone frames the most confident box is wrong, in 103 of them a drone box elsewhere in the frame, but another box is right on the drone. That box now counts, and the wrong one still counts as a false alarm.
  - The best runs stay the same: EXP-03 for drones (0.584), the final model over all classes.
  - On the validation clips the rule hardly matters: EXP-08 keeps 0.817 for drones and goes from 0.601 to 0.600 over all classes, because only 3 of the 2,850 frames have more than one box at confidence 0.5. The other validation scores were not computed again.
  - **mAP50 per distance bin**, which he also reports (journal version, Table 5): the final model has 0.590 close, 0.524 medium and 0.489 distant, mean 0.534. YOLOv2 has 0.870, 0.715 and 0.509. His table prints an average of 0.710, but the mean of these three values is 0.698. Each is measured on its own test clips. The gap is small on distant targets and large on close ones.

## EXP-12: the final recipe with 60 other test clips (D-22)
- **Date:** 2026-12-22
- **Commit:** notebook 02 as merged in #59 (`MODEL = "yolo11n"`, `RUN_NAME = "yolo11n_s2_paper"`, `TIME_H = 1.313`, `FINAL = True`, `STOP_EPOCH = 6`), entered by hand in the Kaggle notebook from part 8 of the build guide
- **Where:** Kaggle notebook `irdds-02-training`, one Tesla T4
- **Data:** 41,009 training frames from the 298 clips that are not in `configs/splits/test_paper.txt`: every 2nd frame of 244 clips (38,159) and every 6th of the 54 old validation clips (2,850). The labels are those from before D-23: 40,225 boxes, and 784 frames (1.9 %) that show a target but have an empty label file.
- **Settings:** the same as EXP-11. `args.yaml` differs only in `time`, `name` and `save_dir`.
- **Training time:** 6 epochs in 1,978 s, about 330 s per epoch, then the notebook stopped the run as planned.
- **Files:** `results/training/yolo11n_s2_paper/` (same files as EXP-11). Its curves and validation scores are measured on clips the model trained on, so they say nothing about new clips.
- **Model:** `last.pt` (epoch 6). SHA-256 starts with `9684368e07f6`.
- **Metrics:** the test scores follow.
- **Observations:** the training box loss at epoch 6 is 1.426 (EXP-11: 1.441, EXP-08: 1.429), so the run repeated the same schedule.

## Second test set: EXP-12 on 60 clips with Svanström's mix of classes and distances (D-22, D-23)
- **Date:** 2026-12-22. Scored once. The clips, the thresholds and the counting rule were fixed in D-22 before the run.
- **Where:** `src/score.py` on a CPU in the Claude session (4-core Xeon 2.1 GHz). A second script, written apart from it, gives the same F1 scores.
- **Labels:** the false alarms of this test showed that our label files missed targets (D-23). They were corrected after the first score was seen, so both scores are given. The corrected labels make the fair comparison, because they are all the labels Svanström published. The drone scores are the same with both.
- **Files:** rows with `run = EXP-12 (test_paper)` in `results/f1_per_distance.csv` and `results/metrics_overall.csv`. In the column `labels`, `one per frame` means before D-23 and `all targets` after it. The rows with `all targets` also cover the eight earlier models on the first test set.

**F1 per distance bin**, every box counted, confidence 0.5, IoU 0.5:

| Model | Test clips | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv2 (Svanström) | his 60 | 0.8844 | 0.7785 | 0.6175 | 0.7601 | 0.8971 | 0.8468 | 0.6105 | 0.7848 |
| **EXP-12** | second set, 60 | 0.8095 | 0.8361 | 0.7104 | **0.7853** | 0.7407 | 0.9336 | 0.9102 | **0.8615** |
| EXP-12, labels before D-23 (the first score) | second set, 60 | 0.7696 | 0.8057 | 0.7035 | 0.7596 | 0.7407 | 0.9336 | 0.9102 | 0.8615 |
| Final model (EXP-11) | first set, 54 | 0.5081 | 0.6141 | 0.5516 | 0.5579 | 0.3389 | 0.8626 | 0.3980 | 0.5332 |

**The other numbers D-22 asks for**, EXP-12 on the second test set:

| Number | Labels before D-23 | All targets | YOLOv2 |
|---|---|---|---|
| Mean F1, all classes, confidence 0.40 | 0.7752 | 0.7983 (0.7984 before the correction in D-25) | |
| Mean F1, drones, confidence 0.30 | 0.8867 | 0.8867 | |
| Mean F1, all classes, one box per frame, confidence 0.5 | 0.7817 | | |
| Mean F1, drones, one box per frame, confidence 0.5 | 0.8615 | | |
| mAP50: close / medium / distant / mean | 0.677 / 0.831 / 0.600 / 0.703 | 0.739 / 0.870 / 0.613 / 0.741 | 0.870 / 0.715 / 0.509 / 0.710 as printed (the mean of the three is 0.698) |
| Drone AP50: close / medium / distant / mean | 0.609 / 0.959 / 0.875 / 0.814 | the same | 0.87 / 0.82 / 0.51 / 0.73 |

**Standard metrics** (Ultralytics):

| Model | Test set, labels | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|---|
| **EXP-12** | second, all targets | 0.801 | 0.789 | 0.785 | 0.369 | 0.853 | 0.573 | 0.829 | 0.884 |
| EXP-12 | second, before D-23 | 0.740 | 0.775 | 0.731 | 0.352 | 0.853 | 0.356 | 0.829 | 0.884 |
| Final model (EXP-11) | first, all targets | 0.630 | 0.673 | 0.642 | 0.312 | 0.738 | 0.528 | 0.675 | 0.628 |

- **Observations:**
  - **These scores are too high for new recordings** (found on 24 December, D-25). At least 48 of the 60 test clips, with all 15 drone clips, share a recording with a training clip. The third test set below has no such clip, and there YOLOv2 is not beaten.
  - **For drones, EXP-12 beats YOLOv2 on this test set:** 0.862 against 0.785. It is ahead on medium (+0.087) and distant drones (+0.300) and behind on close ones (0.741 against 0.897).
  - **Over all classes it is ahead with the corrected labels** (0.785 against 0.760) and level with the first ones (0.7596 against 0.7601).
  - **How much the clips matter:** drawing the five clips of every group again with replacement, 5,000 times, gives a 95 % range of 0.78 to 0.94 for drones and 0.73 to 0.84 over all classes. The draw is above YOLOv2's score in 96.5 % of the cases for drones and in 85 % over all classes. YOLOv2's own score depends on its clips in the same way, which cannot be computed.
  - **No drone box is away from a drone.** All 736 drone boxes lie on one: 655 are right and 81 have an IoU between 0.2 and 0.5. No airplane, bird or helicopter is called a drone. The model draws a drone box in 736 of the 786 drone frames.
  - **Close drones lose on the size of the box.** In 54 of the 79 missed close frames there is a box on the drone, but it is about 1.5 times as wide as the label (IR_DRONE_024) or 0.6 to 0.7 times (095, 129).
  - **The other classes:** three distant airplanes of a few pixels (IR_AIRPLANE_040, 057, 058) are called birds in 137 of 159 frames, and IR_HELICOPTER_049 is missed in all 55 frames, as on the first test set.
  - **The choice of test clips moves the drone score by 0.33** with the same recipe, more than any model or setting we tried. Every drone clip of the second set shows a camera view that 16 to 49 training clips show too, and none shows the field that decides the first set (D-20). The draw was random: on average it would hold 1.6 clips of the field, and none in 16 % of the draws. So the second test says how the model does in places it knows, the first how it does in a new place.
  - **Still not the same test as Svanström's:** he chose "five representative videos" for each group and does not list them, ours are random; he trained on 120 clips and we on 298; and we score every 6th frame.

## EXP-13: the recipe of EXP-12 on a new split by whole recordings (D-25)
- **Date:** 2026-12-24
- **Commit:** `notebooks/06_new_split.ipynb` as merged in #68 (`RUN = "yolo11n_new_split"`, `TIME_H = 1.151`, `STOP_EPOCH = 6`)
- **Where:** Kaggle notebook `irdds-06-new-split`, one Tesla T4
- **Data:** 35,963 training frames with 37,147 boxes from 266 clips, 7 of them only in part: every 2nd frame, and every 6th of the first validation clips. No recording is in both training and test. The labels are the corrected ones (D-23).
- **Settings:** the same as EXP-12. `args.yaml` differs only in `data`, `time`, `name` and `save_dir`.
- **Training time:** 6 epochs in 1,757 s, about 293 s per epoch, then the notebook stopped the run as planned.
- **Files:** `results/training/yolo11n_new_split/` (same files as EXP-12). Its curves and validation scores are measured on clips the model trained on, so they say nothing about new clips.
- **Model:** `last.pt` (epoch 6). SHA-256 starts with `6b291955be2e`.
- **Metrics:** the test scores follow.
- **Observations:** the training box loss at epoch 6 is 1.436 (EXP-12: 1.426, EXP-11: 1.441), so the run repeated the same schedule.

## Third test set: EXP-13 on 84 clips from recordings that training never saw (D-25)
- **Date:** 2026-12-24. Scored once, at 20:50 in Istanbul. The split, the thresholds and the counting rule were fixed in D-25, which was merged before (#68, 20:23).
- **Where:** `src/score.py` on a CPU in the Claude session (4-core Xeon 2.3 GHz). COCOeval of `pycocotools`, an outside program, gives the same F1 scores from the same boxes. `notebooks/07_score_new_split.ipynb` repeats the score on Kaggle.
- **Labels:** the corrected ones (D-23): 4,233 targets in 4,207 frames.
- **Files:** rows with `run = EXP-13 (test_recordings)` in `results/f1_per_distance.csv` and `results/metrics_overall.csv`. Clips: `configs/splits/parts.csv`, `use = test`.

**F1 per distance bin**, every box counted, confidence 0.5, IoU 0.5:

| Model | Test clips | All: close | All: medium | All: distant | All: mean | Drone: close | Drone: medium | Drone: distant | Drone: mean |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv2 (Svanström) | his 60 | 0.8844 | 0.7785 | 0.6175 | 0.7601 | 0.8971 | 0.8468 | 0.6105 | 0.7848 |
| **EXP-13** | third set, 84 | 0.4148 | 0.6144 | 0.5531 | **0.5274** | 0.8401 | 0.7320 | 0.6943 | **0.7555** |
| EXP-12 | second set, 60 | 0.8095 | 0.8361 | 0.7104 | 0.7853 | 0.7407 | 0.9336 | 0.9102 | 0.8615 |
| Final model (EXP-11) | first set, 54 | 0.5081 | 0.6141 | 0.5516 | 0.5579 | 0.3389 | 0.8626 | 0.3980 | 0.5332 |

**The counts behind it**, right boxes / wrong boxes / missed targets:

| Class | Close | Medium | Distant |
|---|---|---|---|
| Airplane | 29 / 90 / 181 | 213 / 35 / 52 | 82 / 2 / 179 |
| Bird | 6 / 24 / 188 | 59 / 142 / 124 | 181 / 102 / 80 |
| Drone | 218 / 38 / 45 | 781 / 246 / 326 | 226 / 65 / 134 |
| Helicopter | 86 / 10 / 169 | 190 / 69 / 221 | 84 / 109 / 379 |

**The other numbers D-25 asks for:**

| Number | EXP-13 | YOLOv2 |
|---|---|---|
| Mean F1, all classes, confidence 0.40 | 0.5846 | |
| Mean F1, drones, confidence 0.30 | 0.7793 | |
| mAP50: close / medium / distant / mean | 0.467 / 0.531 / 0.537 / 0.512 | 0.870 / 0.715 / 0.509 / 0.710 as printed (the mean of the three is 0.698) |
| Drone AP50: close / medium / distant / mean | 0.783 / 0.619 / 0.586 / 0.663 | 0.87 / 0.82 / 0.51 / 0.73 |
| Mean F1, drones, 95 % of 5,000 draws of the test clips | 0.64 to 0.85 | |
| Mean F1, all classes, 95 % of 5,000 draws of the test clips | 0.44 to 0.60 | |

**Two ways to calculate the AP.** The mAP50 per distance bin comes from `average_precision()` in `src/metrics.py`, because
Ultralytics does not separate the bins. The standard metrics below come from Ultralytics, which smooths the precision curve
and puts a gray border around the pictures. The two are therefore not directly comparable. It is not known if Svanström
calculated his values in exactly the same way.

**Standard metrics** (Ultralytics):

| Model | P | R | mAP50 | mAP50-95 | AP50 airplane | AP50 bird | AP50 drone | AP50 helicopter |
|---|---|---|---|---|---|---|---|---|
| **EXP-13** | 0.662 | 0.682 | 0.633 | 0.293 | 0.620 | 0.449 | 0.808 | 0.656 |

**The 19 clips that are in the second and in the third test set** (920 frames), targets with a right box:

| Class | Clips | Targets | EXP-12, trained with the same recordings | EXP-13, trained without them |
|---|---|---|---|---|
| Airplane | 4 | 188 | 181 (96 %) | 73 (39 %) |
| Bird | 2 | 66 | 61 (92 %) | 2 (3 %) |
| Drone | 5 | 262 | 220 (84 %) | 155 (59 %) |
| Helicopter | 8 | 411 | 381 (93 %) | 187 (45 %) |
| All | 19 | 927 | 843 (91 %) | 417 (45 %) |

- **Observations:**
  - **YOLOv2 is not beaten.** For drones EXP-13 gets 0.755 against 0.785, and over all classes 0.527 against 0.760. It is ahead on distant drones (0.694 against 0.611) and behind on close (0.840 against 0.897) and medium ones (0.732 against 0.847).
  - **For drones the test does not decide which model is better.** The draws of the clips are above YOLOv2's score in 32 % of the cases for drones and in none over all classes. All 33 drone clips come from one place and one afternoon, so the real range is wider than the draws show.
  - **Shared recordings raise a score.** In the same 19 clips, EXP-12 finds 91 % of the targets and EXP-13 45 %. This was compared after the scores were known. The two models also differ in the number of training clips (298 and 266) and in the labels, so a part of the difference can have other causes.
  - **Drones lose on the size of the box.** 1,225 of the 1,730 drones have a right box. In 331 of the other 505 frames the box is on the drone but has an IoU between 0.2 and 0.5, and 323 of these boxes are too large. In 136 frames no box reaches confidence 0.5, and in 38 the drone gets another class.
  - **The other classes lose on the class and the confidence.** 37 % of the 2,503 airplanes, birds and helicopters have a right box. 21 % have a box of another class, most often a helicopter called a bird (170 frames), and 24 % have a right box with a confidence between 0.25 and 0.5.
  - **Few recordings are a likely reason.** The 22 helicopter test clips are one recording, and the 31 helicopter training clips come from five others. The 5 close airplane test clips show the menu text of the camera, which no training clip does (D-25).
  - **This is not a test of new places.** At least 57 of the 84 test clips, with all drone clips, show a place that a training clip also shows (D-25).
  - **Still not the same test as Svanström's:** he does not list his test clips, and it is not known if they share recordings with his training clips. He trained on 120 clips and we on 266.
