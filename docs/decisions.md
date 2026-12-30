# Decisions

Every important choice, with its reason. The report's methodology section is built from these entries.

## D-01: Software only, no hardware
- **Date:** 2026-12-04
- **Decision:** Build and evaluate the detector in software on recorded thermal video. No thermal camera, drone, Raspberry Pi or Jetson.
- **Why:** Less than a month to the final presentation and a cloud-only budget. A public, labelled thermal dataset lets the detector be trained and compared with published results without hardware.
- **Alternatives rejected:** Buying a thermal camera and drone (cost, delivery time, flight permits); embedded deployment on Raspberry Pi 5 or Jetson Nano (no time to integrate).
- **Related issue:** #3

## D-02: Halmstad drone-detection dataset, thermal IR subset
- **Date:** 2026-12-05
- **Decision:** Use the 365 IR videos of the Halmstad dataset (Svanström et al. 2021): 320 × 256 pixels, four classes (airplane, bird, drone, helicopter), each clip tagged close, medium or distant.
- **Why:** It is public and fully labelled, it includes drone look-alikes, and its distance bins allow a direct comparison with the authors' YOLOv2 results (Svanström et al. 2020).
- **Alternatives rejected:** The visible-light videos (outside the thermal scope); other thermal drone datasets without distance tags or a published baseline on the same data.
- **Related issue:** #8

## D-03: Split by whole clips, never by single frames
- **Date:** 2026-12-05
- **Decision:** Assign whole clips to train, validation and test (70 / 15 / 15 %), inside each (class, distance bin) group. Within a group, clips are sorted by number and cut into contiguous blocks: the first go to train, then validation, the last to test. Result: 250 / 54 / 54 clips. A check stops the notebook if any clip is in two sets.
- **Why:** Neighbouring frames are almost identical. A frame-level split would put near-copies of training frames in the test set and inflate the scores. Neighbouring clip numbers were cut from the same recording, so contiguous blocks keep them in the same set. Splitting per group gives every set all classes and distances.
- **Alternatives rejected:** Random frame-level split (leakage); random clip-level split (neighbouring clips from one recording could land in train and test).
- **Related issue:** #18
- **Correction (2026-12-22):** The blocks keep neighbouring clips together only inside one class and distance group, so clips from one recording can still land in different sets. See D-20.

## D-04: Models YOLO26n, YOLO11n and YOLOv8n
- **Date:** 2026-12-05
- **Decision:** Fine-tune three nano YOLO models from COCO weights with identical settings (Ultralytics 8.4.227). YOLO26n is the main model; YOLO26s is optional if GPU time allows.
- **Why:** Nano models are small enough to reach at least 10 FPS on a CPU-only laptop. Comparing three generations under the same settings shows what newer architectures gain. YOLO26 exports without a separate NMS step, which simplifies the CPU demo.
- **Alternatives rejected:** Re-implementing the paper's YOLOv2 (outdated; its published numbers are used as the baseline instead); larger models (too slow on a laptop CPU).
- **Related issue:** #21, #22

## D-05: Evaluate F1 per distance bin with Svanström's protocol
- **Date:** 2026-12-05
- **Decision:** Besides mAP, report precision, recall and F1 per distance bin at confidence 0.5 and IoU 0.5, as in Svanström et al. (2020). Their YOLOv2 IR result is the baseline: F1 0.8845 close, 0.7786 medium, 0.6176 distant, mean 0.7601.
- **Why:** It is the only published result on the same data, and it shows how accuracy drops with distance.
- **Alternatives rejected:** mAP only (no published number to compare with on this dataset).
- **Correction (2026-12-22):** We counted one box per frame, the most confident, but Svanström counts every box. The journal version of his paper also has mAP values. See D-22.
- **Related issue:** #26

## D-06: Compute on Kaggle, with Google Colab as backup
- **Date:** 2026-12-05
- **Decision:** Train on Kaggle Notebooks (free, GPU T4 x2, about 30 GPU hours a week). Use Google Colab Pay As You Go as the backup. Data preparation (notebook 01) runs on Kaggle's CPU so GPU hours are kept for training.
- **Why:** The laptop has no GPU. Kaggle is free, keeps a notebook's output files between runs, and can run a committed notebook in the background.
- **Alternatives rejected:** Training on the laptop CPU (far too slow); paid cloud GPU instances (cost).
- **Related issue:** #12

## D-07: One random seed, 0, everywhere
- **Date:** 2026-12-05
- **Decision:** Use seed 0 for training and for any random sampling, such as the label check figure. Shared settings are in `configs/settings.yaml`.
- **Why:** Anyone can repeat a run and get the same result.
- **Alternatives rejected:** No fixed seed (results not reproducible).
- **Related issue:** #15

## D-08: Exclude the seven multi-target clips
- **Date:** 2026-12-05
- **Decision:** Leave out IR_BIRD_007, IR_BIRD_038 and IR_DRONE_143 to IR_DRONE_147. 358 clips remain.
- **Why:** These clips have several targets per frame, and their labels decode to no boxes. Kept as empty background frames, they would teach the model to ignore real targets.
- **Alternatives rejected:** Keeping them as background (wrong labels); labelling them by hand (no time).
- **Correction (2026-12-22):** The labels are fine: two targets in every frame. Our reader took them for empty frames. The clips stay out so that the split does not change. See D-23.
- **Related issue:** #16

## D-09: Keep every 6th frame
- **Date:** 2026-12-05
- **Decision:** Extract every 6th frame (30 fps down to 5 fps): 18,811 frames in total.
- **Why:** Neighbouring frames are near-duplicates and add little. Fewer frames make each training epoch about 6 times faster.
- **Alternatives rejected:** All frames (about 110,000 near-duplicate images, much slower training); every 30th frame (too few examples of rare classes and distances).
- **Related issue:** #16

## D-10: Map labels to frames proportionally
- **Date:** 2026-12-05
- **Decision:** For frame i of a video with N frames and L labels, use label j = min(round(i × L / N), L − 1).
- **Why:** In 83 clips the label list is a little longer or shorter than the video. Stretching the labels evenly keeps boxes on their targets, which was checked by eye on random frames.
- **Alternatives rejected:** Matching by index (boxes drift off the target towards the end of the clip); dropping these clips (loses 83 clips).
- **Correction (2026-12-22):** Wrong. Every label file has one row per video frame; our reader lost rows. Replaced by D-23.
- **Related issue:** #17

## D-11: Shift MATLAB boxes by half a pixel
- **Date:** 2026-12-05
- **Decision:** Convert boxes with x − 0.5 and y − 0.5 before scaling to YOLO format.
- **Why:** MATLAB counts pixels from 1, Python and YOLO from 0.
- **Alternatives rejected:** No shift (boxes off by half a pixel, which matters for targets only 3 to 5 pixels wide).
- **Related issue:** #17

## D-12: Give every model the same training time, not the same epoch count
- **Date:** 2026-12-06
- **Decision:** Train each model for 1.25 hours on one Kaggle T4 (`time=1.25` in Ultralytics), with `patience=15` for early stopping. Ultralytics measures the first epoch and refits the number of epochs to fill the time.
- **Why:** Equal compute makes the comparison of YOLO26n, YOLO11n and YOLOv8n fair, keeps the three runs to about 4.5 of the 30 weekly GPU hours, and lets the learning-rate schedule finish exactly at the limit instead of being cut off.
- **Alternatives rejected:** A fixed epoch count (equal passes over the data, but slower models use more GPU time and the run length is unknown in advance); training until convergence (unknown length, too much GPU time).
- **Related issue:** #20, #21, #22

## D-13: Evaluate the early-stopped runs now, re-run all three with early stopping off afterwards
- **Date:** 2026-12-07, before any model was scored on the test set
- **Decision:** Notebook 03 evaluates the `best.pt` files of EXP-02 to EXP-04 as they are. After that, all three models are trained again with `PATIENCE = 0` (early stopping off in Ultralytics 8.4.227) and nothing else changed, logged as EXP-05 to EXP-07, and evaluated with the same notebook 03. The report shows both sets of runs.
- **Why:** Early stopping ended EXP-02 to EXP-04 after 39 to 57 of the 75 minutes, before the last low-learning-rate, mosaic-off epochs, so the runs did not use the equal budget that D-12 intended. The re-run is fixed now, before seeing test results, so the test set is never used to choose training settings.
- **Alternatives rejected:** Re-running before notebook 03 (delays the evaluation by about 4 GPU hours of runs); keeping only the early-stopped runs (the comparison would rest on unequal training time).
- **Related issue:** #21, #22, #25, #51

## D-14: Continue with YOLO11n (EXP-06) for the improvement steps
- **Date:** 2026-12-08
- **Decision:** The steps that follow the re-runs (more frames, extra data, bigger model, final training on train + validation) use YOLO11n with the settings of EXP-06 as the starting point. YOLO26n and YOLOv8n are not trained again. This replaces D-04's choice of YOLO26n as the main model.
- **Why:** The choice is made on the validation set only, with the measure the project is judged by: mean F1 over the three distance bins and all 4 classes, Svanström's protocol (confidence 0.5, IoU 0.5, image size 640). YOLO11n from EXP-06 scores 0.606; every other run scores 0.458 to 0.512. It also has the best validation mAP50 (0.598) and mAP50-95 (0.290) of the full-time runs. Training only one model saves about 2.5 GPU hours per step.
- **Alternatives rejected:** YOLO26n, the main model so far (validation F1 0.512); YOLO11n from EXP-03, which has the best drone-only validation F1 (0.818 against 0.757) but a lower F1 over all classes (0.471); ranking by test-set results, which would use the test set to choose a model and which moved by up to 0.17 mAP50 between two runs of the same model.
- **Open point:** YOLO11n needs 6.4 GFLOPs against 5.4 for YOLO26n, and its laptop speed is not measured yet (#28). If it falls below 10 FPS, the demo uses image size 320 or an ONNX/OpenVINO export.
- **Related issue:** #51, #22, #28

## D-15: Train on every 2nd frame, keep val and test at every 6th
- **Date:** 2026-12-20
- **Decision:** Notebook 01 keeps every 2nd frame of the training clips (30 fps down to 15 fps: 39,050 frames) and every 6th frame of the validation and test clips (2,850 and 2,857 frames, the same files as before). This changes D-09 for the training clips only. The next steps start from EXP-08 (YOLO11n on these frames) and are measured against its validation scores: all-class mean F1 0.601, drone-only mean F1 0.817.
- **Why:** In EXP-08 the all-class mean F1 on the validation set tied with EXP-06 (0.601 against 0.606), while drone-only mean F1 rose from 0.757 to 0.817, with higher F1 for close and distant drones. Drones are the class the system is built for. Keeping val and test at every 6th frame keeps their scores comparable with every earlier run. The stride-6 training frames are a subset of the stride-2 ones (13,104 of the 39,050), so no frame changed split.
- **Alternatives rejected:** Going back to every 6th frame for training: the plan's rule (keep a change only if the all-class mean F1 rises) was missed by 0.005, which is small next to run-to-run differences, and epochs are 3 times faster there. Every frame for training: still more near-duplicates and about 6 times the stride-6 epoch time.
- **Cost:** An epoch takes about 316 s instead of 110 s, so a 1.25 h run fits 15 epochs instead of 41. The dataset zip grows from 395 MB to about 895 MB.
- **Related issue:** none; step 2 of the improvement plan that follows #51

## D-16: Judge each change by drone-only F1, with a guard on all-class F1
- **Date:** 2026-12-20
- **Decision:** From EXP-09 on, a change is kept if the drone-only mean F1 on the validation set (Svanström's protocol: strongest box per frame, confidence 0.5, IoU 0.5, image size 640) rises above that of the run it builds on, and the all-class mean F1 drops by no more than 0.02. A bigger model (YOLO11s), which needs twice the training time, must raise the drone-only F1 by at least 0.03. The baseline is EXP-08: drone-only 0.817, all-class 0.601. The model still trains on all 4 classes. The report and the paper give both numbers on the test set against YOLOv2: drone-only 0.7848, all-class 0.7601. The rule was set before the EXP-09 result was seen, and replaces the all-class rule of the improvement plan.
- **Why:** The system's job is to detect drones. Drone-only F1 already counts every bird, airplane or helicopter that is called a drone as a false alarm, and every drone called something else as a miss (`counts()` in `src/metrics.py`), so it measures what the system is for. The other classes stay in training: they show the model what is not a drone. The guard keeps the comparison with Svanström's main table, the 4-class average, from getting worse unnoticed. EXP-08 also passes this rule (drone-only 0.757 to 0.817, all-class -0.005), so D-15 stands.
- **Alternatives rejected:** All-class mean F1 alone (the old rule), which weighs mix-ups between airplanes and birds as much as missed drones; drone-only F1 with no guard, which could hide a collapse of the other classes that a paper comparing with Svanström's main table would have to report; a one-class drone model, which would change the dataset and every earlier run and lose the all-class comparison.
- **Related issue:** none; the improvement plan

## D-17: Do not add the Anti-UAV videos to the training set
- **Date:** 2026-12-20
- **Decision:** The next runs and the final model train on the Halmstad frames only (the 39,050 stride-2 training frames of D-15). Notebook 02 keeps the `EXTRA_DATA` option, and every run after EXP-09 sets `EXTRA_DATA = False` in its first cell (the notebook does not read `configs/train.yaml`). Notebook 04 stays in the repository as the record of EXP-09.
- **Why:** EXP-09 failed both parts of D-16, which was set before its result was seen: drone-only mean F1 on the validation set fell from 0.817 to 0.804, and all-class mean F1 fell to 0.559, below the floor of 0.581.
- **Alternatives rejected:** Keeping it because its drone F1 at the best confidence threshold is higher (0.846 against 0.833), which would change the rule after seeing the result; more frames per Anti-UAV video, which mostly repeat the same scenes, as EXP-08 showed for Halmstad; only the small Anti-UAV drones, of which there are too few (4 frames under 5 px wide, 772 at 5 to 15 px).
- **Related issue:** none; step 3 of the improvement plan

## D-18: Do not use YOLO11s
- **Date:** 2026-12-22
- **Decision:** The final model stays YOLO11n (D-14). YOLO11s (EXP-10) is not kept, and YOLO11m is not trained.
- **Why:** EXP-10 failed both parts of D-16, which was set before its result was seen: on the validation set, `best.pt` (epoch 4) reached a drone-only mean F1 of 0.402 (it needed 0.847) and an all-class mean F1 of 0.418 (floor 0.581). Its `last.pt` (epoch 18) reached 0.774 and 0.585, still short on drones. The plan trains YOLO11m only if YOLO11s passes.
- **Alternatives rejected:** Keeping YOLO11s for its drone F1 at the best validation threshold (0.873 at confidence 0.25, against 0.833 at 0.20 for EXP-08), which would change the rule after seeing the result; a longer YOLO11s run: after 18 epochs its `last.pt` stays below 0.847 at every threshold (best 0.793, at 0.25).
- **Related issue:** #23

## D-19: Final run: EXP-08 on the training and validation clips, stopped after epoch 6
- **Date:** 2026-12-22
- **Decision:** The final model is `last.pt` of one run with EXP-08's settings (YOLO11n, the stride-2 training frames, seed 0) on the training and validation clips together (41,900 frames), stopped after epoch 6 (`FINAL = True`, `STOP_EPOCH = 6` in notebook 02). `TIME_H = 1.34`, EXP-08's 1.25 h scaled by the 7 % more frames, keeps the learning rate at each epoch close to EXP-08's. The model is scored once on the test set with Svanström's protocol at confidence 0.5, and beside that at the thresholds EXP-08's validation set chose: 0.20 for drone-only and 0.05 for all-class F1. This is set before the final run and before any test result.
- **Why:** With the validation clips in training, no validation set is left to choose an epoch. In EXP-08 the validation score peaked at epoch 6 of 15 and then fell (drone-only F1 0.817 for `best.pt`, 0.747 for `last.pt`). Repeating EXP-08's schedule and stopping at its best epoch gives the model the validation set chose, trained on 54 more clips.
- **Alternatives rejected:** A fixed `EPOCHS = 6` with no time limit, which changes the learning-rate schedule (down to 1 % of its start by epoch 6) and turns mosaic off for epochs 4 to 6, a recipe never checked on validation; a full 1.34 h run, whose `last.pt` would overfit as in EXP-08; EXP-08's `best.pt` as the final model, which leaves out the 2,850 validation frames.
- **Related issue:** none; step 6 of the improvement plan

## D-20: Keep the test set although its scenes also appear in training, and measure the effect
- **Date:** 2026-12-22, before the final model's test score
- **Decision:** No new split. The final test score is reported together with the fact that every test drone clip shows a scene that a training or validation clip also shows. To measure how much this matters, EXP-08's `best.pt` (the same recipe, trained without the validation clips) is also scored once on the test set, after the final model. That score decides nothing: the final model stays the one of D-19.
- **Why:** D-03 cuts the clips into blocks inside each class and distance group, so clips from one recording can land in different sets. Of the 23 test drone clips, 9 (IR_DRONE_122, 127 to 132, 136 and 137; 479 of the 1,209 test drone frames) show the tree line of training clips 123 and 124. The other 14 (138 to 141 and 148 to 157; 730 frames) show the field with the pole of validation clip 142. No model before the final run trained on the field; the final run trains on the 51 frames of clip 142. The flights differ, but the camera view and the background are the same, so the test score says more about new flights than about new places.
  - Grouped by camera view (correlation of the median frames, checked by eye), the 152 drone clips show only 6 views. Clips per view in training / validation / test: 18 / 0 / 0, 33 / 0 / 0, 4 / 0 / 0, 49 / 5 / 0, 2 / 17 / 9 (the tree line; the view before it shows the same trees from nearby) and 0 / 1 / 14 (the field with the pole).
  - So 22 of the 23 validation drone clips share a view with training clips, but 14 of the 23 test clips do not. The validation drone F1 is therefore optimistic. This fits the drop from validation to test of the earlier runs: EXP-06 has a drone-only mean F1 of 0.757 on the validation set and 0.381 on the test set, both at confidence 0.5.
- **Alternatives rejected:** A new split by scene, which would change the test set after the baselines were scored and would need every run again; leaving clip 142 out of the final run, which would change D-19's recipe after it was set and still leave the tree line in training.
- **Related issue:** none; found while writing the report

## D-21: Keep the final model and its first test score as the result
- **Date:** 2026-12-22, after the final model's test score
- **Decision:** EXP-11 is the final model and its score the final result: on our 54 test clips, a drone-only mean F1 of 0.501 and an all-class mean F1 of 0.553, against 0.785 and 0.760 for YOLOv2 on Svanström's clips. No further training run and no second test set. The README, the demo and the report use EXP-11.
- **Why:** The test set was fixed before the first run (D-03), the recipe was chosen on the validation set, and the final model was scored once, so nothing was tuned to the test clips. The score comes with its main cause: 14 of the 23 drone test clips show a place that training barely shows (D-20), and 375 of the 505 missed drone frames are in those clips (`docs/notes/error-analysis.md`).
- **Alternatives rejected:** One more run with the same recipe on a split made like Svanström's: 60 test clips, 5 picked at random from each class and distance group. He keeps whole clips apart but does not mention recordings, so his test clips very likely share recordings with his training clips, and that test would be closer to his. It would also be a second test set chosen after seeing the first score.
- **Related issue:** none; step 6 of the improvement plan

## D-22: One more run, on a test split like Svanström's, scored the way he scores
- **Date:** 2026-12-22, after the final model's test score and before the new run
- **Decision:** This changes D-21: one more training run (EXP-12) with a second test set. EXP-11 and its first test score stay in the results, and both scores are reported whatever the new one says.
  - **Test clips:** 60, 5 from each class and distance group, picked at random (seed 0) and listed in `configs/splits/test_paper.txt` (the MD5 of the sorted names starts with `9bcda259`). The old validation clips were left out of the draw, because they chose the recipe. The other 298 clips are for training.
  - **Recipe:** D-19 unchanged: YOLO11n, every 2nd frame, stopped after epoch 6, `last.pt`. `TIME_H = 1.313` is EXP-08's 1.25 h scaled to 41,009 frames.
  - **Score:** once, and every box with confidence 0.5 or more counts. A box is right if its class is right and its IoU with the label is at least 0.5. If several boxes are right on the same target, only the one with the highest IoU is used. Every other box is a false alarm. The main numbers are the drone-only and all-class mean F1, against 0.785 and 0.760 for YOLOv2.
  - **Beside it:** the same rule at confidence 0.30 (drones) and 0.40 (all classes), EXP-08's best values on the validation clips under this rule; the rule used until now (one box per frame, the most confident); and the mAP50 per distance bin, which he reports in the journal version (Table 5: 0.870 close, 0.715 medium, 0.509 distant, mean 0.710). `src/score.py` computes all of them.
- **Why:** The first test set is much harder than Svanström's (D-20, D-21), so it cannot show how the model compares with YOLOv2. Reading his papers again also showed that our scoring rule was not his:
  - He computes precision with MATLAB's `bboxPrecisionRecall`, which divides by all the boxes the detector draws. We counted one box per frame. His Figure 12 ([journal version](https://arxiv.org/abs/2207.01927)) confirms it: his mean F1 falls from 0.76 at threshold 0.5 to 0.46 at 0.1. With one box per frame it could not fall much below his recall at 0.5, which is 0.72. His sentence about "the strongest" box, the one with the highest IoU, is about several boxes on the same object.
  - This was found after the final model's test score was seen. Under his rule EXP-11 gets 0.533 for drones instead of 0.501, and 0.555 over all classes instead of 0.553, so YOLOv2 stays ahead on the first test set.
  - Two differences stay. His test clips are "five representative videos" of each group (his thesis, section 3) and he does not list them; ours are random. He trained on 120 clips, we train on 298.
- **Alternatives rejected:** Counting only the box with the highest IoU in each frame, another way to read his sentence: it needs the label to pick the box, it hides false alarms (EXP-11 would get 0.813 for drones at confidence 0.05), and it does not fit his Figure 12. Training on 120 clips as he did: it would separate the effect of the model from that of the data, but the recipe was never checked on so few clips.
- **Related issue:** none

## D-23: Read every target of a frame, and score all models again
- **Date:** 2026-12-22, after EXP-12's first score
- **Decision:** Notebook 01 reads the label files with its own `read_labels()` instead of `load_groundtruth()` of `mcos-decoder`. Each frame gets all its targets, each with its own class, and label row i belongs to video frame i. This replaces D-10. The seven clips of D-08 stay out, so the clips of every set stay the same. All models are scored again with the full labels on both test sets; the earlier scores stay in the tables (column `labels`). EXP-01 to EXP-12 were trained on the old labels and are not trained again.
- **Why:** On IR_BIRD_027, EXP-12's false alarms were real birds without a label. A label file has one row per frame with one table of boxes per class. `load_groundtruth()` takes a table of two boxes for an empty frame and skips the rows with three or more, so targets went missing and the later boxes landed on the wrong frames. Read in full, all 365 files have exactly one row per video frame; with the old reader 85 did not, and D-10 stretched the labels to hide it. In eight clips checked by eye, every box sits on its target.
- **What was wrong:** 18 of the 358 clips (15 bird, 3 drone) have frames with 2 to 7 targets. In 2,817 of the 111,922 video frames the label was missing or off the target (IoU below 0.5), 2,516 of them in bird clips. In the drone clips 096, 101 and 104 a passing bird was read as a drone.
- **Effect:**
  - **Test:** no drone score changes. The all-class mean F1 goes from 0.760 to 0.785 for EXP-12 and from 0.555 to 0.558 for EXP-11.
  - **Validation:** every choice stays the same (one box per frame, confidence 0.5). EXP-06 is still the best of the six baselines over all classes (0.618; the others 0.461 to 0.525, D-14). Drones / all classes: EXP-08 0.851 / 0.612, EXP-06 0.788 / 0.618 (D-15), EXP-09 0.840 / 0.577 (D-17), EXP-10 0.423 / 0.438 (D-18).
  - **Training:** about 2 % of the training frames of EXP-11 and EXP-12 show birds but were labelled as empty.
- **Alternatives rejected:** Keeping the old labels as the main result: they are wrong, and Svanström scored on all his labels. Scoring only EXP-12 again: a correction has to reach every model and both test sets.
- **Related issue:** #16, #17

## D-24: Train again without the recordings of the second test (replaced by D-25, never scored)
- **Date:** 2026-12-23, replaced on 2026-12-24
- **Decision:** EXP-13 was planned with the 60 test clips of D-22. Every training clip from the same recording as a test clip had to stay out, which left 176 of the 298 training clips. The recordings were found by comparing the last picture of a clip with the first picture of the next one.
- **Why:** The review of the report found that 22 of the 60 test clips of EXP-12 continue straight from or into a training clip. With a wider search, which also follows a camera that moved, the number was 43. The model can know their place and flight from training, so its score may be too high.
- **Why it was replaced:** The times in the video files show that this search missed recordings. 36 of the 60 test clips would still have shared one with a training clip.
- **Related issue:** none; found in the review of the report

## D-25: A new split by whole recordings, and one training run
- **Date:** 2026-12-24, 19:45 in Istanbul, before the run. Two notes on close airplanes were added at 20:05 and 20:15, before any score was known
- **Decision:** EXP-13 is one run on a new split. Every recording is used for the test or for training, never for both. This replaces D-24. The score of EXP-13 becomes the main comparison with YOLOv2, whatever it says. The report calls its 84 test clips the third test set. EXP-12 (second test set) stays in the results as the score with shared recordings, and EXP-11 (first test set) stays the model of the demo.
  - **Files:** `src/recordings.py` finds the recordings and makes the split. `configs/splits/parts.csv` gives the recording and the use of every clip, or of every piece of a glued clip. The clip names are in `train_recordings.txt` and `test_recordings.txt` beside it. `notebooks/06_new_split.ipynb` makes the pictures and trains the model.
  - **Recordings:** Each video file stores the time of the recording it was cut from ("Media created" in Windows). This gives 50 recordings for 323 of the 358 clips. The other 35 clips were edited by the authors of the dataset, so their time is that of the edit; 26 of them are glued from several pieces. A piece belongs to a recording if both show the same picture without any shift (at least 15 matching key points, less than 1.5 pixels). 23 pieces were found this way. 5 pieces with close airplanes show the menu text of the camera, which no other clip has, and count as one recording. Its time is not known, but these pieces share at most 6 key points with any other clip, so no training clip was found that shows their place. For 39 pieces only the place is known, for 22 (0.9 % of all video frames) nothing. Recordings of one day that show the same picture without a shift count as one, so 45 are left.
  - **Rule for the test:**
    1. Whole recordings, and none with a clip of the first validation set, because those clips chose the recipe.
    2. At least 5 clips, whole or in part, of every class and distance. For close birds rule 1 leaves only 4 clips, so all 4.
    3. Of all such choices, the one that takes the fewest video frames away from training (the test recordings, and the pieces that rule 4 leaves out).
    4. A piece without a known recording is never tested. It is used for training only if no test recording was made at its place on that day.
    5. If one piece of a glued clip is in the test, its other pieces are not used. So no clip name is in both sets.
  - **Result:** exactly one choice fulfils the rule, so nothing was drawn at random. 13 recordings are in the test, 0 of them in training. The MD5 of `parts.csv` starts with `06c72407`. The notebook prints the fingerprint `6ef350d7` for the same split.

    | | Clips | Video frames | Pictures used | Boxes |
    |---|---|---|---|---|
    | Training | 266 (7 of them in part) | 82,510 (73.7 %) | 35,963 | 37,147 |
    | Test | 84 (5 of them in part) | 25,014 (22.3 %) | 4,207 | 4,233 |
    | Not used | 8, and pieces of 12 others | 4,398 (3.9 %) | 0 | 0 |

    | Test / training clips | Close | Medium | Distant |
    |---|---|---|---|
    | Airplane | 5 / 4 | 5 / 20 | 5 / 34 |
    | Bird | 4 / 6 | 5 / 13 | 5 / 39 |
    | Drone | 5 / 19 | 21 / 68 | 7 / 32 |
    | Helicopter | 5 / 8 | 8 / 12 | 9 / 11 |
  - **Training:** the recipe of EXP-12, unchanged: YOLO11n with COCO weights, 640 pixels, batch 32, seed 0, every 2nd frame (every 6th of the first validation clips), stopped after epoch 6, `last.pt`. `TIME_H = 1.151` is EXP-08's 1.25 h scaled to 35,963 pictures, so the learning rate falls as in EXP-12. The labels are the corrected ones of D-23, for training and test.
  - **Score:** once, on every 6th frame of the test clips, with the rules of D-22. Main numbers: the drone-only and the all-class mean F1, every box, confidence 0.5, IoU 0.5, against 0.785 and 0.760 for YOLOv2. Beside them: confidence 0.30 (drones) and 0.40 (all classes), the mAP50 per distance, and the 95 % range from drawing the clips again 5,000 times inside each class and distance.
  - **Correction in `match()`:** until now, `src/metrics.py` did not count a second right box on the same target, although D-22 calls it a false alarm. At confidence 0.5 no test had such a box, so no score at 0.5 changes. At 0.30 and 0.40, four of the nine tested models have one or two. Ten rows of `results/f1_per_distance.csv` change by at most 0.0016, for example EXP-12 over all classes at 0.40 from 0.7984 to 0.7983.
- **Why:** Clips of one recording show the same place and the same flight. If one is in training and one in the test, the score can be too high.
  - The count of such clips in EXP-12 grew with each better method. The test clips stayed the same 60. The review compared the last picture of a clip with the first picture of the next one and found 22. D-24 followed the scene from clip to clip and found 43. The times in the files show at least 48: the clips of one recording are often far apart in the list, or the camera was turned between them.
  - So the plan of D-24 would not have been clean: 36 of its 60 test clips, with all 15 drone clips, still share a recording with a training clip. For the first test (EXP-11) the number is 35 of 54, with all 23 drone clips.
  - 60 test clips with exactly 5 per class and distance are not possible with whole recordings. Distant drones without an old validation clip exist in only one place, filmed in two recordings with the same camera position, and these hold 33 drone clips.
- **What the score will not show:**
  - New places. At least 57 of the 84 test clips, with all 33 drone clips, show a place that a training clip also shows (12 matching key points or more). The first test (EXP-11) says more about new places.
  - A wide range of drone flights. All 33 drone test clips come from one place and one afternoon (20 March 2020, 15:20 and 15:27 UTC). Training has 18 drone clips recorded there at 15:13, and their picture is moved by only about 14 pixels.
  - Close airplanes in normal pictures. All 5 close airplane test clips show the menu text and the logo of the camera, and no training clip does. The rule left no other choice: only one other close airplane clip comes from a known recording without an old validation clip. The score for close airplanes, and with it the all-class score, can be lower for this reason.
  - The effect of shared recordings alone. EXP-12 was tested on other clips, with more training clips and with the old labels.
- **Known before the run:** 26 of the 84 test clips were also test clips of EXP-11 or EXP-12. The rule was made by counting clips and frames. No trained model has been scored on the new test set. Only a dummy (64 pictures, 5 seconds of training) went through the scoring scripts, to check that they work.
- **Alternatives rejected:** D-24, because shared recordings would stay. Scoring only 5 clips per class and distance and throwing the others away: they could not be used for training either. scikit-learn's `StratifiedGroupKFold`: it also keeps groups whole, but it does not promise clips of every class and distance in the test, and it would test on old validation clips. Several splits with one run each: stronger, but the owner chose one run.
- **Related issue:** none; found in the review of the report

## D-26: A monitor for an operator, with an alarm that a person answers
- **Date:** 2026-12-30
- **Decision:** The project gets a screen for an operator, in the new folder `interface/`. It plays the clips, another video or a camera with the model, the tracker and the settings of the demo, and it rings when an object is a drone. `demo/live_demo.py` stays as it is, as a backup.
  - **Alarm rule:** an object rings when it was called a drone in at least 8 of its last 15 frames. A frame in which it was not found counts as "no". The operator answers "Confirm drone" or "False alarm". Every alarm is saved with its time, its answer and its picture.
  - **Same object:** ByteTrack sometimes gives an object a new number. If a new track starts within 1 second and less than 1/8 of the picture width from a lost object, it is the same object and keeps its answer, so one drone does not ring twice.
  - **Program:** a Python program on the laptop that shows a page in a window of its own. It needs three more packages (`requirements-interface.txt`). Only the laptop itself can open the page, and it needs no internet. If the laptop is slower than the video, frames are skipped.
- **Why:** The advisor suggested an interface. The demo draws boxes, but it does not say when there is a drone, and it keeps no record. A box in one frame can be wrong, so the alarm looks at 15 frames.
- **How the rule was chosen:** on the 54 validation clips, with the model of EXP-08, which did not train on them. Eight values between 1 and 15 of 15 frames were tried. All of them ring in all 23 drone clips. With 1, 3 or 5 of 15 frames, 5 of the 31 other clips ring wrongly, with 8 to 15 it is 4. So 8 is the smallest value tried with 4 wrong clips, and it costs 7 frames (0.23 s). Then the rule was checked once on the first test set with the final model (`interface/check_alarm.py`; every clip is in `results/alarm_val.csv` and `results/alarm_test.csv`):

    | Clips | Drone clips that ring | Other clips that ring wrongly | Median time until it rings | Slowest |
    |---|---|---|---|---|
    | 54 validation clips | 23 of 23 | 4 of 31 | 0.23 s | 5.13 s |
    | 54 clips of the first test set | 23 of 23 | 4 of 31 | 0.23 s | 5.03 s |

- **What the numbers will not show:**
  - Where the box was. A clip counts if any object in it rings.
  - New places. These clips share recordings with the training clips (D-25).
  - A way to get rid of the wrong alarms. In 5 of the 8 clips that ring wrongly, the model calls the object a drone in 86 % to 100 % of its frames, in the other 3 in 25 % to 57 %. So a person has to answer.
- **Alternatives rejected:**
  - Counting only boxes with confidence 0.5 or more: rings in one drone clip less (22 of 23). The same 4 clips stay wrong, or 3 of them with at least 14 of 15 frames.
  - Looking at 30 frames instead of 15: never fewer wrong clips with all 23 drone clips, and at least twice as slow (0.47 s).
  - An alarm without an answer: 4 of 31 clips without a drone would stay wrong, and nobody would notice.
  - A Windows program with buttons drawn in Python (PySide6): the same screen would have to be made again, after it was already tried out as a page.
  - A tablet as a second screen, or the detector on the tablet: possible later. The owner chose the laptop alone for the first version.
- **Related issue:** none; suggested by the advisor
