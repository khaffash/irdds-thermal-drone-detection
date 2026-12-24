# Compute notes

Set up on 5 December 2026 (issue #12).

## Kaggle (primary)

- Account phone-verified, which unlocks GPU and Internet in notebooks.
- Accelerator: **GPU T4 x2** (two NVIDIA Tesla T4, 15 GB each).

## GPU check (5 December 2026)

The test notebook `irdds-gpu-test` confirmed the setup. Full output: [`kaggle-gpu-test-2026-12-05.txt`](kaggle-gpu-test-2026-12-05.txt).

| Item | Value |
|---|---|
| GPUs | 2 × Tesla T4, 15,360 MiB each, 70 W |
| NVIDIA driver | 580.178.04 (CUDA 13.0) |
| PyTorch | 2.11.0+cu130, `torch.cuda.is_available()` = True, 2 GPUs |
| Ultralytics | 8.4.227 |
| OpenCV | 4.14.0.94 |
| NumPy | 2.1.3 |

These versions are the ones pinned in `requirements.txt`.

## Kaggle usage

- Weekly GPU quota: 30 hours (from the Kaggle profile page). The quota counts while a GPU session is running, even when idle, so stop sessions when done.
- Notebook 01 (data preparation) runs with **Accelerator: None**; only training and GPU speed tests use the GPU.
- Interactive sessions stop after a while when idle. Files in `/tmp` and variables are lost, so re-run the notebook from cell 1.
- Only a committed version (**Save Version > Save & Run All**) keeps its output files in `/kaggle/working`.
- Training (notebook 02) uses one T4 at a time (`device=0`). A YOLO26n epoch on all 13,104 frames at 320 px, batch 16, takes about 85 s (quick test, 6 December 2026). At 640 px, batch 32, an epoch takes about 128 s including validation (full YOLO26n run, EXP-02: 27 epochs in 3,447 s).
  YOLO11n takes about 110 s per epoch on the 13,104 stride-6 frames (EXP-06: 41 epochs in 4,512 s) and about 316 s on the 39,050 stride-2 frames (EXP-08: 15 epochs in 4,513 s), so the 1.25 h budget of D-12 now fits about 15 epochs instead of 41.

## Kaggle problems met

- **"Failed to save draft"** in the editor: the code typed since the last save exists only in the browser. Do not reload the page or stop the session: on 6 December 2026 a reload lost notebook 02's code. Keep a copy of the notebook (**File > Download notebook**, or the `.ipynb` in `notebooks/`) and restore it with **File > Import Notebook**.
- **Version "Queued"**: the committed version waits for a free GPU and starts by itself; queued time does not count against the quota. On 6 December 2026 two GPU T4 x2 versions of notebook 02 stayed queued for more than 50 minutes, and cancelling and saving again did not help. Other users report the same problem since October 2026 ([Kaggle discussion](https://www.kaggle.com/discussions/product-feedback/750694)). The interactive editor session got a GPU without waiting that morning (quick test), so a run can be done there instead; download the output zip before stopping the session.
- A Ray Tune warning (`get_trial_id ... Returning None`) appears after each training epoch because Kaggle has Ray installed. It is harmless.

## Package versions on Kaggle

See `requirements.txt`. Kaggle's PyTorch is the CUDA 13.0 build (`+cu130`); the requirements list the plain version, which also installs on a CPU-only laptop.

## Google Colab (backup)

Pay As You Go, $9.99 for 100 compute units, only if Kaggle's quota runs out.

## Laptop (demo machine)

- Intel Core i3-1315U (13th gen, 6 cores, 8 threads), 7.6 GB RAM, no GPU, Windows.
- Python 3.13.17 (installed with `winget install -e --id Python.Python.3.13`), packages from `requirements.txt` in `.venv` in the repository folder. PyTorch is the CPU build (`2.11.0+cpu`).
- The repository is cloned to `C:\Users\amjad\GitHub\`, outside OneDrive, so `.venv`, weights and videos are not synced.

### First speed measurement (6 December 2026, issue #28)

YOLO26n quick-test weights (EXP-01), PyTorch on the CPU, `yolo predict ... device=cpu` on the test clip `IR_DRONE_122.mp4` (312 frames, 320 × 256), laptop plugged in. Times are the averages Ultralytics prints at the end of a run. All runs are in `results/speed.csv`.

| imgsz | Input to the network | Total per frame | FPS |
|---|---|---|---|
| 640 | 512 × 640 | 87.5 to 91.5 ms (runs 2 and 3) | 10.9 to 11.4 |
| 320 | 256 × 320 | 40.0 to 41.3 ms | 24.2 to 25.0 |

- At 640 the model alone is only just above the 10 FPS target, and the demo also has to read, draw and show each frame.
- At 320 it is about 2.2 times faster. The IR frames are 320 × 256, so 320 keeps their native size, while 640 doubles it. Whether 320 loses accuracy on small, distant drones has to be checked on the test set (notebook 03).
- The final model and ONNX Runtime are measured below.

### Final model (22 December 2026, issue #28)

`demo/speed_test.py` with the final model (EXP-11) in ONNX Runtime 1.32.0 on the test clip `IR_DRONE_128.mp4` (321 frames, 320 × 256), laptop plugged in, Balanced power plan. Each size was timed three times; the times are the means of the three runs. The rows are in `results/speed.csv`.

| imgsz | Preprocess | Inference | Postprocess | Total per frame | FPS, runs 1 to 3 |
|---|---|---|---|---|---|
| 640 | 3.4 ms | 36.4 ms | 1.1 ms | 40.8 ms | 26.6, 24.1, 23.0 |
| 320 | 0.7 ms | 10.2 ms | 0.9 ms | 11.8 ms | 87.1, 85.3, 81.2 |

- **The target of 10 FPS is met.** The live demo at 640, with reading, tracking and drawing, ran at 21.2 FPS over the four demo clips (1,245 frames; 2.6 + 40.3 + 1.1 ms for the model). The timer stops before the window is shown, and it leaves out the first frame of each clip, so the time to show the window comes on top and was not measured. The clips have 30 frames per second, so the demo plays them a little slower than real time.
- The demo stays at 640. The final model was not scored at 320, and the baselines had a lower mean F1 over all classes at 320 (`results/imgsz_check_val.csv`).
- Each run was a little slower than the one before. The processor getting warm is a likely cause; it was not measured.
- OpenVINO was not tried, because ONNX Runtime meets the target.

**Kaggle T4 GPU:** YOLO11n (EXP-03) took 5.2 ms per frame at 640 in batches of 32 (0.7 + 3.7 + 0.8 ms, notebook 03, 7 December 2026), so about 193 frames per second. The target was 25. Single frames were not timed on the GPU.
