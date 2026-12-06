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
- Training (notebook 02) uses one T4 at a time (`device=0`). A YOLO26n epoch on all 13,104 frames at 320 px, batch 16, takes about 85 s (quick test, 6 December 2026).

## Kaggle problems met

- **"Failed to save draft"** in the editor: the code typed since the last save exists only in the browser. Do not reload the page or stop the session: on 6 December 2026 a reload lost notebook 02's code. Keep a copy of the notebook (**File > Download notebook**, or the `.ipynb` in `notebooks/`) and restore it with **File > Import Notebook**.
- **Version "Queued"**: the committed version waits for a free GPU and starts by itself; queued time does not count against the quota. On 6 December 2026 two GPU T4 x2 versions of notebook 02 stayed queued for more than 50 minutes, and cancelling and saving again did not help. Other users report the same problem since October 2026 ([Kaggle discussion](https://www.kaggle.com/discussions/product-feedback/750694)). The interactive editor session got a GPU without waiting that morning (quick test), so a run can be done there instead; download the output zip before stopping the session.
- A Ray Tune warning (`get_trial_id ... Returning None`) appears after each training epoch because Kaggle has Ray installed. It is harmless.

## Package versions on Kaggle

See `requirements.txt`. Kaggle's PyTorch is the CUDA 13.0 build (`+cu130`); the requirements list the plain version, which also installs on a CPU-only laptop.

## Google Colab (backup)

Pay As You Go, $9.99 for 100 compute units, only if Kaggle's quota runs out.
