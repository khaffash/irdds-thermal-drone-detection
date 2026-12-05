# Compute notes

Set up on 5 December 2026 (issue #12).

## Kaggle (primary)

- Account phone-verified, which unlocks GPU and Internet in notebooks.
- Accelerator: **GPU T4 x2** (two NVIDIA Tesla T4, 15 GB each). The test notebook `irdds-gpu-test` printed `torch 2.11.0+cu130 | CUDA: True | GPUs: 2`.
- Weekly GPU quota: about 30 hours (the standard free quota; to be confirmed on the Kaggle profile page). The quota counts while a GPU session is running, even when idle, so stop sessions when done.
- Notebook 01 (data preparation) runs with **Accelerator: None**; only training and GPU speed tests use the GPU.
- Interactive sessions stop after a while when idle. Files in `/tmp` and variables are lost, so re-run the notebook from cell 1.
- Only a committed version (**Save Version > Save & Run All**) keeps its output files in `/kaggle/working`.

## Package versions on Kaggle

See `requirements.txt`. Kaggle's PyTorch is the CUDA 13.0 build (`+cu130`); the requirements list the plain version, which also installs on a CPU-only laptop.

## Google Colab (backup)

Pay As You Go, $9.99 for 100 compute units, only if Kaggle's quota runs out.
