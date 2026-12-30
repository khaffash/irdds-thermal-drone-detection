# IRDDS: instructions for Claude Code

Senior design project (MCHT497): real-time drone detection in thermal (IR) video with YOLO.
Software only. Training runs in the cloud (Kaggle notebooks); this laptop runs evaluation
tools and the live demo on the CPU.

## The person and the machine

- Windows laptop, x64, **no GPU**. Use PowerShell commands, not bash.
- Git is done in **GitHub Desktop**. Do not commit, push or create branches unless asked;
  the owner reviews and commits changes in GitHub Desktop.
- The owner wants to understand each step: explain briefly what a command does before running
  anything that installs software or changes many files.

## Python environment

- Python 3.13 in a virtual environment `.venv` in the repository root (ignored by Git).
  Activate with `.\.venv\Scripts\Activate.ps1`.
- Install with `pip install -r requirements.txt` (pinned versions, the same as on Kaggle;
  on Windows, pip installs the CPU build of PyTorch).
- Always pass `device="cpu"` (or `device=cpu` on the `yolo` command line).

## Repository layout

- `notebooks/`: Kaggle notebooks. 01 = data preparation, 02 = training, 03 = evaluation,
  04 = Anti-UAV extra training frames (EXP-09, not kept), 06 = split by whole recordings and its
  training run (EXP-13, D-25), 07 = scores EXP-13 again. There is no 05: its plan was replaced (D-24).
- `configs/`: `data.yaml`, `settings.yaml`, `train.yaml`, and the clip splits in `configs/splits/`.
- `src/`: reusable Python code (evaluation helpers, demo).
- `demo/`: the live demo script and its README.
- `interface/`: the drone monitor (D-26), started with `start_interface.bat`. It uses the tracker settings of `demo/`.
  After a change to its rules run `python interface\test_interface.py`. What it saves goes to `sessions/` (ignored).
- `results/`: figures and per-run files (`results/training/<run>/`). Never use a folder named
  `runs/` for files to keep: `.gitignore` ignores it.
- `docs/`: `experiments.md` (one entry per run), `decisions.md` (D-01, D-02, ...),
  `notes/` (dataset, compute), `templates/`.

## Rules

- Never commit weights (`*.pt`, `*.onnx`), dataset frames, videos or zip files. Keep weights in
  the repository root or a `weights/` folder only locally.
- Follow the templates in `docs/templates/` when adding to `experiments.md` or `decisions.md`.
- The dataset is the IR part of the Halmstad drone-detection dataset
  (github.com/DroneDetectionThesis/Drone-detection-dataset, branch `master`, `Data/Video_IR/`).
  Test clips are listed in `configs/splits/test.txt`, those of EXP-12 in `configs/splits/test_paper.txt`
  and those of EXP-13 in `configs/splits/test_recordings.txt` (some only in part, see `parts.csv` there).
  Classes: 0 airplane, 1 bird, 2 drone, 3 helicopter.
- Models compared: YOLO26n, YOLO11n, YOLOv8n (EXP-02 to EXP-07), all with Ultralytics 8.4.227.
  YOLO11n is the main model since decision D-14.
- Demo target: at least 10 frames per second on this laptop's CPU. When measuring speed, report
  preprocess, inference and postprocess times in ms and the CPU model.
- Write plainly and briefly. Use exact numbers and say where each number comes from.
