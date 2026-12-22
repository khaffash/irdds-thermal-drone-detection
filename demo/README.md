# Live demo

`live_demo.py` plays thermal test clips as if they came from a camera. YOLO11n finds the objects in
every frame, and ByteTrack follows them from frame to frame, so each object keeps one ID. Each box
shows the class, the confidence and the ID (drones in teal, other classes in violet). The bar at the
top shows the frames per second, the preprocess, inference and postprocess times, and the CPU.

A new track starts only from a box with confidence 0.5 or more, the threshold of the evaluation.
Weaker boxes, down to 0.1, only keep an existing track alive (`bytetrack_irdds.yaml`).

## Set up once

In PowerShell, in the repository folder:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir -Force weights, clips
```

Put the final model in `weights\` (Git ignores this folder's `.onnx` and `.pt` files):
`yolo11n_s2_final.onnx` for the demo, `yolo11n_s2_final_320.onnx` for the speed test at size 320,
and `yolo11n_s2_final.pt` if you want PyTorch.

Download four test clips, which the model never saw in training, into `clips\`: a close drone, a distant
drone, a bird and an airplane.

```powershell
foreach ($c in "IR_DRONE_128", "IR_DRONE_156", "IR_BIRD_078", "IR_AIRPLANE_071") {
  Invoke-WebRequest "https://github.com/DroneDetectionThesis/Drone-detection-dataset/raw/master/Data/Video_IR/$c.mp4" -OutFile "clips\$c.mp4"
}
```

These are the clips of each kind where the final model is right most often: in 72 %, 71 %, 100 % and 100 % of
the frames at confidence 0.5. They are not typical: over all test clips it is right in 58 % of the drone
frames. The clips it fails on are in [`docs/notes/error-analysis.md`](../docs/notes/error-analysis.md).

Two mistakes show in these clips. In the last two seconds of IR_DRONE_156, a bright shape that looks like a cloud
also gets an "airplane" box (confidence 0.50 to 0.57). Near the end of IR_DRONE_128 the recording stands still for
0.8 seconds and the drone then jumps by 10 pixels, so ByteTrack gives it a new ID.

## Run the demo

```powershell
python demo\live_demo.py --source clips
```

Space pauses, N goes to the next clip, Q quits. A clip never plays faster than its own 30 frames
per second. When the window closes, the script prints the mean times and the frames per second.

| Option | What it does |
| --- | --- |
| `--model weights\yolo11n_s2_final.pt` | PyTorch weights instead of ONNX (slower on a CPU) |
| `--no-track` | no tracking: the boxes of each frame at confidence 0.5 or more, as in the evaluation |
| `--source clips\IR_DRONE_128.mp4 --save videos\IR_DRONE_128.mp4 --no-show` | write the annotated video of one clip |
| `--source 0` | a camera instead of video files |

## Speed test (issue #28)

Plug the laptop in, close other programs, then:

```powershell
python demo\speed_test.py --source clips\IR_DRONE_128.mp4
python demo\speed_test.py --model weights\yolo11n_s2_final_320.onnx --source clips\IR_DRONE_128.mp4
```

Each command times the model on every frame of the clip three times and adds three rows to
`results\speed.csv`: preprocess, inference and postprocess times in ms, frames per second, the CPU
and its RAM. The target is at least 10 frames per second on the laptop's CPU.

On the project's laptop (Intel Core i3-1315U, plugged in, 22 December 2026) the final model runs at 23 to 27
frames per second at size 640 and 81 to 87 at size 320. The live demo runs at 21, with tracking and drawing.
The details are in [`docs/notes/compute.md`](../docs/notes/compute.md).
