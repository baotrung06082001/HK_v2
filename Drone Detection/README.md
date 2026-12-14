# Drone Detection Module

Standalone drone detection and visual tracking module using YOLOv8s (with optional SAHI tiling on GPU) and OC-SORT.
Accepts video files, webcams, or live network streams and outputs bounding boxes, track IDs, and confidence scores per frame.

## 1. Included Weights

| Key (GUI / CLI) | Relative Path | Notes |
|---|---|---|
| `all_v3t_bestoverall` | `outputs/train/all_v3t/weights/best.pt` | Best overall: bird-robust + tiny-drone recall, strong wide-lens range |
| `all_v3_bestforbird` | `outputs/train/all_v3/weights/best.pt` | Lowest bird false-alarm rate |
| `all_v2_bestwithoutbird_75mm` | `outputs/train/all_v1/weights/best.pt` | Default verified baseline for long-lens detection in bird-free scenes |
| `original` | `weights/best.pt` | Base YOLOv8s model trained on real Anti-UAV300 footage (temporarily deleted)|

## 2. Quick Start

```bash
cd "<path-to-repo>/Drone Detection"
.venv/bin/python run_detect.py path/to/video.mp4 --compute gpu --quiet --csv outputs/results.csv
```

## 3. Supported Video Sources

| Source | Example |
|---|---|
| Video file (processes every frame) | `run_detect.py path/to/video.mp4` |
| Webcam | `run_detect.py 0 --show` |
| RTSP / HTTP stream | `run_detect.py rtsp://192.168.1.10:8554/cam --show` |
| RTP/H.264 over UDP (Gazebo camera) | `run_detect.py udp:5600 --show` |
| Custom GStreamer pipeline | `run_detect.py "gst:... ! appsink"` |

For live sources, only the latest frame is processed and older queued frames are dropped.
Only one consumer can bind to a UDP port at a time.

## 4. Common Options

- `--model path/to/best.pt`: Select YOLO weights file (defaults to `weights/best.pt`).
- `--compute gpu|cpu`: `gpu` (default) uses CUDA + FP16 half precision + SAHI. `cpu` runs full-frame YOLO only (short-range detection).
- `--csv file.csv`: Write one row per processed frame (`frame,t_s,state,track_id,conf,x1,y1,x2,y2,cx,cy,pipeline_ms`).
- `--video-out file.mp4`: Save annotated output video. `--raw-out file.mp4`: Save unannotated frames.
- `--show`: Display preview window (press `q` to quit). `--quiet`: Print only state changes and final summary.
- `--max-seconds N`, `--max-frames N`, `--stream-timeout N`: Stop criteria for live/file runs.
- `--asso-func centroid|iou|...`: OC-SORT association metric (default: `centroid`).
- `--tracker-arg=--confirm_hits=3`: Pass additional flags to `DuckTracker` (repeatable).

## 5. Python API

```python
import sys
sys.path.insert(0, "<path-to-repo>/Drone Detection")
from drone_detection import DetectorConfig, DroneTracker

trk = DroneTracker(DetectorConfig(compute="gpu"), fps=20)
det = trk.step(frame_bgr, t_seconds)  # det.state, det.track_id, det.conf, det.bbox, det.center
```

For live streams, use `LiveDroneTracker(cfg, fps, (W, H)).start()`, call `.submit(frame)`, and read the most recent result with `.latest()`.

## 6. Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
