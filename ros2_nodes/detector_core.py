from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DETECTOR_DIR = ROOT / "Drone Detection"


def resolve_model(model: Optional[str], detector_dir: Path = DEFAULT_DETECTOR_DIR) -> Optional[Path]:
    """Resolve YOLO weights path (relative to detector_dir if not absolute); None uses default weights."""
    if not model:
        return None
    p = Path(model).expanduser()
    if not p.is_absolute():
        p = Path(detector_dir) / p
    if not p.is_file():
        raise FileNotFoundError(f"detector weights not found: {p}")
    return p.resolve()


def load_tracker(detector_dir: Path = DEFAULT_DETECTOR_DIR, compute: str = "gpu", fps: float = 15.0,
                 model: Optional[str] = None):
    """Load DroneTracker from detector_dir using the optional YOLO weights path."""
    d = str(Path(detector_dir).resolve())
    if d not in sys.path:
        sys.path.insert(0, d)
    from drone_detection import DetectorConfig, DroneTracker
    mp = resolve_model(model, Path(detector_dir))
    cfg = DetectorConfig(compute=compute) if mp is None else DetectorConfig(compute=compute, model_path=mp)
    return DroneTracker(cfg, fps=float(fps))


def image_to_bgr(data: bytes, width: int, height: int, step: int, encoding: str) -> np.ndarray:
    """Convert an rgb8/bgr8 image buffer (possibly row-padded) into a contiguous HxWx3 BGR array."""
    if encoding not in ("rgb8", "bgr8") or step < 3 * width:
        raise ValueError(f"unsupported image format: {encoding}, step {step}, width {width}")
    a = np.frombuffer(data, np.uint8).reshape(height, step)[:, :3 * width].reshape(height, width, 3)
    return np.ascontiguousarray(a[..., ::-1] if encoding == "rgb8" else a)


class DetectorCore:
    """Wrap a tracker exposing .step(frame_bgr, t) and format detections for codec.detection_to_json."""

    def __init__(self, tracker) -> None:
        self.tracker = tracker
        self.n = 0
        self.n_track = 0

    def process(self, bgr: np.ndarray, t: float, now: Optional[float] = None) -> dict:
        det = self.tracker.step(bgr, t)
        self.n += 1
        h, w = bgr.shape[:2]
        bbox = None if det.bbox is None else [float(x) for x in det.bbox]
        self.n_track += bbox is not None
        return dict(t=float(t), state=str(det.state), track_id=det.track_id,
                    conf=None if det.conf is None else float(det.conf), bbox=bbox, width=int(w), height=int(h),
                    pipeline_ms=float(det.pipeline_ms), latency_ms=None if now is None else 1000.0 * (now - t), n=self.n)
