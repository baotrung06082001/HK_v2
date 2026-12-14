from dataclasses import dataclass
import threading
import time

from .config import DetectorConfig
from .detector.ai_bbox_bridge import AIBBoxWorker, prediction_to_native
from .multiscale import install as install_multiscale


@dataclass(frozen=True)
class Detection:
    timestamp: float
    state: str            # DuckTracker state: SEARCH | TRACK | LOST ...
    track_id: int = None
    conf: float = None
    bbox: tuple = None    # (x1, y1, x2, y2) when state == TRACK, else None
    call_type: str = ""   # full / roi / ... (which detector path ran)
    pipeline_ms: float = 0.0

    @property
    def center(self):
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2)


def _make_worker(cfg, native_size, fps, publish):
    return AIBBoxWorker(
        model_path=cfg.model_path, native_size=native_size, fps=fps, publish=publish,
        max_age_s=cfg.max_age_s, device=cfg.device, half=cfg.half,
        class_ids=cfg.class_ids, tracker_args=cfg.tracker_args())


class DroneTracker:
    """Synchronous tracker. Loads YOLO on the first frame (or call load())."""

    def __init__(self, cfg=None, fps=20.0, native_size=None):
        self.cfg = cfg or DetectorConfig()
        self.fps = float(fps)
        self.native_size = native_size
        self._worker = None   # AIBBoxWorker used only for model/tracker setup, its thread unused

    def load(self, frame_size):
        if self._worker is None:
            size = self.native_size or tuple(frame_size)
            self._worker = _make_worker(self.cfg, size, self.fps, lambda *_: None)
            self.native_size = size

    def step(self, frame, timestamp):
        h, w = frame.shape[:2]
        self.load((w, h))
        wk = self._worker
        if wk.tracker is None or frame.shape != wk.frame_shape:
            wk._initialize_tracker(frame)   # same setup as the live bridge
            install_multiscale(wk.tracker, self.cfg)
        r = wk.tracker.step(frame, timestamp, gt=None)
        box = prediction_to_native(r, frame.shape, self.native_size)
        return Detection(timestamp, r["state"],
                         None if r.get("track_id") is None else int(r["track_id"]),
                         r.get("conf"), None if box is None else tuple(box[:4]),
                         str(r.get("call_type", "")), 1000.0 * r.get("t_pipeline", 0.0))


class LiveDroneTracker:
    """Background inference on the newest frame via AIBBoxWorker."""

    def __init__(self, cfg=None, fps=20.0, native_size=(1456, 1088)):
        self.cfg = cfg or DetectorConfig()
        self.lock = threading.Lock()
        self._box, self._t, self.count = None, None, 0
        self.worker = _make_worker(self.cfg, tuple(native_size), fps, self._publish)
        init, cfg, wk = self.worker._initialize_tracker, self.cfg, self.worker

        def _init(frame):                   # install multi-scale wrapper once worker creates tracker
            init(frame)
            install_multiscale(wk.tracker, cfg)
        self.worker._initialize_tracker = _init

    def _publish(self, box, timestamp):
        with self.lock:
            self._box, self._t = box, timestamp
            self.count += 1

    def start(self):
        self.worker.start()
        return self

    def submit(self, frame, timestamp=None):
        self.worker.submit(frame, time.monotonic() if timestamp is None else timestamp)

    def latest(self):
        """(bbox_x1y1x2y2_or_None, track_id_or_None, frame_timestamp). Stale results -> None."""
        with self.lock:
            box, t = self._box, self._t
        if box is None or t is None or time.monotonic() - t > self.cfg.max_age_s:
            return None, None, t
        return tuple(box[:4]), int(box[4]), t

    @property
    def error(self):
        return self.worker.error

    def close(self):
        self.worker.close()
