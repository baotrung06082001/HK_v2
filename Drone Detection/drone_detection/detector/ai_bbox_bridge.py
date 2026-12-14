from collections import deque
import math
from pathlib import Path
import threading
import time

from duck_tracking import DuckTracker, YOLO, build_arg_parser


def prediction_to_native(result, frame_shape, native_size):
    """DuckTracker returns xywh; the controller consumes native-pixel xyxy."""
    height, width = frame_shape[:2]
    native_w, native_h = native_size
    if min(width, height, native_w, native_h) <= 0:
        raise ValueError("Invalid image dimensions")
    if abs((width / height) / (native_w / native_h) - 1.0) > 0.005:
        raise ValueError("RGB stream aspect ratio differs from SDF. Verify crop/padding/calibration.")
    box = result.get("pred_box")
    if result.get("state") != "TRACK" or box is None:
        return None
    x, y, w, h = map(float, box)
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    sx, sy = native_w / width, native_h / height
    x1, y1 = max(0.0, x * sx), max(0.0, y * sy)
    x2, y2 = min(float(native_w), (x + w) * sx), min(float(native_h), (y + h) * sy)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2, int(result["track_id"]))


class AIBBoxWorker:
    """One inference worker; a single pending frame is replaced by newer frames.

    publish(box_or_none, frame_receive_monotonic) must be thread safe.
    The fifth tuple value is a track ID, never a Gazebo label.
    """

    def __init__(self, model_path, native_size, fps, publish, max_age_s=0.35,
                 device=None, half=False, class_ids=None, tracker_args=()):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"AI model not found: {model_path}")
        if fps <= 0 or max_age_s <= 0:
            raise ValueError("fps and max_age_s must be positive")
        self.args = build_arg_parser().parse_args([
            "--model", str(model_path), "--output", "unused.mp4", "--no_gt",
            *tracker_args,
        ])
        if self.args.async_full:
            raise ValueError("The bridge uses one inference worker; omit --async_full")
        if self.args.conf is not None:
            self.args.conf_full = self.args.conf_roi = self.args.conf
        # Validate the optional detector before flight tasks start.
        if self.args.sahi:
            from sahi_detector import SahiDetector
            SahiDetector(self.args)
        self.kw = {}
        if device is not None:
            self.kw["device"] = device
        if half:
            self.kw["quantize"] = 16
        if class_ids is not None:
            self.kw["classes"] = list(class_ids)
        # Import and load before starting MAVSDK tasks, so missing dependencies
        # or weights fail before the scenario begins.
        self.model = YOLO(str(model_path), task="detect")
        self.native_size, self.fps = native_size, fps
        self.publish, self.max_age_s = publish, max_age_s
        self.condition = threading.Condition()
        self.pending = None
        self.stopping = False
        self.error = None
        self.tracker = None
        self.frame_shape = None
        self.last_log_t = 0.0
        self.last_logged_state = None
        self.thread = threading.Thread(target=self._run, name="duck-ai", daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, frame, timestamp):
        # A private raw-frame copy prevents HUD drawings racing with inference.
        with self.condition:
            if self.stopping or self.error is not None:
                return
            self.pending = (frame.copy(), timestamp)
            self.condition.notify()

    def close(self):
        with self.condition:
            self.stopping = True
            self.pending = None
            self.condition.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=3.0)
        self.publish(None, time.monotonic())

    def _initialize_tracker(self, frame):
        height, width = frame.shape[:2]
        prediction_to_native({}, frame.shape, self.native_size)
        focal = self.args.focal_px
        if focal <= 0 and self.args.hfov_deg > 0:
            focal = (width / 2.0) / math.tan(math.radians(self.args.hfov_deg) / 2.0)
        motion_min = self.args.motion_min_px
        if self.args.motion_deg > 0 and focal > 0:
            motion_min = focal * math.tan(math.radians(self.args.motion_deg))
        self.tracker = DuckTracker(self.args, self.model, width, height, self.fps,
                                   self.kw, motion_min_px=motion_min)
        self.frame_shape = frame.shape
        # The original demo accumulates metrics until EOF. Bound them for a live
        # game session; this bridge does not report annotation-based metrics.
        for name in ("det_records", "t_pipe", "t_full", "t_full_async", "t_roi",
                     "t_track", "roi_sz_list", "recover_times"):
            setattr(self.tracker, name, deque(maxlen=128))

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.stopping or self.pending is not None)
                    if self.stopping:
                        return
                    frame, timestamp = self.pending
                    self.pending = None
                if time.monotonic() - timestamp > self.max_age_s:
                    self.publish(None, timestamp)
                    continue
                if self.tracker is None or frame.shape != self.frame_shape:
                    self._initialize_tracker(frame)
                result = self.tracker.step(frame, timestamp, gt=None)
                box = prediction_to_native(result, frame.shape, self.native_size)
                if time.monotonic() - timestamp > self.max_age_s:
                    box = None
                with self.condition:
                    if self.stopping:
                        return
                    self.publish(box, timestamp)
                now = time.monotonic()
                state_key = (result["state"], box is not None)
                if state_key != self.last_logged_state or now - self.last_log_t >= 1.0:
                    conf = result.get("conf")
                    conf_text = "--" if conf is None else f"{conf:.2f}"
                    print(f"[AI_PERF] state={result['state']} id={result.get('track_id')} "
                          f"conf={conf_text} delivered={'YES' if box is not None else 'NO'} "
                          f"call={result['call_type']} trigger={result['trig']} roi={result['roi_sz']} "
                          f"pipeline={result['t_pipeline']*1000:.1f}ms age={(now-timestamp)*1000:.1f}ms",
                          flush=True)
                    self.last_log_t, self.last_logged_state = now, state_key
        except Exception as exc:
            self.error = exc
            self.publish(None, time.monotonic())
            print(f"[AI_BBOX] ERROR: {type(exc).__name__}: {exc}", flush=True)
