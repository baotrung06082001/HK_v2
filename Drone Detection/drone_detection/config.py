from dataclasses import dataclass, field
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "weights/best.pt"


@dataclass
class DetectorConfig:
    model_path: Path = DEFAULT_MODEL_PATH
    compute: str = "gpu"            # "gpu": CUDA 0 + half + SAHI; "cpu": full-frame YOLO only
    class_ids: tuple = None         # None for single-class drone model
    imgsz: int = 1472               # full-frame YOLO size (~native 1456, multiple of 32)
    ego: str = "phase"              # ego-motion compensation: "phase" | "none"
    asso_func: str = "centroid"     # OC-SORT: iou|giou|diou|ciou|centroid
    sahi_slice_size: int = 640
    sahi_imgsz: int = 1472
    sahi_overlap: float = 0.10
    sahi_batch_size: int = 1
    max_age_s: float = 0.35         # live mode: drop results older than this
    # Multi-scale coarse full-frame YOLO imgsz alongside SAHI/full (0 disables);
    # overridden by DETECT_COARSE_IMGSZ.
    coarse_imgsz: int = field(default_factory=lambda: int(os.environ.get("DETECT_COARSE_IMGSZ", "640")))
    roi_apparent: float = 64.0      # target apparent size in ROI input pixels; avoids overly wide boxes on close drones
    coarse_large_px: float = 256.0  # coarse detections >= this size (original px) replace overlapping SAHI tiles
    extra_tracker_args: tuple = ()  # extra DuckTracker CLI flags, e.g. ("--confirm_hits", "3")

    def __post_init__(self):
        if self.compute not in ("cpu", "gpu"):
            raise ValueError("compute must be 'cpu' or 'gpu'")
        self.model_path = Path(self.model_path)

    @property
    def use_sahi(self):
        return self.compute == "gpu"   # on CPU SAHI costs ~1 s/frame

    @property
    def device(self):
        return 0 if self.compute == "gpu" else "cpu"

    @property
    def half(self):
        return self.compute == "gpu"

    def tracker_args(self):
        """Build CLI argument list for duck_tracking.build_arg_parser()."""
        args = ["--imgsz", str(self.imgsz), "--ego", self.ego]
        if self.use_sahi:
            args += ["--sahi",
                     "--sahi_slice_size", str(self.sahi_slice_size),
                     "--sahi_imgsz", str(self.sahi_imgsz),
                     "--sahi_overlap", str(self.sahi_overlap),
                     "--sahi_batch_size", str(self.sahi_batch_size)]
        args += ["--asso_func", self.asso_func, "--roi_apparent", f"{self.roi_apparent:g}", *self.extra_tracker_args]
        return args
