import sys
from pathlib import Path

# Keep detector/ on sys.path for its flat module imports.
_DET_DIR = str(Path(__file__).resolve().parent / "detector")
if _DET_DIR not in sys.path:
    sys.path.insert(0, _DET_DIR)

from .config import DetectorConfig  # noqa: E402
from .tracker import Detection, DroneTracker, LiveDroneTracker  # noqa: E402
from .sources import open_source  # noqa: E402

__all__ = ["DetectorConfig", "Detection", "DroneTracker", "LiveDroneTracker", "open_source"]
