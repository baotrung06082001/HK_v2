from __future__ import annotations

import math
from typing import Tuple

FF_DIAG_MM = math.hypot(36.0, 24.0)  # 43.267 mm


def fov_from_ff_focal(f_eq_mm: float, width_px: float = 1440, height_px: float = 1080) -> Tuple[float, float]:
    """Return (horizontal FOV, vertical FOV) in degrees for a 35 mm full-frame equivalent focal length."""
    if not (f_eq_mm > 0 and width_px > 0 and height_px > 0):
        raise ValueError("f_eq_mm, width_px, height_px must be > 0")
    t_d = 0.5 * FF_DIAG_MM / f_eq_mm  # tan(diagonal FOV / 2)
    d = math.hypot(width_px, height_px)
    return (math.degrees(2 * math.atan(t_d * width_px / d)), math.degrees(2 * math.atan(t_d * height_px / d)))


def ff_focal_from_fov_h(fov_h_deg: float, width_px: float = 1440, height_px: float = 1080) -> float:
    """Inverse of fov_from_ff_focal: return 35 mm full-frame equivalent focal length [mm] for horizontal FOV."""
    if not 0.0 < fov_h_deg < 180.0:
        raise ValueError("fov_h_deg must be in (0, 180)")
    t_d = math.tan(math.radians(fov_h_deg) / 2) * math.hypot(width_px, height_px) / width_px
    return 0.5 * FF_DIAG_MM / t_d
