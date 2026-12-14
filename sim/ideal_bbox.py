from __future__ import annotations

from typing import Optional

import numpy as np

from core.camera_mount import camera_axes_R, mount_kw
from core.visual import focal_px

MIN_RANGE_M = 0.3


def ideal_detection(t_s: float, cam_p_enu, R_body: np.ndarray, target_p_enu, prm, size_m: float = 0.6,
                    width: int = 1440, height: int = 1080, track_id: int = 1) -> dict:
    """Return a codec.detection_from_json dict: TRACK with bbox when target center is in frame, else LOST."""
    out = dict(t=float(t_s), state="LOST", track_id=None, conf=None, bbox=None, width=width, height=height)
    bb = project_bbox(cam_p_enu, R_body, target_p_enu, prm, size_m, width, height)
    if bb is not None:
        out.update(state="TRACK", track_id=track_id, conf=1.0, bbox=bb)
    return out


def project_bbox(cam_p_enu, R_body, target_p_enu, prm, size_m: float, width: int, height: int) -> Optional[list]:
    xc, yc, zc = camera_axes_R(np.asarray(R_body, float), prm.cam_tilt_deg, **mount_kw(prm))
    r = np.asarray(target_p_enu, float) - np.asarray(cam_p_enu, float)
    x = float(r @ xc)
    if x <= MIN_RANGE_M:
        return None
    fx, fy = focal_px(width, height, prm.fov_h_deg, prm.fov_v_deg)
    u = 0.5 * width - fx * float(r @ yc) / x
    v = 0.5 * height - fy * float(r @ zc) / x
    if not (0.0 <= u <= width - 1 and 0.0 <= v <= height - 1):
        return None
    hw, hh = 0.5 * size_m * fx / x, 0.5 * size_m * fy / x
    return [max(u - hw, 0.0), max(v - hh, 0.0), min(u + hw, width - 1.0), min(v + hh, height - 1.0)]
