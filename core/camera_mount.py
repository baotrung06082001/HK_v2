from __future__ import annotations

import math
from typing import Tuple

import numpy as np

GIMBAL_MIN_DEG = -90.0  # Maximum upward pitch limit relative to body (- = up)
GIMBAL_MAX_DEG = 90.0   # Maximum downward pitch limit relative to body


def gimbal_angle_rad(xb_up, zb_up, cam_tilt_rad: float, lo_rad: float = math.radians(GIMBAL_MIN_DEG),
                     hi_rad: float = math.radians(GIMBAL_MAX_DEG)):
    """Compute 1-axis pitch gimbal angle [rad] (+ = pitch down relative to body) so the optical axis pitches
    by cam_tilt_rad below horizontal. xb_up and zb_up are the Up components of body x and z axes."""
    A, B = np.asarray(xb_up, float), np.asarray(zb_up, float)
    R = np.hypot(A, B)
    c = np.clip(-math.sin(cam_tilt_rad) / np.maximum(R, 1e-12), -1.0, 1.0)  # Clamp to nearest when R < |sin(gamma)|
    g = np.arccos(c) - np.arctan2(B, A)
    g = (g + math.pi) % (2.0 * math.pi) - math.pi
    g = np.where(R > 1e-9, g, math.radians(90.0) - cam_tilt_rad)  # Degenerate case: both body x and z are horizontal
    return np.clip(g, lo_rad, hi_rad)


def camera_axes_body(xb, yb, zb, cam_tilt_deg: float, gimbal: bool = False, gimbal_min_deg: float = GIMBAL_MIN_DEG,
                     gimbal_max_deg: float = GIMBAL_MAX_DEG):
    """Return (x_cam, y_cam, z_cam) in ENU from body FLU axes. Inputs have shape (3,) or (N, 3)."""
    xb, yb, zb = (np.asarray(a, float) for a in (xb, yb, zb))
    gam = math.radians(cam_tilt_deg)
    if gimbal:
        g = gimbal_angle_rad(xb[..., 2], zb[..., 2], gam, math.radians(gimbal_min_deg), math.radians(gimbal_max_deg))
        c, s = np.cos(g)[..., None], np.sin(g)[..., None]
    else:
        c, s = math.cos(gam), math.sin(gam)
    return c * xb - s * zb, yb, s * xb + c * zb


def camera_axes_R(R_body: np.ndarray, cam_tilt_deg: float, gimbal: bool = False, gimbal_min_deg: float = GIMBAL_MIN_DEG,
                  gimbal_max_deg: float = GIMBAL_MAX_DEG) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (x_cam, y_cam, z_cam) in ENU from a 3x3 body rotation matrix (columns = body FLU axes in ENU)."""
    R = np.asarray(R_body, float)
    return camera_axes_body(R[:, 0], R[:, 1], R[:, 2], cam_tilt_deg, gimbal, gimbal_min_deg, gimbal_max_deg)


def mount_kw(prm) -> dict:
    """Extract camera mount keyword arguments from PlannerParams (or an object with matching fields)."""
    return dict(gimbal=bool(getattr(prm, "cam_gimbal", False)),
                gimbal_min_deg=float(getattr(prm, "gimbal_min_deg", GIMBAL_MIN_DEG)),
                gimbal_max_deg=float(getattr(prm, "gimbal_max_deg", GIMBAL_MAX_DEG)))
