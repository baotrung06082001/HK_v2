"""core/visual.py — visual bounding-box bias correction for open-loop target tracking.

In open-loop flight on a frozen prediction table, target prediction error accumulates over time;
without visual feedback, the drone aims at the predicted position until the target drifts out of
frame. Pure Python (no ROS/GUI):

  * VisualCorrector — projects the bounding-box center ray in ENU (pinhole intrinsics from FOV,
    camera mount angle, and measured drone attitude) to update the bearing-perpendicular target
    position bias quickly. Because bbox pixel size has much higher variance than bearing, range
    correction along the line of sight uses a slow gain on a windowed median of relative bbox
    diagonal residuals. The planner tracks prediction + bias, keeping the target horizontally
    centered while preserving commanded altitude.

Camera convention (matching core/planner.camera_axes and core/camera_mount.py):
  x_cam = optical axis (body +x tilted down by cam_tilt if fixed, or pitched down from horizon
          by cam_tilt if gimbal-stabilized), y_cam = body +y (left), z_cam = up;
  pixel u increases right (-y_cam), v increases down (-z_cam), origin at top-left, principal point
  at (W/2, H/2), distortion-free pinhole model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

from core.camera_mount import camera_axes_R


def focal_px(width: float, height: float, fov_h_deg: float, fov_v_deg: float) -> Tuple[float, float]:
    return (0.5 * width / math.tan(math.radians(fov_h_deg) / 2), 0.5 * height / math.tan(math.radians(fov_v_deg) / 2))


def camera_axes_from_R(R_body: np.ndarray, cam_tilt_deg: float, gimbal: bool = False, gimbal_min_deg: float = -90.0,
                       gimbal_max_deg: float = 90.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R_body: 3x3 matrix whose columns are body FLU axes in ENU. Returns (x_cam, y_cam, z_cam) in ENU."""
    return camera_axes_R(R_body, cam_tilt_deg, gimbal, gimbal_min_deg, gimbal_max_deg)


def pixel_ray_enu(u: float, v: float, width: float, height: float, fov_h_deg: float, fov_v_deg: float,
                  cam_tilt_deg: float, R_body: np.ndarray, gimbal: bool = False, gimbal_min_deg: float = -90.0,
                  gimbal_max_deg: float = 90.0) -> np.ndarray:
    """Unit ENU ray from camera optical center through pixel (u, v)."""
    fx, fy = focal_px(width, height, fov_h_deg, fov_v_deg)
    xc, yc, zc = camera_axes_from_R(np.asarray(R_body, float), cam_tilt_deg, gimbal, gimbal_min_deg, gimbal_max_deg)
    d = xc - ((u - 0.5 * width) / fx) * yc - ((v - 0.5 * height) / fy) * zc
    return d / np.linalg.norm(d)


def bbox_center_angles(bbox, width: float, height: float, fov_h_deg: float, fov_v_deg: float) -> Tuple[float, float]:
    """(horizontal, vertical) angle [rad] of bbox center relative to optical axis; positive = right / below center."""
    fx, fy = focal_px(width, height, fov_h_deg, fov_v_deg)
    uc, vc = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
    return math.atan((uc - 0.5 * width) / fx), math.atan((vc - 0.5 * height) / fy)


def quat_to_R(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert body-to-world quaternion (x, y, z, w) to a 3x3 rotation matrix (columns = body axes in world)."""
    x, y, z, w = qx, qy, qz, qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass(frozen=True)
class VisualConfig:
    gain: float = 0.2             # bearing-perpendicular gain per bbox (~10-20 Hz): bias += gain * innovation (~0.25-0.5 s tau)
    range_gain: float = 0.02      # along-LOS range gain from bbox size (noisier): slow ~3-5 s time constant
    range_window_s: float = 1.0   # median window duration for relative range residuals
    range_init_n: int = 10        # number of initial bboxes used to calibrate K = diag_px * range once
    gate_m: float = 8.0           # bearing innovation > max(gate_m, gate_frac * d) rejected as outlier
    gate_frac: float = 0.5        # 0.5 * d corresponds to ~27 deg off predicted bearing
    range_gate_frac: float = 0.6  # skip range update when |r_bbox / d - 1| exceeds this threshold
    min_h_px: float = 3.0
    range_max_rel_rate: float = 0.3   # disable range update when predicted |d_dot| / d exceeds this (1/s): rapid passes
                                      # amplify image/attitude timestamp lag into large along-LOS bias; 0 = disabled
    size_gate: float = 2.0        # once K is calibrated, reject bbox if diag / (K / d) lies outside [1/size_gate, size_gate]
    max_target_span_m: float = 25.0   # physical size ceiling (m) for rejecting full-frame terrain false positives at range
    max_bias_m: float = 300.0
    rate_gain: float = 0.02       # alpha-beta drift rate gain: bias_rate += rate_gain * innovation per bbox [1/s]
    max_rate_mps: float = 5.0     # cap on estimated drift velocity
    coast_s: float = 20.0         # on detection loss, extrapolate bias using drift rate up to this duration, then hold


@dataclass
class VisualCorrector:
    """Alpha-beta filter estimating position bias and drift rate between the true target and a frozen
    prediction table. Bearing updates run every bbox with `gain`; along-LOS range uses r = K / diag
    with `K` calibrated once from the first `range_init_n` detections and updated slowly via `range_gain`.
    During detection dropouts, `bias_at(t)` coasts along the learned drift rate up to `coast_s`."""
    cfg: VisualConfig = field(default_factory=VisualConfig)
    bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bias_rate: np.ndarray = field(default_factory=lambda: np.zeros(3))
    t_bias: Optional[float] = None
    K_px_m: Optional[float] = None           # bbox diagonal (px) * range (m), assuming a rigid target
    n_updates: int = 0
    n_rejected: int = 0
    n_size_rejected: int = 0
    last_innov_m: float = math.nan
    _init: list = field(default_factory=list)
    _size: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=200))
    _last_d: Optional[Tuple[float, float]] = None

    def bias_at(self, t: float) -> np.ndarray:
        if self.t_bias is None:
            return self.bias.copy()
        return self.bias + self.bias_rate * float(np.clip(t - self.t_bias, 0.0, self.cfg.coast_s))

    def rate_at(self, t: float) -> np.ndarray:
        """Effective drift rate at t (zero once the coast window has elapsed)."""
        if self.t_bias is None or t - self.t_bias > self.cfg.coast_s:
            return np.zeros(3)
        return self.bias_rate.copy()

    def reset(self) -> None:
        self.bias = np.zeros(3)
        self.bias_rate = np.zeros(3)
        self.t_bias = None
        self.K_px_m = None
        self.n_updates = self.n_rejected = self.n_size_rejected = 0
        self.last_innov_m = math.nan
        self._init.clear()
        self._size.clear()
        self._last_d = None

    def update(self, bbox, width: float, height: float, cam_p: np.ndarray, R_body: np.ndarray, p_pred: np.ndarray,
               fov_h_deg: float, fov_v_deg: float, cam_tilt_deg: float, t_img: Optional[float] = None,
               mount: Optional[dict] = None) -> bool:
        """Ingest one bbox (image width x height, camera pose at capture) and the un-biased predicted target
        position at the same timestamp. Returns True if the bias estimate was updated."""
        h_px = float(bbox[3]) - float(bbox[1])
        if h_px < self.cfg.min_h_px:
            return False
        uc, vc = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        ray = pixel_ray_enu(uc, vc, width, height, fov_h_deg, fov_v_deg, cam_tilt_deg, R_body, **(mount or {}))
        cam_p = np.asarray(cam_p, float)
        t = float(t_img) if t_img is not None else (self.t_bias + 0.05 if self.t_bias is not None else 0.0)
        b0 = self.bias_at(t)                                  # propagate bias to image timestamp
        p_corr = np.asarray(p_pred, float) + b0
        d_corr = float(np.linalg.norm(p_corr - cam_p))
        w_px = float(bbox[2]) - float(bbox[0])
        diag = math.hypot(w_px, h_px)
        # Reject physically impossible full-frame terrain false positives at range (even when clipped to image edges).
        if self.cfg.max_target_span_m > 0.0 and d_corr > 15.0 and width > 0.0 and height > 0.0:
            w_phys = (w_px / width) * 2.0 * d_corr * math.tan(0.5 * math.radians(fov_h_deg))
            h_phys = (h_px / height) * 2.0 * d_corr * math.tan(0.5 * math.radians(fov_v_deg))
            if max(w_phys, h_phys) > self.cfg.max_target_span_m:
                self.n_size_rejected += 1
                return False
        clipped = bbox[0] <= 1 or bbox[1] <= 1 or bbox[2] >= width - 1 or bbox[3] >= height - 1
        if self.K_px_m is not None and not clipped:          # bbox scale must be consistent with estimated range
            q = diag / (self.K_px_m / max(d_corr, 1e-3))
            if not (1.0 / self.cfg.size_gate <= q <= self.cfg.size_gate):
                self.n_size_rejected += 1
                return False
        innov = cam_p + d_corr * ray - p_corr                 # perpendicular to LOS (bearing-only), |innov| ~= d * angle_err
        self.last_innov_m = float(np.linalg.norm(innov))
        if self.last_innov_m > max(self.cfg.gate_m, self.cfg.gate_frac * d_corr):
            self.n_rejected += 1
            return False
        step = self.cfg.gain * innov
        # ---- range correction from bbox size (skip bboxes clipped at image edges)
        fast = False
        if self._last_d is not None and t > self._last_d[0] and self.cfg.range_max_rel_rate > 0:
            fast = abs(d_corr - self._last_d[1]) / (t - self._last_d[0]) > self.cfg.range_max_rel_rate * d_corr
        self._last_d = (t, d_corr)
        if not clipped and not fast:
            if self.K_px_m is None:
                self._init.append(diag * d_corr)
                if len(self._init) >= self.cfg.range_init_n:
                    self.K_px_m = float(np.median(self._init))
            else:
                # Take the windowed median of the slowly-varying relative residual (r_bbox / d - 1) rather than raw
                # bbox size, avoiding lag-induced along-LOS bias during rapid range changes.
                q = self.K_px_m / diag / max(d_corr, 1e-6) - 1.0
                self._size.append((t, q))
                q_med = float(np.median([x for tt, x in self._size if tt >= t - self.cfg.range_window_s]))
                if abs(q_med) <= self.cfg.range_gate_frac:
                    u = (p_corr - cam_p) / max(d_corr, 1e-6)
                    step = step + self.cfg.range_gain * q_med * d_corr * u
        b = b0 + step
        n = float(np.linalg.norm(b))
        self.bias = b if n <= self.cfg.max_bias_m else b * (self.cfg.max_bias_m / n)
        if self.t_bias is not None and t - self.t_bias > self.cfg.coast_s:
            self.bias_rate = np.zeros(3)                      # after a long dropout: re-learn drift rate from scratch
        rate = self.bias_rate + (self.cfg.rate_gain / max(self.cfg.gain, 1e-9)) * step
        nr = float(np.linalg.norm(rate))
        self.bias_rate = rate if nr <= self.cfg.max_rate_mps else rate * (self.cfg.max_rate_mps / nr)
        self.t_bias = t
        self.n_updates += 1
        return True

    def status(self) -> dict:
        return dict(vis_bias_enu=[round(float(x), 3) for x in self.bias], vis_rate_enu=[round(float(x), 3) for x in self.bias_rate],
                    vis_updates=self.n_updates,
                    vis_rejected=self.n_rejected, vis_size_rejected=self.n_size_rejected, vis_K_px_m=self.K_px_m)
