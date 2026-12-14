"""ros2_nodes/eval_core.py — closed-loop evaluation metrics against ground-truth target state (pure Python, no rclpy).

  * true follow point T = p_target + R(psi_target)*[dx, dy] + h*e_z (CONVENTIONS §4, matching gui/session.py)
  * arrival criterion: |p - T| <= pos_tol and |v - v*| <= vel_tol, where v* = achievable_velocity(v_target)
  * target-in-FOV check: uses measured drone attitude (body FLU -> ENU quaternion) with camera pitched cam_tilt from x_b
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from core.camera_mount import camera_axes_R, mount_kw
from core.planner_api import PlannerParams


def quat_to_R(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Body-to-ENU rotation matrix; columns are x_b, y_b, z_b."""
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def fov_margin_deg(p_drone: np.ndarray, R_body: np.ndarray, p_car: np.ndarray, prm: PlannerParams) -> float:
    """Angular margin [deg] of target center inside FOV (negative = outside), fixed or pitch-gimballed camera."""
    ux, uy, uz = camera_axes_R(R_body, prm.cam_tilt_deg, **mount_kw(prm))
    r = np.asarray(p_car, float) - np.asarray(p_drone, float)
    x, y, z = float(r @ ux), float(r @ uy), float(r @ uz)
    if x <= 1e-6:
        return -90.0
    az, el = math.degrees(math.atan2(abs(y), x)), math.degrees(math.atan2(abs(z), x))
    return min(0.5 * prm.fov_h_deg - az, 0.5 * prm.fov_v_deg - el)


def follow_point_true(p_car: np.ndarray, psi_car: float, prm: PlannerParams) -> np.ndarray:
    c, s = math.cos(psi_car), math.sin(psi_car)
    return np.array([p_car[0] + c * prm.offset_dx_m - s * prm.offset_dy_m,
                     p_car[1] + s * prm.offset_dx_m + c * prm.offset_dy_m, p_car[2] + prm.offset_h_m])


def detect_red_blob(rgb: np.ndarray, min_px: int = 4) -> Optional[dict]:
    """Detect red target body in RGB8 HxWx3 image. Returns centroid (u, v px), bbox, pixel count, or None if fewer
    than `min_px` red pixels. Uses channel-ratio thresholds (R >> G, B) for shadow robustness against grass/road/sky."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("expected HxWx3 image")
    r, g, b = (rgb[..., i].astype(np.int32) for i in range(3))
    mask = (r >= 60) & (r >= 2 * g + 10) & (r >= 2 * b + 10)
    n = int(mask.sum())
    if n < min_px:
        return None
    vs, us = np.nonzero(mask)
    return dict(u=float(us.mean()), v=float(vs.mean()), n_px=n,
                bbox=(int(us.min()), int(vs.min()), int(us.max()), int(vs.max())))


@dataclass
class ChaseMetrics:
    COLUMNS = ("t_s", "pE_m", "pN_m", "pU_m", "car_E_m", "car_N_m", "car_U_m", "d_car_m", "d_follow_m", "dv_mps",
               "fov_margin_deg")
    prm: PlannerParams
    pos_tol_m: float = 3.0
    vel_tol_mps: float = 2.0
    t_go: Optional[float] = None
    t_arrive: Optional[float] = None          # seconds since Go
    d_min_m: float = math.inf
    rows: List[tuple] = field(default_factory=list)

    def add(self, t: float, p: np.ndarray, v: np.ndarray, R_body: np.ndarray, car_p: np.ndarray, car_v: np.ndarray,
            car_psi: float) -> tuple:
        from core.planner import achievable_velocity
        T = follow_point_true(car_p, car_psi, self.prm)
        d_follow = float(np.linalg.norm(p - T))
        d_car = float(np.linalg.norm(p - car_p))
        dv = float(np.linalg.norm(v - achievable_velocity(np.asarray(car_v, float), self.prm)))
        fov = fov_margin_deg(p, R_body, car_p, self.prm)
        if self.t_go is not None and t >= self.t_go:
            self.d_min_m = min(self.d_min_m, d_car)
            if self.t_arrive is None and d_follow <= self.pos_tol_m and dv <= self.vel_tol_mps:
                self.t_arrive = t - self.t_go
        row = (t, *p, *car_p, d_car, d_follow, dv, fov)
        self.rows.append(row)
        return row

    def summary(self) -> dict:
        a = np.array(self.rows, float) if self.rows else np.zeros((0, len(self.COLUMNS)))
        D_FOLLOW, DV, FOV = (self.COLUMNS.index(c) for c in ("d_follow_m", "dv_mps", "fov_margin_deg"))
        out = dict(t_go=self.t_go, t_arrive_s=self.t_arrive, d_min_car_m=None if math.isinf(self.d_min_m) else self.d_min_m,
                   n_samples=int(len(a)))
        if self.t_go is not None and self.t_arrive is not None:
            after = a[a[:, 0] >= self.t_go + self.t_arrive]
            if len(after):
                out.update(follow_err_median_m=float(np.median(after[:, D_FOLLOW])),
                           follow_err_p95_m=float(np.percentile(after[:, D_FOLLOW], 95)),
                           vel_err_median_mps=float(np.median(after[:, DV])), in_fov_frac=float(np.mean(after[:, FOV] >= 0.0)),
                           follow_s=float(after[-1, 0] - after[0, 0]))
        return out



@dataclass
class DetectionStats:
    """Post-Go detector_node bbox statistics cross-checked against geometric FOV (measured attitude + true target pose):
    recall = TRACK while target is in FOV; out_but_track = bbox reported while target is outside FOV (likely false positive)."""
    n: int = 0
    n_track: int = 0
    n_geom_in: int = 0
    n_geom_in_track: int = 0
    n_geom_out_track: int = 0
    confs: List[float] = field(default_factory=list)
    pipeline_ms: List[float] = field(default_factory=list)

    def add(self, det: dict, geom_in: Optional[bool]) -> None:
        tr = det.get("bbox") is not None
        self.n += 1
        self.n_track += tr
        if det.get("pipeline_ms") is not None:
            self.pipeline_ms.append(float(det["pipeline_ms"]))
        if tr and det.get("conf") is not None:
            self.confs.append(float(det["conf"]))
        if geom_in is None:
            return
        self.n_geom_in += geom_in
        self.n_geom_in_track += geom_in and tr
        self.n_geom_out_track += (not geom_in) and tr

    def summary(self) -> dict:
        med = lambda x: float(np.median(x)) if x else None
        return dict(n=self.n, n_track=self.n_track, track_frac=self.n_track / self.n if self.n else None,
                    n_geom_in=self.n_geom_in, recall_geom_in=self.n_geom_in_track / self.n_geom_in if self.n_geom_in else None,
                    n_track_geom_out=self.n_geom_out_track, conf_median=med(self.confs),
                    pipeline_ms_median=med(self.pipeline_ms))


def rpy_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Intrinsic ZYX Euler angles (roll, pitch, yaw) [rad] -> unit quaternion (x, y, z, w)."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class BallisticCrash:
    """Post-impact ballistic free-fall and chaotic 3-axis tumble for the struck target.

    Computes initial velocity via inelastic linear-momentum conservation between interceptor
    (m_drone = 3.5 kg) and target (m_target = 1.5 kg), then integrates gravity + quadratic
    aerodynamic drag + 3-axis tumble until ground contact.
    """

    def __init__(
        self,
        p0: np.ndarray,
        v_target: np.ndarray,
        v_drone: Optional[np.ndarray],
        yaw0: float,
        t0: float,
        m_drone_kg: float = 3.5,
        m_target_kg: float = 1.5,
        drag_per_m: float = 0.025,
        ground_z_m: float = 0.20,
    ) -> None:
        self.p = np.asarray(p0, dtype=np.float64).copy()
        vt = np.asarray(v_target, dtype=np.float64)
        if v_drone is not None:
            vd = np.asarray(v_drone, dtype=np.float64)
            # Inelastic momentum conservation: heavy interceptor carries lighter target forward
            self.v = (m_drone_kg * vd + m_target_kg * vt) / (m_drone_kg + m_target_kg)
        else:
            self.v = vt.copy()
        # Slight downward kick on structural failure
        self.v[2] = min(float(self.v[2]), 0.0) - 1.2
        self.rpy = np.array([0.0, 0.0, float(yaw0)], dtype=np.float64)
        self.omega = np.array([5.8, -4.4, 3.6], dtype=np.float64)   # rad/s chaotic tumble rates
        self.t_last = float(t0)
        self.drag_per_m = float(drag_per_m)
        self.ground_z_m = float(ground_z_m)
        self.on_ground = self.p[2] <= self.ground_z_m

    def step(self, t_now: float) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float, float]]:
        """Advance ballistic state to t_now; returns (p_enu, v_enu, q_xyzw)."""
        dt = max(0.0, min(float(t_now) - self.t_last, 0.1))
        self.t_last = float(t_now)
        if not self.on_ground and dt > 0.0:
            n_sub = max(1, int(math.ceil(dt / 0.01)))
            h = dt / n_sub
            for _ in range(n_sub):
                spd = float(np.linalg.norm(self.v))
                acc = np.array([0.0, 0.0, -9.80665], dtype=np.float64) - self.drag_per_m * spd * self.v
                self.v += acc * h
                self.p += self.v * h
                self.rpy += self.omega * h
                self.omega *= math.exp(-0.12 * h)
                if self.p[2] <= self.ground_z_m:
                    self.p[2] = self.ground_z_m
                    self.v[:] = 0.0
                    self.omega[:] = 0.0
                    self.rpy[0] = 0.0
                    self.rpy[1] = 0.0
                    self.on_ground = True
                    break
        q = rpy_to_quat_xyzw(float(self.rpy[0]), float(self.rpy[1]), float(self.rpy[2]))
        return self.p.copy(), self.v.copy(), q
