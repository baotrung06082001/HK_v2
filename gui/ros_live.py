"""gui/ros_live.py — bridge between a running Gazebo + SITL + ROS 2 simulation and the GUI map/3D/tables.

  * LiveState    (pure Python, unit-tested): aggregates decoded ROS messages into a FrameSnapshot matching Session.
  * RosLink      : rclpy node on a background thread subscribing to /chase/* topics and calling /chase/go.
                   Imports rclpy lazily so the GUI can still run without ROS.
  * StackProcess : launches `run_chase_sim.sh` in its own process group; Stop sends SIGTERM then SIGKILL to the group.

Snapshot values come from the live simulation: ground-truth target (/chase/car/truth), SITL drone pose,
and chase_node predictions/plans. ROS prediction tables carry marginal sigmas only, so drawn covariance ellipses
are axis-aligned (diagonal covariance, ignoring E-N cross-correlation).
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Deque, List, Optional, Sequence

import numpy as np

from core.geo import GeoFrame
from core.io_schema import COLUMNS, Measurement, PredictionTable
from core.camera_mount import camera_axes_R, mount_kw
from core.planner_api import PlannerParams, PlanTable
from core.zoom import offset_norm, scale_offset_horizontal
from core.predictor import ENUPrediction

from .radar_tracks import RADAR_IMPACT_TIMEOUT_S
from .snapshot import FrameSnapshot, MISSION_CONFIRM_DELAY_S, MeasEvent, estimate_throttle_pct, infer_target_category

PATH_DT_S = 0.2                  # Sampling interval for displayed paths (truth, drone, estimate)
MAX_PATH = 20000


def quat_to_R(x: float, y: float, z: float, w: float) -> np.ndarray:
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def car_in_fov(p_drone, R_body: np.ndarray, p_car, prm: PlannerParams) -> bool:
    """Return True if the target center lies inside the camera FOV (fixed or pitch gimbal, core/camera_mount)."""
    ux, uy, uz = camera_axes_R(R_body, prm.cam_tilt_deg, **mount_kw(prm))
    r = np.asarray(p_car, float) - np.asarray(p_drone, float)
    x, y, z = float(r @ ux), float(r @ uy), float(r @ uz)
    if x <= 1e-6:
        return False
    return math.degrees(math.atan2(abs(y), x)) <= 0.5 * prm.fov_h_deg and math.degrees(math.atan2(abs(z), x)) <= 0.5 * prm.fov_v_deg


def follow_point(p_car, psi: float, prm: PlannerParams) -> np.ndarray:
    c, s = math.cos(psi), math.sin(psi)
    return np.array([p_car[0] + c * prm.offset_dx_m - s * prm.offset_dy_m,
                     p_car[1] + s * prm.offset_dx_m + c * prm.offset_dy_m, p_car[2] + prm.offset_h_m])


def prediction_from_json(s: str, frame: GeoFrame) -> tuple:
    """Decode (PredictionTable, ENUPrediction) from ros2_nodes/codec.prediction_to_json (marginal sigma -> diagonal cov)."""
    d = json.loads(s)
    if d.get("columns") != list(COLUMNS):
        raise ValueError("prediction table columns do not match current schema")
    rows = np.array(d["rows"], float)
    table = PredictionTable(**{c: rows[:, i] for i, c in enumerate(COLUMNS)}, t_ref_s=d.get("t_ref_s"),
                            clock=d.get("clock", "SIM"), model=d.get("model", ""))
    p, v, sp, sv = table.to_enu(frame)
    n = len(table)
    cov = np.zeros((n, 4, 4))
    for i, s_ in enumerate((sp[:, 0], sp[:, 1], sv[:, 0], sv[:, 1])):
        cov[:, i, i] = s_ ** 2
    psi = np.where(np.hypot(v[:, 0], v[:, 1]) > 0.5, np.arctan2(v[:, 1], v[:, 0]), np.nan)
    t_ref = float(d["t_ref_s"]) if d.get("t_ref_s") is not None else float(table.t_s[0]) - 0.5
    pred = ENUPrediction(t_ref_s=t_ref, t_s=table.t_s.copy(), p_enu=p, v_enu=v, sigma_p_enu=sp, sigma_v_enu=sv,
                         cov_pv_en=cov, psi_rad=psi, model=table.model, clock=table.clock)
    return table, pred


def plan_from_json(s: str) -> PlanTable:
    from ros2_nodes.codec import plan_from_json as _p      # Pure json/numpy codec, no rclpy dependency
    return _p(s)


class _Path:
    def __init__(self) -> None:
        self.rows: List[np.ndarray] = []
        self.t_last = -math.inf
        self._cached: Optional[np.ndarray] = None

    def add(self, t: float, p) -> None:
        if t - self.t_last >= PATH_DT_S:
            self.rows.append(np.asarray(p, float)[:3].copy())
            self.t_last = t
            if len(self.rows) > MAX_PATH:
                del self.rows[: len(self.rows) - MAX_PATH]
            self._cached = None

    def array(self) -> np.ndarray:
        if self._cached is None:
            self._cached = np.array(self.rows) if self.rows else np.zeros((0, 3))
        return self._cached


class LiveState:
    """Thread-safe display state fed by ROS callbacks (call on_* from any thread; snapshot() from GUI thread)."""

    def __init__(self, frame: GeoFrame, prm: PlannerParams, scenario_name: str = "") -> None:
        self.frame, self.prm, self.name = frame, prm, scenario_name
        self.lock = threading.Lock()
        self.t_now = 0.0
        self.t0: Optional[float] = None
        self.truth = self.truth_vel = self.truth_psi = None
        self.truth_path, self.drone_path, self.est_path = _Path(), _Path(), _Path()
        self.drone = None                       # (p, v, R)
        self._drone_prev = None                 # (t_s, v_enu) for acceleration estimate
        self._drone_acc = None                  # filtered 3D acceleration [m/s^2]
        self.est = None                         # (p, v, psi, sigma_en)
        self.meas_pts: Deque[np.ndarray] = deque(maxlen=4000)
        self._meas_pts_cache: Optional[np.ndarray] = None
        self._meas_pts_cache_n: int = -1
        self.meas_t_rx: Deque[float] = deque(maxlen=4000)   # ROS receive timestamps for each point in meas_pts
        self.meas_last = None                   # (p, v)
        self.meas_hist: Deque[tuple] = deque(maxlen=50)     # Recent (t_rx, p, v) for finding last message before Go
        self._meas_last_go = None                           # Cached (t_go, (p, v) | None)
        self.events: Deque[MeasEvent] = deque(maxlen=200)
        self.n_meas = 0
        self.log_version = 0
        self.table: Optional[PredictionTable] = None
        self.pred: Optional[ENUPrediction] = None
        self.pred_version = 0
        self.plan: Optional[PlanTable] = None
        self.plan_version = 0
        self.preview: Optional[PlanTable] = None   # /chase/plan/preview: displayed only before Go
        self.status: dict = {}
        self.image: Optional[np.ndarray] = None
        self.image_t = math.nan
        self.image_version = 0
        self.n_images = 0
        self.detection: Optional[dict] = None    # Latest /chase/camera/detection (detector_node)
        self.n_detections = 0
        self.target_impacted: bool = False
        self.t_impact: float = math.nan
        self.t_target_lost: float = math.nan
        self.mission_accomplished: bool = False
        self.t_accomplished: float = math.nan
        self.fov_disconnected: bool = False
        # Ground-truth evaluation metrics (after Let's go)
        self.d_min = math.inf
        self.t_arr_true = self.t_arr_pred = math.nan
        self.arr_steady_offset_m = math.nan     # Remaining offset when chase_node declares steady-state ARRIVED
        self.fov_in = self.fov_n = 0
        self.in_fov_now: Optional[bool] = None
        self.d_follow_true = self.d_follow_pred = math.nan
        self.errors: List[str] = []

    # ------------------------------------------------------------------ incoming messages
    def _clock(self, t: float) -> None:
        if t > 0:
            self.t_now = max(self.t_now, t)
            if self.t0 is None:
                self.t0 = t
            if self.target_impacted and not self.mission_accomplished:
                self._update_mission_completion()

    def _update_mission_completion(self) -> None:
        """Advance post-impact radar confirmation (must be called under self.lock)."""
        if not self.target_impacted or self.mission_accomplished:
            return
        has_live_scan = (
            self.meas_last is not None
            and bool(self.meas_t_rx)
            and (self.t_now - float(self.meas_t_rx[-1])) <= RADAR_IMPACT_TIMEOUT_S
        )
        if has_live_scan:
            self.t_target_lost = math.nan
            return
        if math.isnan(self.t_target_lost):
            self.t_target_lost = float(self.t_now)
        if (self.t_now - self.t_target_lost) >= MISSION_CONFIRM_DELAY_S:
            self.mission_accomplished = True
            self.t_accomplished = float(self.t_now)

    def on_truth(self, t: float, p, v, q) -> None:
        with self.lock:
            self._clock(t)
            self.truth, self.truth_vel = np.asarray(p, float), np.asarray(v, float)
            self.truth_psi = 2.0 * math.atan2(q[2], q[3])
            self.truth_path.add(t, p)
            self._update_metrics(t)

    def on_drone(self, t: float, p, v, q) -> None:
        with self.lock:
            self._clock(t)
            pv = np.asarray(p, float)
            vv = np.asarray(v, float)
            if self._drone_prev is not None:
                dt = t - self._drone_prev[0]
                if 0.005 < dt < 0.5:
                    a_raw = (vv - self._drone_prev[1]) / dt
                    self._drone_acc = a_raw if self._drone_acc is None else 0.7 * self._drone_acc + 0.3 * a_raw
            self._drone_prev = (t, vv.copy())
            self.drone = (pv, vv, quat_to_R(*q))
            self.drone_path.add(t, p)

    def on_estimate(self, t: float, p, v, q, sigma_en=None) -> None:
        with self.lock:
            self._clock(t)
            psi = math.atan2(v[1], v[0]) if math.hypot(v[0], v[1]) > 0.5 else 2.0 * math.atan2(q[2], q[3])
            self.est = (np.asarray(p, float), np.asarray(v, float), psi,
                        None if sigma_en is None else np.asarray(sigma_en, float))
            self.est_path.add(t, p)

    def on_measurement(self, s: str, t_rx: float) -> None:
        from ros2_nodes.codec import measurement_from_json
        try:
            m: Measurement = measurement_from_json(s)
            me = m.to_enu(self.frame)
        except Exception as e:
            self._err(f"measurement: {e}")
            return
        with self.lock:
            self._clock(t_rx)
            self.n_meas += 1
            if me.pos_en is None:
                return
            up = me.up if me.up is not None else math.nan
            p = np.array([me.pos_en[0], me.pos_en[1], up])
            v = None
            if me.vel_en is not None:
                v = np.array([me.vel_en[0], me.vel_en[1], me.vel_up if me.vel_up is not None else math.nan])
            self.meas_pts.append(p)
            self.meas_t_rx.append(t_rx)
            self.meas_last = (p, v)
            self.meas_hist.append((t_rx, p, v))
            self.events.append(MeasEvent(t_rx_s=t_rx, t_meas_s=me.t_meas_s, delay_s=t_rx - me.t_meas_s, e_m=float(p[0]),
                                         n_m=float(p[1]), status="rx", nis=math.nan, oosm=False))
            self.log_version += 1

    def _used_measurements(self, st: dict):
        """Return (points_to_plot, last_pos_vel) respecting open-loop freeze: after t_go in open-loop mode,
        keep only measurements received before t_go (matching chase_node's frozen EKF behavior)."""
        pts = np.array(self.meas_pts) if self.meas_pts else np.zeros((0, 3))
        t_go = self.t_go
        if bool(st.get("closed_loop", False)) or not math.isfinite(t_go):
            return pts, self.meas_last
        if len(pts):
            pts = pts[np.asarray(self.meas_t_rx) < t_go]
        if self._meas_last_go is None or self._meas_last_go[0] != t_go:      # Compute once (meas_hist keeps ~5 s)
            self._meas_last_go = (t_go, next(((p, v) for t, p, v in reversed(self.meas_hist) if t < t_go), None))
        return pts, self._meas_last_go[1]

    def on_prediction(self, s: str) -> None:
        try:
            table, pred = prediction_from_json(s, self.frame)
        except Exception as e:
            self._err(f"prediction: {e}")
            return
        with self.lock:
            self.table, self.pred = table, pred
            self.pred_version += 1

    def on_plan(self, s: str) -> None:
        try:
            plan = plan_from_json(s)
        except Exception as e:
            self._err(f"plan: {e}")
            return
        with self.lock:
            self.plan = plan
            self.plan_version += 1

    def on_preview(self, s: str) -> None:
        try:
            plan = plan_from_json(s)
        except Exception as e:
            self._err(f"plan preview: {e}")
            return
        with self.lock:
            if self.plan is None:               # Ignore late previews once an active flight plan exists after Go
                self.preview = plan
                self.plan_version += 1

    def on_status(self, s: str) -> None:
        try:
            d = json.loads(s)
        except ValueError:
            return
        with self.lock:
            self.status = d
            self._arrival_from_status(d)

    def _arrival_from_status(self, d: dict) -> None:
        """Record ARRIVED timestamp reported by chase_node (core/pipeline); GUI displays and triggers breakpoint from it."""
        ta = d.get("t_arrive_s")
        if not math.isnan(self.t_arr_pred) or ta is None:
            return
        try:
            ta = float(ta)
        except (TypeError, ValueError):
            return
        if math.isfinite(ta):
            self.t_arr_pred = ta
            if d.get("arrive_mode") == "steady":
                try:
                    self.arr_steady_offset_m = float(d.get("arrive_d_m"))
                except (TypeError, ValueError):
                    pass

    def on_impact(self, s: str, t_rx: float) -> None:
        with self.lock:
            self._clock(t_rx)
            self.target_impacted = True
            self.fov_disconnected = True
            if math.isnan(self.t_impact):
                self.t_impact = float(t_rx) if t_rx > 0.0 else float(self.t_now)
            # Sever live camera feed and optical detector state for the impacted interceptor immediately
            self.image = None
            self.image_t = math.nan
            self.detection = None
            self.image_version += 1
            self._update_mission_completion()

    def on_detection(self, s: str) -> None:
        from ros2_nodes.codec import detection_from_json
        try:
            d = detection_from_json(s)
        except Exception as e:
            self._err(f"detection: {e}")
            return
        with self.lock:
            if self.fov_disconnected:
                return
            self.detection = d
            self.n_detections += 1

    def latest_detection(self) -> Optional[dict]:
        with self.lock:
            return None if self.fov_disconnected else self.detection

    def on_image(self, t: float, rgb: np.ndarray) -> None:
        with self.lock:
            self._clock(t)
            if self.fov_disconnected:
                return
            self.image, self.image_t = rgb, t
            self.image_version += 1
            self.n_images += 1

    def latest_image(self):
        with self.lock:
            if self.fov_disconnected:
                return None, math.nan, self.image_version
            return self.image, self.image_t, self.image_version

    def _err(self, msg: str) -> None:
        with self.lock:
            self.errors.append(msg)
            del self.errors[:-20]

    # ------------------------------------------------------------------ metrics
    @property
    def t_go(self) -> float:
        t = self.status.get("t_go")
        return float(t) if t is not None else math.nan

    def _update_metrics(self, t: float) -> None:
        """Update ground-truth tracking metrics on new truth sample (caller holds self.lock)."""
        t_go = self.t_go
        if not math.isfinite(t_go) or t < t_go or self.drone is None:
            return
        p, v, R = self.drone
        prm = self.prm
        self.d_min = min(self.d_min, float(np.linalg.norm(p - self.truth)))
        self.in_fov_now = car_in_fov(p, R, self.truth, prm)
        self.fov_n += 1
        self.fov_in += self.in_fov_now
        tol_p, tol_v = prm.capture_pos_tol_m, prm.capture_vel_tol_mps
        prm = self._follow_prm()                  # Use chase_node's active follow distance (adjusted by Zoom)
        T = follow_point(self.truth, self.truth_psi, prm)
        self.d_follow_true = float(np.linalg.norm(p - T))
        if math.isnan(self.t_arr_true) and self.d_follow_true <= tol_p and np.linalg.norm(v - self.truth_vel) <= tol_v:
            self.t_arr_true = t - t_go
        if self.est is not None:
            pe, ve, psi_e, _ = self.est
            psi_e = psi_e if math.isfinite(psi_e) else self.truth_psi
            self.d_follow_pred = float(np.linalg.norm(p - follow_point(pe, psi_e, prm)))
            # ARRIVED (t_arr_pred) is sourced from chase_node status (_arrival_from_status), not computed here

    def _follow_prm(self) -> PlannerParams:
        """Return GUI PlannerParams with follow offset scaled to status['follow_dist_m'] (matching core/pipeline Zoom)."""
        prm = self.prm
        d = self.status.get("follow_dist_m")
        try:
            d = float(d)
        except (TypeError, ValueError):
            return prm
        if not math.isfinite(d) or d <= 0 or abs(d - offset_norm(prm.offset_dx_m, prm.offset_dy_m, prm.offset_h_m)) < 1e-6:
            return prm
        try:
            dx, dy, h = scale_offset_horizontal(prm.offset_dx_m, prm.offset_dy_m, prm.offset_h_m, d)
        except ValueError:
            return prm
        return replace(prm, offset_dx_m=dx, offset_dy_m=dy, offset_h_m=h)

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> FrameSnapshot:
        with self.lock:
            st = self.status
            s = FrameSnapshot(t_now_s=self.t_now, t0_s=self.t0 if self.t0 is not None else 0.0, t1_s=None,
                              source_name=f"Gazebo · {self.name}" if self.name else "Gazebo", has_truth=self.truth is not None,
                              tracking=bool(st.get("tracking", False)))
            s.truth_path = self.truth_path.array() if self.truth is not None else None
            s.truth_now = None if self.truth is None else self.truth.copy()
            s.truth_vel_now = None if self.truth_vel is None else self.truth_vel.copy()
            s.track_path = self.est_path.array()
            if self.est is not None:
                s.est_pos, s.est_vel, s.est_psi, s.est_sigma_pos = self.est[0].copy(), self.est[1].copy(), self.est[2], self.est[3]
            s.meas_xy, last = self._used_measurements(st)
            if last is not None:
                s.meas_pos, s.meas_vel = last
            # Live ISAC radar scans (always reflect actual radar detections, even when interceptor EKF is open-loop/frozen)
            if self.meas_last is not None:
                s.radar_pos = self.meas_last[0].copy()
                s.radar_vel = None if self.meas_last[1] is None else self.meas_last[1].copy()
            if self.meas_t_rx:
                s.radar_t_s = float(self.meas_t_rx[-1])
            if self.meas_pts:
                if self._meas_pts_cache is None or self._meas_pts_cache_n != self.n_meas:
                    self._meas_pts_cache = np.array(self.meas_pts)
                    self._meas_pts_cache_n = self.n_meas
                s.radar_path = self._meas_pts_cache
            self._update_mission_completion()
            s.target_impacted = bool(self.target_impacted)
            s.t_impact_s = float(self.t_impact)
            s.t_target_lost_s = float(self.t_target_lost)
            s.mission_accomplished = bool(self.mission_accomplished)
            s.t_accomplished_s = float(self.t_accomplished)
            s.pred, s.table, s.pred_version = self.pred, self.table, self.pred_version
            if self.drone is not None:
                p, v, R = self.drone
                s.drone_pos, s.drone_vel = p.copy(), v.copy()
                s.drone_acc = np.zeros(3) if self._drone_acc is None else self._drone_acc.copy()
                s.drone_yaw = math.atan2(R[1, 0], R[0, 0])
                s.drone_pitch_rad = math.asin(max(-1.0, min(1.0, float(R[2, 0]))))
                s.drone_roll_rad = math.atan2(float(R[2, 1]), float(R[2, 2]))
                s.drone_throttle_pct = estimate_throttle_pct(
                    p, v, self._drone_acc, v_ref_mps=float(self.prm.v_max_mps), a_max_mps2=float(self.prm.a_max_mps2)
                )
            ref_pos = s.est_pos if s.est_pos is not None else s.truth_now
            s.target_category = infer_target_category(s.source_name, ref_pos)
            s.drone_path = self.drone_path.array()
            s.plan = self.plan if self.plan is not None else self.preview
            s.plan_version = self.plan_version
            s.plan_error = str(st.get("plan_error") or "")
            s.log_version = self.log_version
            s.recent_events = list(self.events)[-60:]
            s.stats = dict(n_meas=float(st.get("n_meas", self.n_meas)), n_gated=float(st.get("n_gated", 0)),
                           n_oosm=0.0, n_images=float(self.n_images))
            s.phase = st.get("phase", "tracking") or "tracking"
            s.closed_loop = bool(st.get("closed_loop", False))
            s.t_go_s = self.t_go
            s.active_model = str(st.get("model") or "")
            s.base_enu, s.base_name = np.zeros(3), "BS (ENU origin)"
            if math.isfinite(s.t_go_s):
                s.d_true_now_m = float(np.linalg.norm(s.drone_pos - s.truth_now)) \
                    if s.drone_pos is not None and s.truth_now is not None else math.nan
                s.d_true_min_m = self.d_min if math.isfinite(self.d_min) else math.nan
                s.in_fov_now = self.in_fov_now
                s.fov_fraction = self.fov_in / self.fov_n if self.fov_n else math.nan
                s.t_arrive_pred_s, s.t_arrive_true_s = self.t_arr_pred, self.t_arr_true
                s.d_follow_pred_m, s.d_follow_true_m = self.d_follow_pred, self.d_follow_true
                s.t_end_s = s.t_go_s + 60.0
            s.last_status = (st.get("plan_status") or "") if st else ""
            return s


class StackProcess:
    """Runs `run_chase_sim.sh` in its own process group and captures merged stdout/stderr lines."""

    def __init__(self, argv: Sequence[str], env: dict, cwd: Path) -> None:
        self.lines: Deque[str] = deque(maxlen=400)
        self.proc = subprocess.Popen(list(argv), cwd=str(cwd), env={**os.environ, **env}, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line.rstrip())

    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self, timeout_s: float = 25.0) -> int:
        """Send SIGTERM to the process group (script cleans up Gazebo/SITL/MAVROS/ROS nodes), then SIGKILL if needed."""
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            t_end = time.monotonic() + timeout_s
            while self.proc.poll() is None and time.monotonic() < t_end:
                time.sleep(0.1)
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(5)
        return self.proc.returncode


def ros_available() -> Optional[str]:
    """Return None if rclpy and message packages are importable, else an error description."""
    try:
        import rclpy  # noqa: F401
        from nav_msgs.msg import Odometry  # noqa: F401
        from sensor_msgs.msg import Image  # noqa: F401
        from std_srvs.srv import Trigger  # noqa: F401
    except Exception as e:                                # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


class RosLink:
    """ROS 2 node `drone_chase_gui` (use_sim_time) running in a background thread to feed LiveState."""

    def __init__(self, state: LiveState) -> None:
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from rclpy.qos import qos_profile_sensor_data
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        from ros2_nodes.codec import (S_GO, T_CAM_IMAGE, T_CAR_EST, T_CAR_TRUTH, T_DRONE_STATE, T_IMPACT, T_MEAS,
                                      T_PLAN, T_PLAN_PREVIEW, T_PRED, T_CAM_DET, T_STATUS, T_ZOOM, T_BEHAVIOR,
                                      image_from_cdr)

        self.state = state
        self.ctx = Context()
        rclpy.init(context=self.ctx)
        self.node = Node("drone_chase_gui", context=self.ctx,
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        n = self.node
        self._Trigger = Trigger

        def stamp(m) -> float:
            return m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec

        def odo(m):
            p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
            return (p.x, p.y, p.z), (v.x, v.y, v.z), (q.x, q.y, q.z, q.w)

        def on_est(m):
            p, v, q = odo(m)
            c = m.pose.covariance
            sig = (math.sqrt(c[0]), math.sqrt(c[7])) if c[0] > 0 and c[7] > 0 else None
            state.on_estimate(stamp(m), p, v, q, sig)

        def on_image(raw):                                # Raw CDR: single copy (rclpy -> bytes), skip Python deserialization
            r = image_from_cdr(raw)
            if r is not None:
                state.on_image(*r)

        n.create_subscription(Odometry, T_CAR_TRUTH, lambda m: state.on_truth(stamp(m), *odo(m)), 10)
        n.create_subscription(Odometry, T_DRONE_STATE, lambda m: state.on_drone(stamp(m), *odo(m)), 10)
        n.create_subscription(Odometry, T_CAR_EST, on_est, 10)
        n.create_subscription(String, T_MEAS, lambda m: state.on_measurement(m.data, self.now()), 100)
        n.create_subscription(String, T_PRED, lambda m: state.on_prediction(m.data), 5)
        n.create_subscription(String, T_PLAN, lambda m: state.on_plan(m.data), 5)
        n.create_subscription(String, T_PLAN_PREVIEW, lambda m: state.on_preview(m.data), 5)
        n.create_subscription(String, T_CAM_DET, lambda m: state.on_detection(m.data), 10)
        n.create_subscription(String, T_IMPACT, lambda m: state.on_impact(m.data, self.now()), 10)
        n.create_subscription(String, T_STATUS, lambda m: state.on_status(m.data), 10)
        n.create_subscription(Image, T_CAM_IMAGE, on_image, qos_profile_sensor_data, raw=True)
        self.go_client = n.create_client(Trigger, S_GO)
        from rclpy.qos import QoSDurabilityPolicy, QoSProfile
        from std_msgs.msg import Float32
        self._Float32 = Float32
        self.pub_zoom = n.create_publisher(Float32, T_ZOOM, QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL))
        self._String = String
        self.pub_behavior = n.create_publisher(String, T_BEHAVIOR, 10)
        self.exec = SingleThreadedExecutor(context=self.ctx)
        self.exec.add_node(n)
        self._stop = False
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def now(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def _spin(self) -> None:
        while not self._stop and self.ctx.ok():
            try:
                self.exec.spin_once(timeout_sec=0.05)
            except Exception as e:                        # noqa: BLE001 — callback errors must not kill the spin thread
                self.state._err(f"ros: {type(e).__name__}: {e}")

    def set_zoom(self, frac: Optional[float]) -> None:
        """Publish Zoom slider target to chase_node: desired bbox height / image height (0-1); None disables."""
        self.pub_zoom.publish(self._Float32(data=-1.0 if frac is None else float(frac)))

    def begin_behavior(self, name: str) -> None:
        """Notify chase_node that the follow-point breakpoint passed and activate behavior `name` (core/behavior.py)."""
        self.pub_behavior.publish(self._String(data=str(name)))

    def go(self, timeout_s: float = 3.0) -> str:
        """Call /chase/go (Let's go) service and return the response message from chase_node."""
        if not self.go_client.wait_for_service(timeout_sec=timeout_s):
            raise RuntimeError("chase_node is not ready (/chase/go unavailable)")
        fut = self.go_client.call_async(self._Trigger.Request())
        t_end = time.monotonic() + timeout_s
        while not fut.done() and time.monotonic() < t_end:
            time.sleep(0.02)
        if not fut.done():
            raise RuntimeError("/chase/go timed out without response")
        r = fut.result()
        if not r.success:
            raise RuntimeError(r.message)
        return r.message

    def close(self) -> None:
        self._stop = True
        self.thread.join(2.0)
        try:
            self.exec.shutdown()
            self.node.destroy_node()
        finally:
            if self.ctx.ok():
                import rclpy
                rclpy.shutdown(context=self.ctx)
