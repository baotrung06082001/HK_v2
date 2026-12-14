"""core/direct_intercept.py — Direct Intcptv_1 guidance & fallback recovery state machine (pure Python, ENU).

Implements the two-tier direct interception architecture:
  1. Pre-detection approach (`MODE_PRE_DETECT`): flies the minimum-time direct-collision SOCP trajectory
     (`SocpPlanner` with `approach_mode="direct_intcptv_1"`) straight toward the predicted target position
     without braking or reversing prior to impact, keeping the camera aligned over the ~200 m detection zone.
  2. Target detection & confirmation -> Closed-loop 3D Proportional Navigation (`MODE_PN_INTERCEPT`):
     once `confirm_frames` consistent target detections arrive (~200 m at 35 mm full-frame equivalent),
     switches immediately to 20 Hz closed-loop 3D Proportional Navigation (`a_pn = N * V_c * du_hat`) plus
     full-speed collision-cone axial closing, with priority lateral acceleration clamping and lever-arm
     parallax compensation.
  3. Close-range punch-through (`MODE_TERMINAL_COAST`): locks the ZEM-corrected inertial collision velocity
     vector right before CPA so bbox glint or clipping at < 4.5 m cannot deflect the strike.
  4. Missed-intercept detection & fallback recovery (`MODE_RECOVERY`): if no collision occurs and the bounding
     box is lost longer than `prm.direct_miss_lost_s` (or terminal punch-through completes without impact),
     automatically executes either:
       * `resume_direct`: resumes the planned direct-collision trajectory when the estimated target is still ahead;
       * `turn_to_target`: executes a minimum-time Miss Recovery Arc turning toward the target's estimated flight
         direction while slewing camera yaw onto the target, then re-acquires and re-engages `MODE_PN_INTERCEPT`.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np

from .behavior import StateHistory, StateSample
from .camera_mount import mount_kw
from .geo import wrap_pi
from .planner_api import (
    APPROACH_DIRECT,
    APPROACH_DIRECT_INTCPTV_1,
    PHASE_APPROACH,
    CarState,
    DroneState,
    PlannerParams,
    PlanTable,
    effective_limits,
)
from .predictor import ENUPrediction
from .visual import bbox_center_angles, focal_px, pixel_ray_enu

G = 9.80665

MODE_PRE_DETECT = "pre_detect"
MODE_PN_INTERCEPT = "pn_intercept"
MODE_TERMINAL_COAST = "terminal_coast"
MODE_RECOVERY = "recovery"
MODE_HIT = "hit"


def segment_cpa(
    p_d0: np.ndarray,
    p_d1: np.ndarray,
    p_t0: np.ndarray,
    p_t1: np.ndarray,
) -> Tuple[float, float]:
    """Exact continuous closest point of approach on t in [0, 1] for linear motion over one step.

    Returns `(d_min_m, frac)` where `frac in [0, 1]` is the normalized time of minimum separation.
    """
    r0 = np.asarray(p_d0, dtype=np.float64) - np.asarray(p_t0, dtype=np.float64)
    r1 = np.asarray(p_d1, dtype=np.float64) - np.asarray(p_t1, dtype=np.float64)
    dr = r1 - r0
    denom = float(np.dot(dr, dr))
    if denom <= 1e-12:
        return float(np.linalg.norm(r0)), 0.0
    frac = float(np.clip(-float(np.dot(r0, dr)) / denom, 0.0, 1.0))
    d_min = float(np.linalg.norm(r0 + frac * dr))
    return d_min, frac


@dataclass(frozen=True)
class DirectInterceptConfig:
    # ---- Step 1: Detect & Confirm (~200 m on 35 mm FF for ~0.6 m Iris)
    min_detect_px: float = 4.2            # minimum max(w_px, h_px); 4.2 px @ 35 mm FF (1440x1080) -> ~208 m on 0.6 m Iris
    confirm_frames: int = 3               # consecutive consistent TRACK detections required to engage PN
    confirm_window_s: float = 0.50        # max time span across confirmation frames [s]
    confirm_ray_step_deg: float = 9.0     # max angular jump between consecutive confirmation rays [deg]
    pred_gate_min_deg: float = 32.0       # minimum angular gate around predicted target LOS [deg]
    pred_gate_pos_slack_m: float = 40.0   # position slack added to 3*sigma when computing angular gate [m]

    # ---- Step 2: 3D Proportional Navigation + Collision-Cone Axial Speed
    k_close: float = 1.8                  # 1/s: axial speed controller gain along LOS
    v_c_min_pn: float = 6.0               # m/s: minimum closing speed floor used in PN lateral command
    v_c_max: float = 140.0                # m/s: closing speed ceiling (supports head-on FPV + fast UAVs)
    alpha_vc_vis: float = 0.20            # optical closing-speed fusion weight when r_est < 60 m
    warmup_align_s: float = 0.18          # s: initial collision-cone perpendicular alignment blend right after lock
    k_warmup_align: float = 2.0           # 1/s: gain of initial warmup alignment (decays to 0 after warmup_align_s)
    v_top_usage: float = 0.96             # fraction of airframe terminal top speed used in PN closing
    # ---- Turning responsiveness matched to LAST_PHASE (TTSplitAccelerationGuidance / TailChaseConfig)
    a_pn_h_max: float = 6.0               # m/s^2: horizontal PN accel cap (near LAST_PHASE 5.0 m/s^2 -> calm roll)
    a_pn_z_max: float = 5.0               # m/s^2: vertical PN accel cap (matching LAST_PHASE 5.0 m/s^2)
    pn_z_gain_scale: float = 1.15         # mild vertical PN gain trim against ArduCopter Z-axis lag
    turn_filter_min_tau_s: float = 0.04   # s: adaptive turn LPF tau on clean trend (TT_TURN_FILTER_MIN_TAU_S)
    turn_filter_max_tau_s: float = 0.20   # s: adaptive turn LPF tau under bbox jitter (TT_TURN_FILTER_MAX_TAU_S)
    turn_noise_window_s: float = 0.30     # s: innovation noise estimation window (TT_TURN_NOISE_WINDOW_S)
    turn_slew_max_dt_s: float = 0.10      # s: max dt step for turn filter / jerk slew (TT_SPEED_SLEW_MAX_DT_S)
    a_pn_jerk_max: float = 10.0           # m/s^3: turning acceleration slew cap (smooths abrupt direction snaps)

    # ---- Camera lever-arm compensation (body FLU -> CG)
    cam_offset_body_m: Tuple[float, float, float] = (0.09, 0.0, 0.0)
    lever_arm_min_range_m: float = 1.5
    k_calib_samples: int = 7              # frames used for median optical scale K = theta_diag * r_slant

    # ---- Yaw tracking (calm body-rate cap matching LAST_PHASE TT_MAX_BODY_RATE_DEG_S = 45 deg/s)
    k_yaw: float = 1.6                    # 1/s
    k_yaw_i: float = 0.20                 # 1/s: integral trim for static FC yaw bias
    yaw_i_max_deg: float = 10.0           # deg
    pn_yaw_rate_max_dps: float = 45.0     # deg/s: max yaw rate during terminal PN

    # ---- Inertial LOS + Log-Angular-Size Kalman Filter
    kf_sigma_a_los: float = 0.55          # rad/s^2: LOS angular acceleration process noise
    kf_sigma_z_los: float = 0.026         # rad: baseline LOS measurement noise (~1.5 deg)
    kf_glint_gain: float = 0.14           # rad / bbox_frac: noise inflation at close range against target glint
    kf_sigma_a_lns: float = 1.2           # 1/s^2: log-angular-size acceleration process noise
    kf_sigma_z_lns: float = 0.18          # log-angular-size measurement noise (handles YOLO px quantization jitter)
    kf_gate_chi2_los: float = 13.82       # 3-DOF chi-square gate (p ~ 0.997)
    kf_max_pred_s: float = 0.18           # s: max open-loop KF lead time

    # ---- Step 3: Close-range Terminal Coast (punch through CPA)
    close_lock_range_m: float = 4.5       # m: enter terminal coast at or below this slant range
    close_lock_tgo_s: float = 0.10        # s: optical t_go trigger for terminal coast
    close_coast_min_bbox_frac: float = 0.045  # min raw bbox fraction required for optical close-range coast triggers
    close_coast_max_prior_m: float = 16.0     # max kinematic prior range allowing range-based coast entry
    lock_size_frac: float = 0.14          # frame-fraction trigger when centered within lock_center_deg
    lock_center_deg: float = 5.0          # deg
    close_dropout_range_m: float = 8.5    # m: dropout inside this range enters blind terminal coast immediately
    close_dropout_after_s: float = 0.10   # s: short dropout threshold at close range
    punch_past_m: float = 6.5             # m: desired punch-through distance past CPA before evaluating miss
    coast_min_s: float = 0.20             # s
    coast_max_s: float = 0.90             # s
    zem_dv_max_mps: float = 5.0           # m/s: max ZEM lateral velocity trim applied on terminal coast entry

    # ---- Step 4: Miss Fallback Recovery & Re-engagement
    recovery_offset_dx_m: float = -25.0   # m: behind-target re-acquisition point on Miss Recovery Arc
    recovery_turn_Switch_cos: float = 0.35  # cosine threshold for aligned flight behind target to resume direct
    recovery_a_max_mps2: float = 22.0     # m/s^2: braking/turn cap during Miss Recovery Arc for SITL trackability
    recovery_j_max_mps3: float = 40.0     # m/s^3: jerk cap during Miss Recovery Arc

    # ---- Rollout parameters for 20 Hz PN PlanTable
    pn_plan_period_s: float = 0.05        # 20 Hz (+ immediate replan on every camera detection)
    pn_horizon_s: float = 1.5             # s
    pn_dt_s: float = 0.05                 # s
    tau_a_decay: float = 0.40             # s
    tau_v_hold: float = 0.20              # s


class DirectLOSKalmanFilter:
    """Decoupled Kalman filter on 3D inertial unit LOS `[u, du]` and log angular size `[ln(theta), d/dt ln(theta)]`."""

    def __init__(self, cfg: DirectInterceptConfig) -> None:
        self.cfg = cfg
        self.initialized = False
        self.t_last: float = 0.0
        self.n_updates: int = 0
        self._gate_rejects: int = 0
        self._u_first: Optional[Tuple[float, np.ndarray]] = None

        self.x_los = np.zeros(6, dtype=np.float64)
        self.P_los = np.eye(6, dtype=np.float64)
        self.H_los = np.hstack([np.eye(3), np.zeros((3, 3))])

        self.x_s = np.zeros(2, dtype=np.float64)
        self.P_s = np.eye(2, dtype=np.float64)
        self.H_s = np.array([[1.0, 0.0]], dtype=np.float64)
        self.R_s = np.array([[cfg.kf_sigma_z_lns ** 2]], dtype=np.float64)

    def reset(self) -> None:
        self.initialized = False
        self.n_updates = 0
        self._gate_rejects = 0
        self._u_first = None

    @staticmethod
    def _F_block(dt: float, dim: int) -> np.ndarray:
        F = np.eye(2 * dim, dtype=np.float64)
        F[:dim, dim:] = np.eye(dim) * dt
        return F

    @staticmethod
    def _Q_block(dt: float, dim: int, sigma_a: float) -> np.ndarray:
        q = sigma_a * sigma_a
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        I = np.eye(dim, dtype=np.float64)
        return np.block([
            [0.25 * dt4 * q * I, 0.5 * dt3 * q * I],
            [0.5 * dt3 * q * I, dt2 * q * I],
        ])

    def update(self, u_meas: np.ndarray, theta_rad: float, bbox_frac: float, t: float) -> bool:
        u_norm = float(np.linalg.norm(u_meas))
        if u_norm < 1e-6 or theta_rad <= 1e-5:
            return False
        u_z = np.asarray(u_meas, dtype=np.float64) / u_norm
        s_z = math.log(theta_rad)

        if not self.initialized:
            self.x_los[:3] = u_z
            self.x_los[3:] = 0.0
            self.P_los = np.diag([0.005, 0.005, 0.005, 0.25, 0.25, 0.25])
            self.x_s[:] = [s_z, 0.0]
            self.P_s = np.diag([0.05, 1.0])
            self.t_last = t
            self.n_updates = 1
            self._u_first = (t, u_z.copy())
            self.initialized = True
            return True

        dt = t - self.t_last
        if dt <= 1e-4:
            return False
        if dt > 1.2:
            self.reset()
            return self.update(u_z, theta_rad, bbox_frac, t)

        # Two-point velocity bootstrap on the 2nd measurement so du_hat converges without startup lag
        if self.n_updates == 1 and self._u_first is not None and 0.01 <= (t - self._u_first[0]) <= 0.5:
            dt0 = t - self._u_first[0]
            du0 = (u_z - self._u_first[1]) / dt0
            du0 = du0 - float(np.dot(du0, u_z)) * u_z
            du_n = float(np.linalg.norm(du0))
            if du_n > 0.6:
                du0 *= 0.6 / du_n
            self.x_los[3:] = 0.65 * du0

        sigma_z = self.cfg.kf_sigma_z_los + self.cfg.kf_glint_gain * max(bbox_frac, 0.0)
        R_los_eff = np.eye(3, dtype=np.float64) * (sigma_z ** 2)

        F_l = self._F_block(dt, 3)
        Q_l = self._Q_block(dt, 3, self.cfg.kf_sigma_a_los)
        x_lp = F_l @ self.x_los
        P_lp = F_l @ self.P_los @ F_l.T + Q_l

        y_l = u_z - self.H_los @ x_lp
        S_l = self.H_los @ P_lp @ self.H_los.T + R_los_eff
        S_l_inv = np.linalg.inv(S_l)
        d2 = float(y_l.T @ S_l_inv @ y_l)
        if d2 > self.cfg.kf_gate_chi2_los:
            self._gate_rejects += 1
            if self._gate_rejects >= 5:
                self.reset()
                return self.update(u_z, theta_rad, bbox_frac, t)
            return False
        self._gate_rejects = 0

        K_l = P_lp @ self.H_los.T @ S_l_inv
        x_lu = x_lp + K_l @ y_l
        I_KH = np.eye(6) - K_l @ self.H_los
        self.P_los = I_KH @ P_lp @ I_KH.T + K_l @ R_los_eff @ K_l.T

        u_hat = x_lu[:3]
        un = float(np.linalg.norm(u_hat))
        if un > 1e-6:
            u_hat = u_hat / un
        du_hat = x_lu[3:] - float(np.dot(x_lu[3:], u_hat)) * u_hat
        self.x_los[:3] = u_hat
        self.x_los[3:] = du_hat

        F_s = self._F_block(dt, 1)
        Q_s = self._Q_block(dt, 1, self.cfg.kf_sigma_a_lns)
        x_sp = F_s @ self.x_s
        P_sp = F_s @ self.P_s @ F_s.T + Q_s

        # Clamp single-frame log-size innovation so noisy far-range bbox quantization spikes cannot blow up lns_rate
        y_s_val = float(np.clip(s_z - x_sp[0], -0.65, 0.65))
        y_s = np.array([y_s_val], dtype=np.float64)
        S_s = P_sp[0, 0] + self.R_s[0, 0]
        K_s = (P_sp[:, 0:1]) / S_s
        self.x_s = x_sp + (K_s @ y_s).ravel()
        max_lns_rate = 10.0 if bbox_frac >= 0.08 else 5.0
        self.x_s[1] = float(np.clip(self.x_s[1], -2.0, max_lns_rate))
        I_KH_s = np.eye(2) - K_s @ self.H_s
        self.P_s = I_KH_s @ P_sp @ I_KH_s.T + K_s @ self.R_s @ K_s.T

        self.t_last = t
        self.n_updates += 1
        return True

    def predict_at(self, t_query: float) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Predict `(u_hat, du_hat, theta_hat_rad, lns_rate)` at `t_query`."""
        dt = float(np.clip(t_query - self.t_last, 0.0, self.cfg.kf_max_pred_s))
        u_p = self.x_los[:3] + self.x_los[3:] * dt
        un = float(np.linalg.norm(u_p))
        u_hat = u_p / un if un > 1e-6 else self.x_los[:3].copy()
        du_hat = self.x_los[3:] - float(np.dot(self.x_los[3:], u_hat)) * u_hat

        dt_s = min(dt, 0.08)
        s_p = self.x_s[0] + self.x_s[1] * dt_s
        theta_hat = math.exp(float(np.clip(s_p, -10.0, 1.5)))
        lns_rate = float(self.x_s[1])
        return u_hat, du_hat, theta_hat, lns_rate


@dataclass
class _ConfirmSample:
    t: float
    ray_cg: np.ndarray
    theta_rad: float
    bbox_frac: float
    ax: float
    ay: float
    r_prior: float


class DirectInterceptV1:
    """Closed-loop Direct PN Intercept + Miss Fallback Recovery coordinator for `approach_mode='direct_intcptv_1'`."""

    def __init__(self, cfg: Optional[DirectInterceptConfig] = None) -> None:
        self.cfg = cfg or DirectInterceptConfig()
        self.kf = DirectLOSKalmanFilter(self.cfg)
        self.reset()

    def reset(self) -> None:
        self.kf.reset()
        self.mode: str = MODE_PRE_DETECT
        self.recovery_submode: str = ""
        self.t_go_s: Optional[float] = None
        self.t_pn_start_s: Optional[float] = None
        self.t_bbox: Optional[float] = None
        self.K_theta_m: Optional[float] = None
        self._k_samples: List[float] = []
        self._confirm_buf: Deque[_ConfirmSample] = deque(maxlen=16)
        self._pending_dets: Deque[dict] = deque(maxlen=200)

        self.r_est: float = math.nan
        self.v_c: float = 0.0
        self.t_go_opt: float = math.nan
        self.los_rate_dps: float = 0.0
        self.a_pn_mag: float = 0.0
        self.bbox_frac: float = math.nan
        self.ax: float = math.nan
        self.ay: float = math.nan
        self.yaw_i: float = 0.0
        self.u_last = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.a_cmd_last = np.zeros(3, dtype=np.float64)
        self._reset_turn_filter()
        self._t_pn_plan_last: Optional[float] = None

        self._coast_start_t: Optional[float] = None
        self._coast_dur_s: float = self.cfg.coast_min_s
        self._coast_v_ref = np.zeros(3, dtype=np.float64)
        self._coast_yaw_hold: float = 0.0

        self.n_confirms: int = 0
        self.n_misses: int = 0
        self.n_reengages: int = 0
        self._force_socp_replan: bool = False
        self._notes: List[str] = []

    def _reset_turn_filter(self) -> None:
        """Reset LAST_PHASE-style noise-adaptive turn filter & jerk slew state."""
        self._turn_filtered = np.zeros(3, dtype=np.float64)
        self._turn_trend = np.zeros(3, dtype=np.float64)
        self._turn_prev_raw: Optional[np.ndarray] = None
        self._turn_noise_power: float = 0.0
        self._a_perp_slewed = np.zeros(3, dtype=np.float64)

    def start(self, t_now_s: float) -> None:
        self.reset()
        self.t_go_s = float(t_now_s)
        self._notes.append(f"t = {t_now_s:.2f} s: Direct Intcptv_1 armed (SOCP direct collision -> ~200 m PN intercept)")

    def on_impact(self, t_now_s: float) -> None:
        if self.mode != MODE_HIT:
            self.mode = MODE_HIT
            self._notes.append(f"t = {t_now_s:.2f} s: Direct Intcptv_1 IMPACT confirmed -> target neutralized")

    @property
    def handed_off(self) -> bool:
        """True once PN attempt has missed and control should hand off to Direct min-time -> LAST_PHASE."""
        return self.mode == MODE_RECOVERY

    @property
    def fast_replan(self) -> bool:
        """True when active closed-loop PN or pending TRACK detections demand immediate 20 Hz replanning."""
        return self.mode in (MODE_PN_INTERCEPT, MODE_TERMINAL_COAST) or bool(self._pending_dets)

    @property
    def plan_period_s(self) -> Optional[float]:
        """Override planning period (0.05 s during PN / coast; None = caller's SOCP receding-horizon rate)."""
        if self.mode in (MODE_PN_INTERCEPT, MODE_TERMINAL_COAST):
            return self.cfg.pn_plan_period_s
        return None

    @property
    def uses_socp_lock(self) -> bool:
        """ApproachLock may hold the SOCP plan only while in pre_detect or recovery without a fresh PN lock."""
        return self.mode in (MODE_PRE_DETECT, MODE_RECOVERY) and not self._force_socp_replan

    def add_detection(self, d: dict) -> bool:
        """Queue a detector frame (`codec.detection_from_json`). Returns True if immediate step() is warranted."""
        if self.mode in (MODE_HIT, MODE_RECOVERY):
            return False
        self._pending_dets.append(d)
        if self.mode in (MODE_PN_INTERCEPT, MODE_TERMINAL_COAST):
            return True
        return d.get("state") == "TRACK" and d.get("bbox") is not None

    def pop_notes(self) -> List[str]:
        out, self._notes = self._notes, []
        return out

    def status(self) -> dict:
        f = lambda x, k=2: None if x is None or not math.isfinite(x) else round(float(x), k)  # noqa: E731
        return dict(
            di_mode=self.mode,
            di_recovery=self.recovery_submode or None,
            di_r_est_m=f(self.r_est),
            di_vc_mps=f(self.v_c),
            di_tgo_s=f(self.t_go_opt),
            di_los_rate_dps=f(self.los_rate_dps),
            di_a_pn_mps2=f(self.a_pn_mag),
            di_confirms=self.n_confirms,
            di_misses=self.n_misses,
            di_reengages=self.n_reengages,
        )

    # ------------------------------------------------------------------ detection ingestion
    def ingest_detections(
        self,
        t_now_s: float,
        drone_meas: DroneState,
        target_pred: Optional[ENUPrediction],
        target_now: Optional[CarState],
        prm: PlannerParams,
        states: Optional[StateHistory],
    ) -> bool:
        """Process all queued detections up to `t_now_s`. Returns True if mode switched into `MODE_PN_INTERCEPT`."""
        if self.mode in (MODE_HIT, MODE_RECOVERY):
            self._pending_dets.clear()
            return False
        entered_pn = False
        while self._pending_dets:
            d = self._pending_dets.popleft()
            if self.mode == MODE_TERMINAL_COAST:
                continue
            sample = self._extract_sample(d, drone_meas, target_pred, target_now, prm, states)
            if sample is None:
                continue
            if self.mode == MODE_PN_INTERCEPT:
                self._apply_pn_sample(sample)
            elif self.mode == MODE_PRE_DETECT:
                if self._try_confirm(sample):
                    entered_pn = True
        return entered_pn

    def _state_for_stamp(self, t: float, states: Optional[StateHistory], fallback: DroneState) -> Optional[StateSample]:
        if states is not None and len(states) > 0:
            st = states.at(t)
            if st is not None:
                return st
            lat = states.latest()
            if lat is not None and abs(t - lat.t_s) <= 0.20:
                return lat
        return None

    def _target_at(self, t: float, target_pred: Optional[ENUPrediction], target_now: Optional[CarState]) -> Tuple[Optional[np.ndarray], float]:
        """Predicted `(p_enu, sigma_horiz_m)` at image timestamp `t` for gating & optical K prior."""
        if target_pred is not None and len(target_pred.t_s) > 0:
            ts = target_pred.t_s
            if target_now is not None and target_now.t_s < ts[0]:
                ts_all = np.concatenate([[target_now.t_s], ts])
                ps_all = np.vstack([target_now.p_enu, target_pred.p_enu])
            else:
                ts_all, ps_all = ts, target_pred.p_enu
            tc = float(np.clip(t, ts_all[0], ts_all[-1]))
            p = np.array([np.interp(tc, ts_all, ps_all[:, i]) for i in range(3)], dtype=np.float64)
            idx = int(np.clip(np.searchsorted(ts, tc), 0, len(ts) - 1))
            sig = float(math.hypot(target_pred.sigma_p_enu[idx, 0], target_pred.sigma_p_enu[idx, 1]))
            return p, sig
        if target_now is not None:
            dt = float(t - target_now.t_s)
            return np.asarray(target_now.p_enu, dtype=np.float64) + np.asarray(target_now.v_enu, dtype=np.float64) * dt, 5.0
        return None, 10.0

    def _extract_sample(
        self,
        d: dict,
        drone_meas: DroneState,
        target_pred: Optional[ENUPrediction],
        target_now: Optional[CarState],
        prm: PlannerParams,
        states: Optional[StateHistory],
    ) -> Optional[_ConfirmSample]:
        if d.get("state") != "TRACK" or d.get("bbox") is None:
            return None
        t = float(d["t"])
        x0, y0, x1, y1 = (float(b) for b in d["bbox"])
        W = float(d.get("width") or 1440.0)
        H = float(d.get("height") or 1080.0)
        w_px = x1 - x0
        h_px = y1 - y0
        if max(w_px, h_px) < self.cfg.min_detect_px or min(w_px, h_px) <= 0.2:
            return None

        st = self._state_for_stamp(t, states, drone_meas)
        if st is None:
            return None

        uc, vc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        ray = pixel_ray_enu(uc, vc, W, H, prm.fov_h_deg, prm.fov_v_deg, prm.cam_tilt_deg, st.R_body, **mount_kw(prm))
        rn = float(np.linalg.norm(ray))
        if rn < 1e-6:
            return None
        ray = ray / rn

        p_pred, sig_h = self._target_at(t, target_pred, target_now)
        r_prior = 60.0
        if p_pred is not None:
            rel_pred = p_pred - np.asarray(st.p_enu, dtype=np.float64)
            r_prior = float(np.linalg.norm(rel_pred))
            if r_prior > 3.0 and self.mode != MODE_PN_INTERCEPT:
                u_pred = rel_pred / r_prior
                ang_deg = math.degrees(math.acos(float(np.clip(np.dot(ray, u_pred), -1.0, 1.0))))
                allow_deg = max(
                    self.cfg.pred_gate_min_deg,
                    math.degrees(math.atan2(3.0 * sig_h + self.cfg.pred_gate_pos_slack_m, max(r_prior, 5.0))),
                )
                if ang_deg > allow_deg:
                    return None

        fx, fy = focal_px(W, H, prm.fov_h_deg, prm.fov_v_deg)
        theta_rad = math.hypot(w_px / max(fx, 1e-6), h_px / max(fy, 1e-6))
        bbox_frac = max(w_px / W, h_px / H)

        r_curr = (self.K_theta_m / max(theta_rad, 1e-4)) if self.K_theta_m is not None else r_prior
        r_eff = max(r_curr, self.cfg.lever_arm_min_range_m)
        r_cam_enu = st.R_body @ np.asarray(self.cfg.cam_offset_body_m, dtype=np.float64)
        ray_cg = ray * r_eff + r_cam_enu
        rcn = float(np.linalg.norm(ray_cg))
        if rcn < 1e-6:
            return None
        ray_cg = ray_cg / rcn

        ax, ay = bbox_center_angles((x0, y0, x1, y1), W, H, prm.fov_h_deg, prm.fov_v_deg)
        return _ConfirmSample(t=t, ray_cg=ray_cg, theta_rad=theta_rad, bbox_frac=bbox_frac, ax=ax, ay=ay, r_prior=r_prior)

    def _calibrate_k(self, sample: _ConfirmSample) -> None:
        if len(self._k_samples) < self.cfg.k_calib_samples and sample.r_prior > 5.0:
            self._k_samples.append(sample.theta_rad * sample.r_prior)
            self.K_theta_m = float(np.median(self._k_samples))

    def _apply_pn_sample(self, sample: _ConfirmSample) -> bool:
        self._calibrate_k(sample)
        if not self.kf.update(sample.ray_cg, sample.theta_rad, sample.bbox_frac, sample.t):
            return False
        if self.t_bbox is not None and self.cfg.k_yaw_i > 0.0:
            lim = math.radians(self.cfg.yaw_i_max_deg)
            dt_i = min(max(sample.t - self.t_bbox, 0.0), 0.5)
            self.yaw_i = float(np.clip(self.yaw_i + self.cfg.k_yaw_i * sample.ax * dt_i, -lim, lim))
        self.bbox_frac = sample.bbox_frac
        self.ax, self.ay = sample.ax, sample.ay
        self.t_bbox = sample.t
        return True

    def _try_confirm(self, sample: _ConfirmSample) -> bool:
        while self._confirm_buf and (sample.t - self._confirm_buf[0].t) > self.cfg.confirm_window_s:
            self._confirm_buf.popleft()
        if self._confirm_buf:
            prev = self._confirm_buf[-1]
            if sample.t <= prev.t + 1e-4:
                return False
            step_deg = math.degrees(math.acos(float(np.clip(np.dot(sample.ray_cg, prev.ray_cg), -1.0, 1.0))))
            if step_deg > self.cfg.confirm_ray_step_deg:
                self._confirm_buf.clear()
        self._confirm_buf.append(sample)
        if len(self._confirm_buf) < self.cfg.confirm_frames:
            return False

        # Confirmed! Replay confirmation samples into the Kalman filter so LOS rate is warm immediately
        was_recovery = (self.mode == MODE_RECOVERY)
        self.kf.reset()
        for s in self._confirm_buf:
            self._apply_pn_sample(s)
        self._confirm_buf.clear()

        self.mode = MODE_PN_INTERCEPT
        self.recovery_submode = ""
        self.t_pn_start_s = sample.t
        self._coast_start_t = None
        self._reset_turn_filter()
        self._t_pn_plan_last = None
        self._force_socp_replan = False
        self.n_confirms += 1
        if was_recovery:
            self.n_reengages += 1
            self._notes.append(
                f"t = {sample.t:.2f} s: Direct Intcptv_1 RE-ACQUIRED target (r ≈ {sample.r_prior:.0f} m) -> PN re-engage #{self.n_reengages}"
            )
        else:
            self._notes.append(
                f"t = {sample.t:.2f} s: Direct Intcptv_1 CONFIRMED target (r ≈ {sample.r_prior:.0f} m) -> 3D PN intercept"
            )
        return True

    # ------------------------------------------------------------------ main planning step
    def plan(
        self,
        t_now_s: float,
        drone_meas: DroneState,
        drone_start: DroneState,
        target_pred: Optional[ENUPrediction],
        target_now: Optional[CarState],
        prm: PlannerParams,
        states: Optional[StateHistory],
        prev_plan: Optional[PlanTable],
        socp_plan_fn: Callable[[DroneState, PlannerParams], PlanTable],
    ) -> Tuple[PlanTable, bool]:
        """Compute `PlanTable` for the current cycle.

        Returns `(plan, switched_mode)` where `switched_mode=True` signals the caller to reset `ApproachLock`.
        """
        switched = self.ingest_detections(t_now_s, drone_meas, target_pred, target_now, prm, states)
        miss_lost_s = float(prm.direct_miss_lost_s)

        # ---- Evaluate transitions for active PN / terminal coast
        if self.mode == MODE_PN_INTERCEPT:
            dt_lost = (t_now_s - self.t_bbox) if self.t_bbox is not None else math.inf
            u_hat, du_hat, theta_hat, lns_rate = self.kf.predict_at(t_now_s)
            r_est = self._estimate_range(theta_hat, t_now_s, drone_meas, target_pred, target_now)
            self.r_est = r_est
            t_go = (1.0 / lns_rate) if lns_rate > 0.05 else math.nan
            self.t_go_opt = t_go

            p_prior, _ = self._target_at(t_now_s, target_pred, target_now)
            r_prior_now = (
                float(np.linalg.norm(p_prior - np.asarray(drone_meas.p_enu, dtype=np.float64)))
                if p_prior is not None
                else None
            )
            # Require physical proximity evidence before terminal coast so noisy far-range bbox jumps cannot misfire
            bbox_close = math.isfinite(self.bbox_frac) and self.bbox_frac >= self.cfg.close_coast_min_bbox_frac
            prior_close = (r_prior_now is not None) and (r_prior_now <= self.cfg.close_coast_max_prior_m)
            allow_coast = bbox_close or prior_close

            center_lim = math.radians(self.cfg.lock_center_deg)
            centered_large = (
                math.isfinite(self.bbox_frac)
                and self.bbox_frac >= self.cfg.lock_size_frac
                and math.isfinite(self.ax)
                and math.isfinite(self.ay)
                and abs(self.ax) <= center_lim
                and abs(self.ay) <= center_lim
                and r_est <= 10.0
            )
            close_trigger = allow_coast and (
                (math.isfinite(r_est) and r_est <= self.cfg.close_lock_range_m)
                or (bbox_close and math.isfinite(t_go) and t_go <= self.cfg.close_lock_tgo_s)
                or centered_large
            )
            r_blind_lim = max(self.cfg.close_dropout_range_m, 0.35 * max(self.v_c, 0.0))
            r_prior_blind_lim = max(self.cfg.close_coast_max_prior_m, 0.45 * max(self.v_c, 0.0))
            allow_blind = bbox_close or ((r_prior_now is not None) and (r_prior_now <= r_prior_blind_lim))
            blind_trigger = allow_blind and (
                (math.isfinite(r_est) and r_est <= r_blind_lim)
                or (bbox_close and math.isfinite(t_go) and t_go <= 0.30)
            )

            if dt_lost <= self.cfg.close_dropout_after_s and close_trigger:
                self._enter_terminal_coast(t_now_s, drone_start, target_now, prm, u_hat, du_hat, r_est, reason="LOCKED")
            elif dt_lost > self.cfg.close_dropout_after_s and blind_trigger:
                self._enter_terminal_coast(t_now_s, drone_start, target_now, prm, u_hat, du_hat, r_est, reason="BLIND")
            elif dt_lost > miss_lost_s:
                self._enter_recovery(t_now_s, f"bbox lost {dt_lost:.2f} s > {miss_lost_s:.2f} s")
                switched = True

        if self.mode == MODE_TERMINAL_COAST:
            elapsed = t_now_s - (self._coast_start_t if self._coast_start_t is not None else t_now_s)
            if elapsed >= self._coast_dur_s:
                self._enter_recovery(t_now_s, f"post-CPA coast ({elapsed:.2f} s) finished without impact")
                switched = True

        # ---- Dispatch trajectory generation by mode
        if self.mode == MODE_PN_INTERCEPT:
            pl = self._plan_pn(t_now_s, drone_meas, drone_start, target_pred, target_now, prm, prev_plan)
            return pl, switched

        if self.mode == MODE_TERMINAL_COAST:
            pl = self._plan_coast(t_now_s, drone_meas, drone_start, prm, prev_plan)
            return pl, switched

        if self.mode == MODE_RECOVERY:
            # Handed off to caller (Direct min-time brake & turn -> LAST_PHASE): avoid redundant SOCP solve here.
            return prev_plan, True

        # MODE_PRE_DETECT (or MODE_HIT fallback): SOCP direct-collision trajectory
        self._force_socp_replan = False
        pl = socp_plan_fn(drone_start, prm)
        return pl, switched

    # ------------------------------------------------------------------ mode helpers
    def _estimate_range(
        self,
        theta_hat: float,
        t_now_s: float,
        drone_meas: DroneState,
        target_pred: Optional[ENUPrediction],
        target_now: Optional[CarState],
    ) -> float:
        if self.K_theta_m is not None and theta_hat > 1e-5:
            return float(self.K_theta_m / theta_hat)
        p_pred, _ = self._target_at(t_now_s, target_pred, target_now)
        if p_pred is not None:
            return float(np.linalg.norm(p_pred - np.asarray(drone_meas.p_enu, dtype=np.float64)))
        return 30.0

    def _anchor_state(
        self,
        t_now_s: float,
        drone_meas: DroneState,
        drone_start: DroneState,
        prev_plan: Optional[PlanTable],
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        p0 = np.asarray(drone_meas.p_enu, dtype=np.float64).copy()
        v0 = np.asarray(drone_meas.v_enu, dtype=np.float64).copy()
        yaw0 = float(drone_meas.yaw_rad)
        if prev_plan is not None and prev_plan.t_s[0] <= t_now_s <= prev_plan.t_s[-1]:
            pr, vr, yr = prev_plan.at(t_now_s)
            if (
                float(np.linalg.norm(pr - p0)) <= 3.5
                and float(np.linalg.norm(vr - v0)) <= 3.5
                and abs(float(wrap_pi(yr - yaw0))) <= 0.45
            ):
                return pr, vr, float(yr)
        return (
            np.asarray(drone_start.p_enu, dtype=np.float64).copy(),
            np.asarray(drone_start.v_enu, dtype=np.float64).copy(),
            float(drone_start.yaw_rad),
        )

    def _enter_terminal_coast(
        self,
        t_now_s: float,
        drone_start: DroneState,
        target_now: Optional[CarState],
        prm: PlannerParams,
        u_hat: np.ndarray,
        du_hat: np.ndarray,
        r_est: float,
        reason: str,
    ) -> None:
        c = self.cfg
        v0 = np.asarray(drone_start.v_enu, dtype=np.float64)
        # Inertial ZEM velocity trim: v_t_perp - v_d_perp = r * du_hat (independent of target velocity prior bias)
        dv_zem = np.zeros(3, dtype=np.float64)
        if math.isfinite(r_est) and r_est > 0.2:
            dv_raw = r_est * du_hat
            dvn = float(np.linalg.norm(dv_raw))
            if dvn > c.zem_dv_max_mps and dvn > 1e-9:
                dv_raw = dv_raw * (c.zem_dv_max_mps / dvn)
            dv_zem = dv_raw
        v_lock = self._clamp_velocity(v0 + dv_zem, prm)

        if target_now is not None:
            vc = float(np.dot(v_lock - np.asarray(target_now.v_enu, dtype=np.float64), u_hat))
        else:
            vc = self.v_c
        vc_eff = max(vc, self.v_c, c.v_c_min_pn)
        punch_s = float(np.clip(c.punch_past_m / vc_eff, 0.12, 0.32))
        t_cpa = (r_est / vc_eff) if (math.isfinite(r_est) and r_est > 0.0) else 0.10
        self._coast_dur_s = float(np.clip(t_cpa + punch_s, c.coast_min_s, c.coast_max_s))
        self._coast_v_ref = v_lock
        self._coast_yaw_hold = float(wrap_pi(math.atan2(float(u_hat[1]), float(u_hat[0])) - self.yaw_i))
        self._coast_start_t = t_now_s
        self.mode = MODE_TERMINAL_COAST
        self._notes.append(
            f"t = {t_now_s:.2f} s: Direct Intcptv_1 {reason}_COAST (r ≈ {r_est:.1f} m, Vc ≈ {vc_eff:.1f} m/s, dur = {self._coast_dur_s:.2f} s)"
        )

    def _enter_recovery(self, t_now_s: float, why: str) -> None:
        self.mode = MODE_RECOVERY
        self.recovery_submode = "direct_then_last_phase"
        self.kf.reset()
        self._confirm_buf.clear()
        self._k_samples.clear()
        self.K_theta_m = None
        self._reset_turn_filter()
        self._t_pn_plan_last = None
        self._coast_start_t = None
        self.t_bbox = None
        self.n_misses += 1
        self._force_socp_replan = True
        self._notes.append(
            f"t = {t_now_s:.2f} s: Direct Intcptv_1 MISS #{self.n_misses} ({why}) -> brake & turn (Direct min-time) -> LAST_PHASE"
        )

    # ------------------------------------------------------------------ 3D PN rollout
    def _plan_pn(
        self,
        t_now_s: float,
        drone_meas: DroneState,
        drone_start: DroneState,
        target_pred: Optional[ENUPrediction],
        target_now: Optional[CarState],
        prm: PlannerParams,
        prev_plan: Optional[PlanTable],
    ) -> PlanTable:
        c = self.cfg
        p0, v0, yaw0 = self._anchor_state(t_now_s, drone_meas, drone_start, prev_plan)
        u_hat, du_hat, theta_hat, lns_rate = self.kf.predict_at(t_now_s)
        self.u_last = u_hat
        r_est = self._estimate_range(theta_hat, t_now_s, drone_meas, target_pred, target_now)
        self.r_est = r_est

        v_tgt = np.asarray(target_now.v_enu, dtype=np.float64) if target_now is not None else np.zeros(3, dtype=np.float64)
        vc_vis = float(np.clip(r_est * lns_rate, -20.0, c.v_c_max)) if lns_rate > 0.02 else math.nan
        if target_now is not None:
            vc_kin = float(np.dot(v0 - v_tgt, u_hat))
            if math.isfinite(vc_vis) and r_est < 60.0:
                vc = c.alpha_vc_vis * vc_vis + (1.0 - c.alpha_vc_vis) * vc_kin
            else:
                vc = vc_kin
        else:
            vc = vc_vis if math.isfinite(vc_vis) else max(float(np.dot(v0, u_hat)), c.v_c_min_pn)

        self.v_c = float(np.clip(vc, -20.0, c.v_c_max))
        vc_eff = float(np.clip(max(self.v_c, float(np.dot(v0, u_hat))), c.v_c_min_pn, c.v_c_max))

        los_omega = np.cross(u_hat, du_hat)
        self.los_rate_dps = math.degrees(float(np.linalg.norm(los_omega)))

        # Pure 3D Proportional Navigation lateral command: a_pn = N * V_c * du_hat
        n_pn = float(prm.direct_n_pn)
        a_perp_raw = n_pn * vc_eff * du_hat
        a_perp_raw[2] *= c.pn_z_gain_scale

        # Brief warmup blend right after lock while KF derivative settles
        if target_now is not None and self.t_pn_start_s is not None:
            dt_lock = max(t_now_s - self.t_pn_start_s, 0.0)
            if dt_lock < c.warmup_align_s:
                w_w = 1.0 - dt_lock / c.warmup_align_s
                v_rel = v0 - v_tgt
                v_rel_perp = v_rel - float(np.dot(v_rel, u_hat)) * u_hat
                a_perp_raw = a_perp_raw - (w_w * c.k_warmup_align) * v_rel_perp

        # Shape lateral PN command with LAST_PHASE-style noise-adaptive turn filter + jerk slew cap
        dt_f = (
            self.cfg.pn_plan_period_s
            if self._t_pn_plan_last is None
            else float(np.clip(t_now_s - self._t_pn_plan_last, 0.0, c.turn_slew_max_dt_s))
        )
        self._t_pn_plan_last = t_now_s
        a_perp = self._shape_pn_turn(a_perp_raw, u_hat, dt_f)

        # Collision-cone axial speed allocation: put remaining airframe speed budget along u_hat
        lim = effective_limits(prm, G)
        v_top = max(float(lim["v_h_mps"]), c.v_top_usage * float(lim["v_top_mps"]))
        v_par = float(np.dot(v0, u_hat))
        v_perp_vec = v0 - v_par * u_hat
        v_perp_sq = float(np.dot(v_perp_vec, v_perp_vec))
        v_par_des = math.sqrt(max(v_top * v_top - v_perp_sq, (0.55 * v_top) ** 2))
        a_axial = c.k_close * (v_par_des - v_par) * u_hat

        a_cmd_0 = self._clamp_accel_priority(a_perp, a_axial, prm)
        self.a_pn_mag = float(np.linalg.norm(a_perp))
        self.a_cmd_last = a_cmd_0.copy()

        n = int(round(c.pn_horizon_s / c.pn_dt_s)) + 1
        ts = t_now_s + c.pn_dt_s * np.arange(n)
        v = np.zeros((n, 3), dtype=np.float64)
        a = np.zeros((n, 3), dtype=np.float64)
        v[0] = v0
        for i in range(n - 1):
            tau = i * c.pn_dt_s
            dec_p = math.exp(-tau / c.tau_a_decay)
            dec_a = math.exp(-tau / (1.5 * c.tau_a_decay))
            a_step = self._clamp_accel_priority(a_perp * dec_p, a_axial * dec_a, prm)
            v_next = self._clamp_velocity(v[i] + a_step * c.pn_dt_s, prm)
            a[i] = (v_next - v[i]) / c.pn_dt_s
            v[i + 1] = v_next
        a[-1] = 0.5 * a[-2]
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.pn_dt_s, axis=0)])

        yaw_goal = float(wrap_pi(math.atan2(float(u_hat[1]), float(u_hat[0])) - self.yaw_i))
        yaw = self._rollout_yaw(yaw0, yaw_goal, ts, prm)
        return PlanTable(
            t_s=ts,
            p_enu=p,
            v_enu=v,
            a_enu=a,
            yaw_rad=yaw,
            phase=np.full(n, PHASE_APPROACH),
            t_ref_s=t_now_s,
            planner="direct_intcptv_1_pn",
            info=dict(
                status="ok",
                approach_mode=APPROACH_DIRECT_INTCPTV_1,
                di_mode=self.mode,
                r_est_m=round(r_est, 2),
                v_c_mps=round(self.v_c, 2),
                los_rate_dps=round(self.los_rate_dps, 2),
            ),
        )

    def _plan_coast(
        self,
        t_now_s: float,
        drone_meas: DroneState,
        drone_start: DroneState,
        prm: PlannerParams,
        prev_plan: Optional[PlanTable],
    ) -> PlanTable:
        c = self.cfg
        p0, v0, yaw0 = self._anchor_state(t_now_s, drone_meas, drone_start, prev_plan)
        lim = effective_limits(prm, G)
        a_lim = max(float(lim["a_h_mps2"]), 4.0)
        n = int(round(c.pn_horizon_s / c.pn_dt_s)) + 1
        ts = t_now_s + c.pn_dt_s * np.arange(n)
        v = np.zeros((n, 3), dtype=np.float64)
        v[0] = v0
        alpha = 1.0 - math.exp(-c.pn_dt_s / c.tau_v_hold)
        for i in range(1, n):
            dv = (self._coast_v_ref - v[i - 1]) * alpha
            dn = float(np.linalg.norm(dv))
            if dn > a_lim * c.pn_dt_s and dn > 1e-9:
                dv *= (a_lim * c.pn_dt_s) / dn
            v[i] = self._clamp_velocity(v[i - 1] + dv, prm)
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.pn_dt_s, axis=0)])
        a = np.vstack([np.diff(v, axis=0) / c.pn_dt_s, np.zeros((1, 3))])
        yaw = self._rollout_yaw(yaw0, self._coast_yaw_hold, ts, prm)
        return PlanTable(
            t_s=ts,
            p_enu=p,
            v_enu=v,
            a_enu=a,
            yaw_rad=yaw,
            phase=np.full(n, PHASE_APPROACH),
            t_ref_s=t_now_s,
            planner="direct_intcptv_1_coast",
            info=dict(status="ok", approach_mode=APPROACH_DIRECT_INTCPTV_1, di_mode=self.mode),
        )

    def _plan_recovery(
        self,
        t_now_s: float,
        drone_meas: DroneState,
        drone_start: DroneState,
        target_pred: Optional[ENUPrediction],
        target_now: Optional[CarState],
        prm: PlannerParams,
        socp_plan_fn: Callable[[DroneState, PlannerParams], PlanTable],
    ) -> Tuple[PlanTable, bool]:
        """Fallback Recovery:
          * `resume_direct` when the target is still ahead (closing along LOS), OR when already turned behind target;
          * `turn_to_target` (Miss Recovery Arc) when moving away after a fly-by overshoot.
        """
        p_t, _ = self._target_at(t_now_s, target_pred, target_now)
        v_t = np.asarray(target_now.v_enu, dtype=np.float64) if target_now is not None else np.zeros(3, dtype=np.float64)
        p_d = np.asarray(drone_meas.p_enu, dtype=np.float64)
        v_d = np.asarray(drone_meas.v_enu, dtype=np.float64)

        sub = "resume_direct"
        if p_t is not None:
            dp = p_t - p_d
            dist = float(np.linalg.norm(dp))
            u_to_t = dp / max(dist, 1e-6)
            closing = float(np.dot(v_d, u_to_t))
            vt_h = float(math.hypot(v_t[0], v_t[1]))
            vd_h = float(math.hypot(v_d[0], v_d[1]))
            aligned_with_tgt = True
            if vt_h > 1.0 and vd_h > 2.0:
                cos_hdg = float((v_d[0] * v_t[0] + v_d[1] * v_t[1]) / (vd_h * vt_h))
                aligned_with_tgt = cos_hdg >= self.cfg.recovery_turn_Switch_cos
            # Fly-by overshoot: moving away from target or heading opposite after passing close
            if closing < 1.0 and vd_h > 3.0 and not (dist > 35.0 and aligned_with_tgt and closing > 0.0):
                sub = "turn_to_target"
            elif not aligned_with_tgt and dist < 80.0:
                sub = "turn_to_target"

        sub_changed = (sub != self.recovery_submode)
        if sub_changed:
            self.recovery_submode = sub
            self._notes.append(
                f"t = {t_now_s:.2f} s: Direct Intcptv_1 recovery mode -> "
                + ("turn to estimated target direction (Miss Recovery Arc)" if sub == "turn_to_target"
                   else "resume direct intercept trajectory")
            )

        self._force_socp_replan = False
        if sub == "turn_to_target":
            rec_dx = min(prm.offset_dx_m, self.cfg.recovery_offset_dx_m) if prm.offset_dx_m <= 0 else self.cfg.recovery_offset_dx_m
            prm_turn = replace(
                prm,
                approach_mode=APPROACH_DIRECT,
                approach_from_behind=False,
                offset_dx_m=rec_dx,
                offset_dy_m=0.0,
                offset_h_m=0.0,
                a_max_mps2=min(prm.a_max_mps2, self.cfg.recovery_a_max_mps2),
                j_max_mps3=min(prm.j_max_mps3, self.cfg.recovery_j_max_mps3),
                min_clear_over_car_m=min(prm.min_clear_over_car_m, 0.0),
                safe_dist_m=max(prm.safe_dist_m, 2.0),
            )
            pl = socp_plan_fn(drone_start, prm_turn)
        else:
            pl = socp_plan_fn(drone_start, prm)

        info = dict(pl.info, approach_mode=APPROACH_DIRECT_INTCPTV_1, di_mode=MODE_RECOVERY, di_recovery=sub)
        return replace(pl, info=info), sub_changed

    # ------------------------------------------------------------------ LAST_PHASE-style turn shaping
    def _shape_pn_turn(self, a_perp_raw: np.ndarray, u_hat: np.ndarray, dt: float) -> np.ndarray:
        """Clamp, noise-adaptively filter, and jerk-slew lateral PN acceleration (modeled on LAST_PHASE)."""
        c = self.cfg
        turn = np.asarray(a_perp_raw, dtype=np.float64).copy()
        # Keep pure lateral steering perpendicular to LOS
        turn = turn - float(np.dot(turn, u_hat)) * u_hat
        ap_h = float(math.hypot(turn[0], turn[1]))
        if ap_h > c.a_pn_h_max and ap_h > 1e-9:
            turn[:2] *= c.a_pn_h_max / ap_h
        turn[2] = float(np.clip(turn[2], -c.a_pn_z_max, c.a_pn_z_max))

        elapsed = min(max(dt, 0.0), c.turn_slew_max_dt_s)
        if elapsed > 1e-6:
            beta = 1.0 - math.exp(-elapsed / max(c.turn_noise_window_s, 1e-3))
            if self._turn_prev_raw is None:
                innov_pow = float(np.dot(turn, turn))
            else:
                diff = turn - self._turn_prev_raw
                innov_pow = 0.5 * float(np.dot(diff, diff))
            self._turn_noise_power += beta * (innov_pow - self._turn_noise_power)
            self._turn_trend += beta * (turn - self._turn_trend)
            noise = math.sqrt(max(0.0, self._turn_noise_power))
            noise_ratio = noise / (noise + float(np.linalg.norm(self._turn_trend)) + 1e-6)
            tau = c.turn_filter_min_tau_s + (c.turn_filter_max_tau_s - c.turn_filter_min_tau_s) * noise_ratio
            alpha = 1.0 - math.exp(-elapsed / max(tau, 1e-3))
            self._turn_filtered += alpha * (turn - self._turn_filtered)
            self._turn_filtered -= float(np.dot(self._turn_filtered, u_hat)) * u_hat
            self._turn_prev_raw = turn.copy()

            # Jerk / slew-rate limit on turning acceleration (prevents abrupt lateral snaps)
            delta = self._turn_filtered - self._a_perp_slewed
            d_norm = float(np.linalg.norm(delta))
            max_step = c.a_pn_jerk_max * elapsed
            if d_norm > max_step and d_norm > 1e-12:
                self._a_perp_slewed = self._a_perp_slewed + delta * (max_step / d_norm)
            else:
                self._a_perp_slewed = self._turn_filtered.copy()
        return self._a_perp_slewed.copy()

    # ------------------------------------------------------------------ kinematic clamping
    def _clamp_accel_priority(self, a_perp: np.ndarray, a_axial: np.ndarray, prm: PlannerParams) -> np.ndarray:
        """Prioritize lateral 3D PN acceleration `a_perp`, scaling `a_axial` down first when airframe limits bind."""
        lim = effective_limits(prm, G)
        ah_max = max(float(lim["a_h_mps2"]), 1.0)
        az_lo = -float(prm.az_dn_max_mps2) * prm.plan_margin
        az_hi = float(prm.az_up_max_mps2) * prm.plan_margin

        ap = np.asarray(a_perp, dtype=np.float64).copy()
        aa = np.asarray(a_axial, dtype=np.float64).copy()

        ap[2] = float(np.clip(ap[2], az_lo, az_hi))
        aph = float(math.hypot(ap[0], ap[1]))
        if aph > ah_max and aph > 1e-9:
            ap[:2] *= ah_max / aph
            aa[:] = 0.0
            return ap

        # Binary-style analytic scale s in [0, 1] on a_axial so ||(ap + s*aa)_xy|| <= ah_max
        ux, uy = ap[0], ap[1]
        vx, vy = aa[0], aa[1]
        vv = vx * vx + vy * vy
        s = 1.0
        if vv > 1e-9:
            uv = ux * vx + uy * vy
            uu = ux * ux + uy * uy
            disc = max(uv * uv - vv * (uu - ah_max * ah_max), 0.0)
            s_h = (-uv + math.sqrt(disc)) / vv
            s = float(np.clip(s_h, 0.0, 1.0))
        tot = ap + s * aa
        tot[2] = float(np.clip(tot[2], az_lo, az_hi))
        return tot

    def _clamp_velocity(self, v: np.ndarray, prm: PlannerParams) -> np.ndarray:
        lim = effective_limits(prm, G)
        vh_lim = min(float(prm.v_max_mps), max(float(lim["v_h_mps"]), self.cfg.v_top_usage * float(lim["v_top_mps"])))
        out = np.asarray(v, dtype=np.float64).copy()
        out[2] = float(np.clip(out[2], -float(prm.vz_dn_max_mps), float(prm.vz_up_max_mps)))
        vh = float(math.hypot(out[0], out[1]))
        if vh > vh_lim and vh > 1e-9:
            out[:2] *= vh_lim / vh
        return out

    def _rollout_yaw(self, yaw0: float, yaw_goal: float, ts: np.ndarray, prm: PlannerParams) -> np.ndarray:
        lim = math.radians(min(float(prm.yaw_rate_max_dps), float(self.cfg.pn_yaw_rate_max_dps)))
        dyaw = float(wrap_pi(yaw_goal - yaw0))
        tau = ts - ts[0]
        yaw = wrap_pi(yaw0 + np.clip(dyaw * (1.0 - np.exp(-self.cfg.k_yaw * tau)), -lim * tau, lim * tau))
        return np.asarray(yaw, dtype=np.float64)
