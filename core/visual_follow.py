"""core/visual_follow.py — camera-only "Follow and film" behavior after reaching the follow breakpoint.

After Go, no ISAC measurements arrive; once the approach reaches the follow point, this behavior
tracks the target purely from camera bounding boxes by centering the bbox in the frame and adjusting
range until bbox height matches the Zoom target fraction. On bbox dropout, it holds the estimated
target velocity, heading, and altitude (backing off only if the filter predicts the target is too close).

Estimation from each TRACK bbox (drone pose interpolated at image timestamp via `StateHistory`,
with velocity extrapolation when the frame is newer than the latest state):
  * Bbox center ray yields horizontal bearing `psi_m` and elevation `el`; normalized height
    `h = bbox_h / img_h` satisfies pinhole scaling `h * r = K`.
  * 5-state horizontal EKF `[p_E, p_N, v_E, v_N, lambda = ln K]` ingests bearing (`sigma_bearing`)
    and `ln h = lambda - ln(rho / cos el)` with adaptive variance + pixel-quantization correlation
    inflation. Initial scale `K0` is the median of `h_i * r_pred(t_i)` over up to `h0_n` initial
    unclipped frames within `h0_window_s`. Mahalanobis gating rejects outlier size measurements;
    persistent rejections trigger range resync. Process noise adapts via signed normalized residuals
    for target maneuvers, and per-frame velocity updates are rate-limited. Scale `lambda` is only
    updated when the drone actively changes range (`|u| >= K_learn_u_mps`), bbox height <= `K_freeze_h`,
    and residuals are within 2 sigma. Bearing updates project strictly perpendicular to the LOS.
  * Target altitude is estimated by a 1D constant-velocity KF `[u, v_u]` driven by `dz = rho_hat * tan(el)`.

Control law (with predicted horizontal range `rho_hat`, unit direction `e_hat`, `x = ln(rho_hat / rho*)`):
  * `rho* = sqrt(r*^2 - dz^2)` with `r* = K / h*`, clamped to `[d_min, d_max]` and view-angle bounds.
  * Scale-invariant log-range law `u = k_log * rho_hat * x` for `x >= -knee`, with stronger backoff
    gain `k_log_back` closer than `-knee`. Closing/backoff rates are bounded proportionally to `rho_hat`,
    augmented by measured `d(ln rho_hat)/dt` damping, TTC collision-avoidance braking, raw-bbox
    oversize backoff, and absolute velocity safety bounds.
  * Horizontal command `v_cmd_h = v_hat_t + u * e_hat` (capped at `v_max`); vertical PI + tilt
    feedforward centers the target on the optical axis; yaw tracks `e_hat` + horizontal bbox-center
    integral bias + LOS angular-rate feedforward.
  * Outputs a smooth 3 s `PlanTable` with exponential velocity and yaw shaping under `a_max` and
    `yaw_rate_max`, continuing from the previous plan reference when within tracking tolerance.

Pure Python (no ROS/GUI/MAVLink). Implements the `core/behavior.LastPhase` interface.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Deque, List, Optional

import numpy as np

from .camera_mount import mount_kw
from .geo import wrap_pi
from .planner_api import PHASE_FOLLOW, PlannerParams, PlanTable
from .visual import pixel_ray_enu

MODE_ACQUIRE, MODE_TRACK, MODE_HOLD = "acquire", "track", "hold"


@dataclass(frozen=True)
class VisualFollowConfig:
    plan_period_s: float = 0.1        # 10 Hz planning (+ immediate replan on detections)
    plan_horizon_s: float = 3.0
    plan_dt_s: float = 0.1
    hold_after_s: float = 0.6         # enter HOLD if no bbox arrives for > max(hold_after_s, hold_gap_mult * median_dt)
    hold_gap_mult: float = 3.0
    # ---- horizontal target Kalman filter
    sigma_a_mps2: float = 0.2         # steady-state target acceleration process noise density (maneuvers handled by maneuver_adapt)
    sigma_v0_mps: float = 1.5         # initial uncertainty on target velocity prior at breakpoint
    a_tgt_max_mps2: float = 8.0       # per-bbox cap on estimated target velocity change (a_tgt_max * dt)
    sigma_ln: float = 0.06            # baseline log-bbox-size measurement noise (beyond pixel quantization)
    sigma_px: float = 1.0             # bbox edge noise [px] -> relative sigma_px / h_px
    px_corr: float = 8.0              # variance multiplier accounting for temporally correlated quantization on small bboxes
    sigma_bearing_rad: float = 0.006  # bearing measurement noise (bbox center + attitude)
    noise_adapt: float = 0.05         # EWMA gain for adaptive effective sigma_ln from squared log-size residuals; 0 = disabled
    corr_adapt: float = 0.02          # EWMA gain for lag-1 autocorrelation phi -> R * (1 + phi)/(1 - phi); 0 = disabled
    corr_phi_max: float = 0.67        # caps correlation variance inflation at (1 + phi)/(1 - phi) = 5
    size_median_n: int = 1            # optional pre-filter median window over recent bbox heights (1 = disabled)
    huber_k: float = 0.0              # Huber variance inflation for size updates when |y| > huber_k * sigma (0 = disabled)
    sigma_ln_max: float = 0.25        # ceiling on adaptive sigma_ln so close-range size updates remain responsive
    gate_chi2: float = 12.0           # 1-DOF Mahalanobis chi-square gate on log-size innovation
    bearing_perp_only: bool = True    # restrict bearing updates strictly perpendicular to the LOS (see _TargetKF.update)
    estimate_K: bool = True           # estimate lambda = ln K online (observable during relative range maneuvers)
    sigma_lnK0: float = 0.6           # initial uncertainty on ln K at breakpoint
    sigma_lnK_rate: float = 0.005     # slow random-walk drift of ln K (1 / sqrt(s)) as viewing aspect varies
    K_learn_u_mps: float = 0.5        # update lambda only when commanded range rate |u| >= K_learn_u_mps
    K_learn_delay_s: float = 2.0      # wait this long after KF init before updating lambda
    K_learn_max_off_deg: float = 10.0 # update lambda only when bbox center is within this angle of image center
    K_freeze_h: float = 0.12          # freeze lambda ("consider" update) when bbox height exceeds this fraction
    resync_n: int = 5                 # consecutive gated size rejections before resetting range directly from bbox
    near_resync_frac: float = 1.5     # immediate safety resync when bbox >= this multiple of target and closer than predicted
    tau_dz_s: float = 0.5             # retained for config compatibility
    # ---- vertical control: center bbox vertically on the optical axis
    vertical: bool = True             # False holds altitude (v_z = 0)
    k_z: float = 1.0                  # 1/s: proportional gain on vertical optical-axis error (dz - dz*)
    vz_max_mps: float = 3.0
    vz_ff: bool = False               # whether to add estimated target vertical velocity feedforward (see _command)
    vz_tilt_ff: bool = True           # feedforward desired altitude change while closing/backing off with tilted camera
    k_z_i: float = 0.4                # 1/s^2: integral gain on vertical optical-axis error to eliminate steady climb/descent lag
    vz_i_max_mps: float = 2.5         # integral anti-windup clamp (<= vz_max_mps)
    az_max_mps2: float = 2.0
    sigma_az_mps2: float = 0.3        # target vertical acceleration process noise (altitude KF)
    # ---- scale-invariant log-range control law: true closing rate k * rho * ln(rho / rho*) is independent of K scale error
    k_log: float = 0.35               # 1/s: proportional log-range gain when farther than target
    k_log_back: float = 1.0           # 1/s: stronger backoff gain when closer than -knee (e.g., sudden target braking)
    k_i_log: float = 0.0              # 1/s^2: optional integral gain on log-range error near equilibrium (0 = disabled)
    i_log_band: float = 0.2           # active |ln(rho / rho*)| band for log-range integrator
    i_max_frac: float = 0.15          # clamp |u_i| <= i_max_frac * rho
    near_knee: float = 0.0            # minimum backoff knee when h* > near_knee_h
    near_knee_h: float = 0.2
    back_knee: float = 0.0            # minimum |ln(rho / rho*)| threshold before engaging k_log_back
    close_rate_frac: float = 0.2      # max closing speed <= close_rate_frac * rho (TTC >= 5 s)
    back_rate_frac: float = 1.5       # max backoff speed <= back_rate_frac * rho
    zoom_out_rate_frac: float = 0.4   # gentle backoff cap after Zoom target is reduced (while not closing)
    zoom_out_window_s: float = 10.0   # duration of gentle zoom-out window
    v_close_max_mps: float = 8.0      # absolute closing speed safety cap
    v_back_max_mps: float = 6.0       # absolute backoff speed safety cap
    ttc_min_s: float = 2.5            # scale-invariant TTC threshold when inside target range -> cancel closing velocity
    ttc_gain: float = 1.5             # TTC braking gain: u <= -ttc_gain * closing
    rate_window_s: float = 0.6        # regression window for measured d(ln rho_hat)/dt (= -bbox growth rate)
    k_rate: float = 0.5               # damping gain when measured closing rate exceeds threshold while closing in
    rate_brake_frac: float = 1.5      # multiplier on close_rate_frac before far-range rate damping engages
    k_rate_near: float = 2.0          # stronger damping gain once at/inside target range (x < rate_near_x)
    rate_near_x: float = 0.05
    raw_window_s: float = 0.3         # raw-bbox safety guard window: median raw h >= raw_big_frac * h* forces backoff
    raw_big_frac: float = 1.35        # overrides filter lag if target grows excessively large in frame
    a_close_mps2: float = 1.0         # retained for config compatibility
    # ---- maneuver process-noise adaptation: EWMA of signed normalized range residuals scales sigma_a^2
    maneuver_adapt: float = 0.1       # EWMA factor; 0 = disabled
    maneuver_gain: float = 200.0
    maneuver_thr: float = 0.4         # |EWMA| threshold before inflating process noise
    maneuver_q_max: float = 30.0      # maximum process-noise variance multiplier
    # ---- smooth trajectory shaping
    tau_v_s: float = 0.35             # exponential velocity shaping time constant
    tau_ff_s: float = 0.0             # optional low-pass filter on v_hat_t feedforward (0 = disabled)
    tau_cmd_s: float = 0.0            # optional low-pass filter on v_cmd (backoff along LOS bypasses filter; 0 = disabled)
    tau_yaw_s: float = 0.4
    yaw_ff: bool = True               # enable LOS angular-rate yaw feedforward
    k_yaw_i: float = 0.3              # 1/s: integral trim on horizontal bbox-center offset to cancel static yaw/mount bias
    yaw_i_max_deg: float = 10.0
    a_max_mps2: float = 3.0           # horizontal acceleration cap during filming (matching PipelineConfig.follow_a_max_mps2)
    edge_margin_deg: float = 5.0      # keep target at least this far from top/bottom FOV edges
    max_view_angle_deg: float = 75.0  # maximum elevation/depression view angle (prevents flying directly overhead)
    bearing_gate_deg: float = 60.0    # reject single bboxes deviating more than this angle from predicted bearing
    bearing_resync_n: int = 8         # consecutive bearing-gate rejections over >= bearing_resync_s -> reset target to bbox
    bearing_resync_s: float = 0.3
    h0_n: int = 5                     # initial unclipped bbox count for median K0 and default target height h0
    h0_window_s: float = 0.6          # max initial collection window for K0 (holds breakpoint velocity until ready)
    max_frame_age_s: float = 1.0      # discard detections older than this relative to t_now
    ref_tol_m: float = 5.0            # continue from previous plan reference when measured state is within tolerances
    ref_tol_mps: float = 3.0
    ref_tol_yaw_deg: float = 20.0
    d_max_m: float = 300.0
    min_h_px: float = 2.0


class _TargetKF:
    """5-state EKF for horizontal target position/velocity (ENU, m, m/s) and lambda = ln K (K = h * r, m).
    State: [p_E, p_N, v_E, v_N, lambda]. Measurements: bearing psi = atan2(dp_N, dp_E) and ln h = lambda - ln(rho / cos el)."""

    def __init__(self, t: float, x0: np.ndarray, P0: np.ndarray, sigma_a: float, q_lam: float) -> None:
        self.t = float(t)
        self.x = np.array(x0, float)
        self.P = np.array(P0, float)
        self.q = sigma_a ** 2
        self.q_scale = 1.0
        self.q_lam = q_lam

    def predicted(self, t: float):
        dt = max(float(t) - self.t, 0.0)
        F = np.eye(5)
        F[0, 2] = F[1, 3] = dt
        q = self.q * self.q_scale
        Q1 = np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]]) * q
        Q = np.zeros((5, 5))
        Q[np.ix_([0, 2], [0, 2])] = Q1
        Q[np.ix_([1, 3], [1, 3])] = Q1
        Q[4, 4] = self.q_lam * dt
        return F @ self.x, F @ self.P @ F.T + Q

    def predict(self, t: float) -> None:
        if t > self.t:
            self.x, self.P = self.predicted(t)
            self.t = float(t)

    def bearing_innov(self, pd: np.ndarray, psi_m: float):
        d = self.x[:2] - pd
        r2 = max(float(d @ d), 0.09)
        H = np.array([-d[1] / r2, d[0] / r2, 0.0, 0.0, 0.0])
        return float(wrap_pi(psi_m - math.atan2(d[1], d[0]))), H

    def size_innov(self, pd: np.ndarray, ln_h: float, cos_el: float):
        d = self.x[:2] - pd
        rho = max(float(np.linalg.norm(d)), 0.3)
        H = np.array([-d[0] / rho ** 2, -d[1] / rho ** 2, 0.0, 0.0, 1.0])
        return ln_h - (self.x[4] - math.log(rho / max(cos_el, 0.05))), H

    def update(self, y: float, H: np.ndarray, R: float, freeze_lam: bool = False,
               perp_to: Optional[np.ndarray] = None) -> None:
        S = float(H @ self.P @ H) + R
        K = self.P @ H / S
        if freeze_lam:
            K[4] = 0.0                                               # consider update: hold lambda fixed (Joseph form stays valid)
        if perp_to is not None:
            # Restrict bearing update strictly perpendicular to LOS so elongated range covariance never converts
            # small bearing innovations into spurious along-LOS range shifts.
            e = perp_to
            K[:2] -= float(K[:2] @ e) * e
            K[2:4] -= float(K[2:4] @ e) * e
        self.x = self.x + K * y
        I_KH = np.eye(5) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * R        # Joseph form for numerical stability
        self.P = 0.5 * (self.P + self.P.T)


class _AltKF:
    """1D constant-velocity Kalman filter for target ENU Up altitude."""

    def __init__(self, t: float, z: float, r: float, sigma_v: float, sigma_a: float) -> None:
        self.t, self.x = float(t), np.array([z, 0.0])
        self.P = np.diag([r, sigma_v ** 2])
        self.q = sigma_a ** 2

    def predicted(self, t: float):
        dt = max(float(t) - self.t, 0.0)
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        return F @ self.x, F @ self.P @ F.T + Q

    def update(self, t: float, z: float, r: float) -> None:
        if t > self.t:
            self.x, self.P = self.predicted(t)
            self.t = float(t)
        S = self.P[0, 0] + r
        K = self.P[:, 0] / S
        self.x = self.x + K * (z - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])
        self.P = 0.5 * (self.P + self.P.T)


def _rot_cov(e: np.ndarray, s_par: float, s_perp: float) -> np.ndarray:
    E = np.array([[e[0], -e[1]], [e[1], e[0]]])
    return E @ np.diag([s_par ** 2, s_perp ** 2]) @ E.T


def _lp(dt: float, tau: float) -> float:
    return 1.0 - math.exp(-max(dt, 0.0) / max(tau, 1e-6))


class VisualFollow:
    """Camera-only "Follow and film" behavior (see module docstring)."""

    implemented = True

    def __init__(self, cfg: Optional[VisualFollowConfig] = None) -> None:
        self.cfg = cfg or VisualFollowConfig()
        self.plan_period_s = self.cfg.plan_period_s
        self._notes: List[str] = []
        self.mode = MODE_ACQUIRE
        self.t_start: Optional[float] = None
        self.r0: float = math.nan
        self.K: Optional[float] = None
        self.h0: Optional[float] = None
        self.kf: Optional[_TargetKF] = None
        self.kf_t0 = 0.0
        self._v_drone_now = np.zeros(3)
        self.zkf: Optional[_AltKF] = None            # target absolute altitude + vertical velocity
        self._el_axis = 0.0                          # optical-axis elevation angle (rad, + = up) at last bbox
        self.yaw_bias = 0.0                          # rad, added to desired yaw (horizontal center-offset integral)
        self.vz_i = 0.0                              # m/s, vertical optical-axis error integral term (k_z_i)
        self._t_vz_i: Optional[float] = None
        self.cx_off_deg = math.nan
        self.v_prior: np.ndarray = np.zeros(2)
        self.rho_hat: Optional[float] = None         # estimated horizontal range to target (m) at last bbox
        self.rho_star: float = math.nan
        self._h_init: List[float] = []
        self._t_h_init: Optional[float] = None
        self._init_meas: List[tuple] = []            # (t, h * r_pred) samples from initial bboxes -> K0
        self._n_rej_run = 0
        self._s2_ln: Optional[float] = None          # adaptive effective log-size variance
        self._nis = 0.0                              # EWMA of signed normalized range residuals (maneuver detector)
        self._phi_num, self._phi_den, self._y_prev = 0.0, 1.0, None   # lag-1 autocorrelation accumulators for ln h residuals
        self._lnrho_hist: Deque = deque(maxlen=200)  # (t, ln rho_hat) after each accepted bbox
        self.lam_meas: Optional[float] = None        # measured d(ln rho_hat)/dt (1/s; < 0 = closing)
        self._t_zoom_out: Optional[float] = None     # timestamp of most recent Zoom-out reduction
        self._h_raw: Deque = deque(maxlen=100)       # recent raw (t, h) samples for close-range oversize guard
        self._h_med_buf: Deque = deque(maxlen=16)    # (t, h) buffer for optional median pre-filtering
        self._t_now_cmd = 0.0
        self._u_last = 0.0                           # most recent radial command u (m/s, + = closing)
        self._vt_slow: Optional[np.ndarray] = None
        self._ui = 0.0                               # log-range error integral (m/s)
        self._t_ui: Optional[float] = None
        self._t_vt_slow = 0.0
        self.n_resync = 0
        self.n_bearing_rejected = 0
        self._brej_run: List[float] = []             # timestamps of consecutive bearing-gate rejections
        self._resync_bearing = False
        self.e_hat: Optional[np.ndarray] = None      # unit horizontal direction toward target at last bbox
        self.dz: float = 0.0                         # estimated target - drone altitude difference (m)
        self.err: float = 0.0                        # e = rho_hat - rho_star (m) at last plan
        self.v_ff: np.ndarray = np.zeros(2)          # estimated target horizontal velocity (exposed in status)
        self.t_last_bbox: Optional[float] = None
        self._bbox_dts: Deque[float] = deque(maxlen=10)
        self.t_used = -math.inf
        self.yaw_hold: Optional[float] = None
        self._v_hold0: Optional[np.ndarray] = None
        self._v_cmd_f: Optional[np.ndarray] = None
        self._t_cmd_f: Optional[float] = None
        self.v_cmd: Optional[np.ndarray] = None
        self.h_meas = math.nan
        self.h_last_raw = math.nan
        self.h_target = math.nan
        self.r_target = math.nan
        self.zoom_frac: Optional[float] = None
        self.n_frames = self.n_used = self.n_size_rejected = self.n_holds = 0
        self._last_ctx = None

    # ------------------------------------------------------------------ behavior interface
    def start(self, ctx) -> None:
        self.t_start = ctx.t_breakpoint_s
        d = ctx.drone
        tn = ctx.target_now
        if tn is not None:
            self.r0 = float(np.linalg.norm(tn.p_enu - d.p_enu))
        if not (math.isfinite(self.r0) and self.r0 > 0.5):
            p = ctx.prm
            self.r0 = math.sqrt(p.offset_dx_m ** 2 + p.offset_dy_m ** 2 + p.offset_h_m ** 2)
        v_prior = tn.v_enu[:2] if tn is not None and np.all(np.isfinite(tn.v_enu[:2])) else d.v_enu[:2]
        self.v_prior = np.array(v_prior, float)
        self.v_ff = self.v_prior.copy()
        self.yaw_hold = float(d.yaw_rad)
        self.mode = MODE_ACQUIRE
        self._note(f"t = {ctx.t_now_s:.2f} s: Follow and film (camera only): centre bbox, bbox height -> zoom %; range at "
                   f"breakpoint {self.r0:.1f} m, target velocity prior ({self.v_ff[0]:.1f}, {self.v_ff[1]:.1f}) m/s")

    def done(self, ctx) -> bool:
        return False                                  # runs continuously until stopped externally

    def plan(self, ctx) -> Optional[PlanTable]:
        self._sync(ctx)
        st = ctx.states.latest() if ctx.states is not None else None
        if st is None:
            return None                               # no measured state yet: caller falls back to follow planner
        c = self.cfg
        prm, t_now = ctx.prm, ctx.t_now_s
        if c.a_max_mps2 is not None and c.a_max_mps2 < prm.a_max_mps2:
            prm = replace(prm, a_max_mps2=float(c.a_max_mps2))
        self.zoom_frac = ctx.zoom_frac
        gap = max(c.hold_after_s, c.hold_gap_mult * float(np.median(self._bbox_dts))) if self._bbox_dts else c.hold_after_s
        fresh = self.t_last_bbox is not None and t_now - self.t_last_bbox <= gap and self.kf is not None
        p_m = st.p_enu + st.v_enu * max(t_now - st.t_s, 0.0)        # propagate measured state to t_now
        self._v_drone_now = np.asarray(st.v_enu, float)
        yaw_rate_ff = 0.0
        if fresh:
            if self.mode != MODE_TRACK:
                self._note(f"t = {t_now:.2f} s: Follow and film -> TRACK (bbox)")
            self.mode = MODE_TRACK
            v_cmd, yaw_goal, yaw_rate_ff = self._command(prm, t_now, p_m, blind=False)
            self.yaw_hold = None
        else:
            if self.mode == MODE_TRACK:
                self.n_holds += 1
                self._note(f"t = {t_now:.2f} s: Follow and film: bbox lost -> HOLD (keep target velocity, heading, altitude;"
                           f" back off if predicted too close)")
                self.mode = MODE_HOLD
            if self.yaw_hold is None:
                self.yaw_hold = float(st.yaw_rad)
            if self.kf is not None:
                v_cmd, _, _ = self._command(prm, t_now, p_m, blind=True)
            else:                                                       # no bbox yet: hold velocity from breakpoint
                if self._v_hold0 is None:
                    self._v_hold0 = np.array([st.v_enu[0], st.v_enu[1], 0.0])
                v_cmd = self._v_hold0.copy()
            yaw_goal = float(self.yaw_hold)
        if c.tau_cmd_s > 0 and self._v_cmd_f is not None and self._t_cmd_f is not None and t_now > self._t_cmd_f:
            # Low-pass filter velocity command to damp bbox jitter, but pass LOS backoff components unfiltered for safety
            g = _lp(t_now - self._t_cmd_f, c.tau_cmd_s)
            d = v_cmd - self._v_cmd_f
            e3 = np.array([self.e_hat[0], self.e_hat[1], 0.0]) if self.e_hat is not None else np.zeros(3)
            d_los = float(d @ e3)
            if d_los < 0:
                v_cmd = self._v_cmd_f + g * (d - d_los * e3) + d_los * e3
            else:
                v_cmd = self._v_cmd_f + g * d
        self._v_cmd_f, self._t_cmd_f = v_cmd.copy(), t_now
        self.v_cmd = v_cmd
        n = max(2, int(round(c.plan_horizon_s / c.plan_dt_s)) + 1)
        ts = t_now + c.plan_dt_s * np.arange(n)
        p0, v0, yaw0 = p_m, st.v_enu.copy(), float(st.yaw_rad)
        pl = ctx.follow_plan
        if pl is not None and pl.planner == "visual_follow" and pl.t_s[0] <= t_now <= pl.t_s[-1]:
            pr, vr, yr = pl.at(t_now)
            if np.linalg.norm(pr - p_m) <= c.ref_tol_m and np.linalg.norm(vr - st.v_enu) <= c.ref_tol_mps:
                p0, v0 = pr, vr                                        # continue from plan reference; FC tracks residual lag
            if abs(float(wrap_pi(yr - st.yaw_rad))) <= math.radians(c.ref_tol_yaw_deg):
                yaw0 = float(yr)
        tau = ts - t_now
        prm_s = replace(prm, az_up_max_mps2=min(prm.az_up_max_mps2, c.az_max_mps2),
                        az_dn_max_mps2=min(prm.az_dn_max_mps2, c.az_max_mps2))
        v, a = self._shape_rows(v0, v_cmd, tau, prm_s, c.tau_v_s)
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(ts)[:, None], axis=0)])
        yaw = self._yaw_rows(yaw0, yaw_goal, yaw_rate_ff, tau, prm, c.tau_yaw_s)
        info = dict(status="ok", mode=self.mode, h_meas=self.h_meas, h_target=self.h_target, r_target_m=self.r_target,
                    err_m=self.err, K=self.K, n_frames=self.n_frames)
        return PlanTable(t_s=ts, p_enu=p, v_enu=v, a_enu=a, yaw_rad=np.asarray(yaw, float),
                         phase=np.full(n, PHASE_FOLLOW), t_ref_s=t_now, planner="visual_follow", info=info)

    def status(self) -> dict:
        f = lambda x, k=4: None if x is None or not math.isfinite(x) else round(float(x), k)   # noqa: E731
        return dict(mode=self.mode, h_meas=f(self.h_meas), h_target=f(self.h_target), r_target_m=f(self.r_target, 2),
                    err_m=f(self.err, 2), K=self.K, frames=self.n_frames, used=self.n_used,
                    size_rejected=self.n_size_rejected, bearing_rejected=self.n_bearing_rejected, resync=self.n_resync,
                    holds=self.n_holds, yaw_bias_deg=round(math.degrees(self.yaw_bias), 2),
                    cx_off_deg=f(self.cx_off_deg, 2),
                    v_target_enu=[round(float(x), 2) for x in self.v_ff],
                    v_cmd_enu=None if self.v_cmd is None else [round(float(x), 2) for x in self.v_cmd])

    def pop_notes(self) -> List[str]:
        out, self._notes = self._notes, []
        return out

    # ------------------------------------------------------------------ measurements
    def _sync(self, ctx) -> None:
        if ctx is self._last_ctx:
            return
        self._last_ctx = ctx
        if self.t_start is None:
            self.start(ctx)
        self.zoom_frac = ctx.zoom_frac
        for d in ctx.detections:
            t = float(d.get("t", -math.inf))
            if t <= self.t_used or ctx.t_now_s - t > self.cfg.max_frame_age_s:
                continue
            self.t_used = t
            self.n_frames += 1
            bb = d.get("bbox")
            if d.get("state") != "TRACK" or bb is None:
                continue
            st = ctx.states.at(t) if ctx.states is not None else None
            if st is None:
                st = ctx.states.latest() if ctx.states is not None else None
                if st is None or abs(st.t_s - t) > 0.25:
                    continue
                if t > st.t_s:     # image newer than latest state sample: extrapolate position via velocity
                    st = replace(st, t_s=t, p_enu=st.p_enu + st.v_enu * (t - st.t_s))
            self._measure(d, st, t, ctx.prm)

    def _measure(self, d: dict, st, t: float, prm: PlannerParams) -> None:
        c = self.cfg
        bb = [float(x) for x in d["bbox"]]
        W, H = float(d.get("width") or 1440.0), float(d.get("height") or 1080.0)
        h_px = bb[3] - bb[1]
        if h_px < c.min_h_px:
            return
        clipped = bb[0] <= 1 or bb[1] <= 1 or bb[2] >= W - 1 or bb[3] >= H - 1
        ray = pixel_ray_enu(0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]), W, H, prm.fov_h_deg, prm.fov_v_deg,
                            prm.cam_tilt_deg, st.R_body, **mount_kw(prm))
        nh = math.hypot(ray[0], ray[1])
        if nh < 1e-6:
            return                                     # target directly above/below drone: horizontal bearing undefined
        e_m = ray[:2] / nh
        pd = np.asarray(st.p_enu[:2], float)
        if self.kf is not None:
            self.kf.predict(t)
            rp = self.kf.x[:2] - pd
            rho_pred = max(float(np.linalg.norm(rp)), 0.3)
            if float(e_m @ (rp / rho_pred)) < math.cos(math.radians(c.bearing_gate_deg)):
                self.n_bearing_rejected += 1
                self._brej_run.append(t)
                if len(self._brej_run) < c.bearing_resync_n or t - self._brej_run[0] < c.bearing_resync_s:
                    return
                self._resync_bearing = True          # consistent detections across multiple frames: resync target position below
            self._brej_run = []
        else:
            rho_pred = None
        h = h_px / H
        if c.size_median_n > 1 and not clipped:
            # Optional median pre-filter over recent bboxes (<= 0.25 s) to suppress single-frame size spikes
            self._h_med_buf.append((t, h))
            while self._h_med_buf and (len(self._h_med_buf) > c.size_median_n or self._h_med_buf[0][0] < t - 0.25):
                self._h_med_buf.popleft()
            h_px = float(np.median([x for _, x in self._h_med_buf])) * H
            h_raw_frame = h
            h = h_px / H
        else:
            h_raw_frame = h
        self.h_last_raw = h
        # Clipped bbox height is still a valid lower bound on apparent target size for the close-range safety guard
        self._h_raw.append((t, h_raw_frame))
        while self._h_raw and self._h_raw[0][0] < t - c.raw_window_s:
            self._h_raw.popleft()
        el = math.atan2(float(ray[2]), nh)
        cos_el = math.cos(el)
        if not clipped and len(self._h_init) < c.h0_n:
            self._h_init.append(h)
            self.h0 = float(np.median(self._h_init))
        s2_nom = c.sigma_ln ** 2 + c.px_corr * (c.sigma_px / h_px) ** 2
        s2_ln = min(max(s2_nom, self._s2_ln if self._s2_ln is not None else 0.0), max(c.sigma_ln_max ** 2, s2_nom))
        if c.corr_adapt > 0:
            # Temporally correlated bbox size noise: inflate effective variance by (1 + phi) / (1 - phi)
            phi = max(0.0, min(c.corr_phi_max, self._phi_num / max(self._phi_den, 1e-9)))
            s2_ln *= (1.0 + phi) / (1.0 - phi)
        s_b = c.sigma_bearing_rad
        if self.kf is None:
            if clipped:
                return                                 # cannot initialize scale from a clipped bbox
            # Calibrate K0 as median of h_i * r_pred(t_i) over the initial collection window to reject single-frame transients.
            t_bp = self.t_start if self.t_start is not None else t
            r_pred = max(self.r0 + float((self.v_prior - np.asarray(st.v_enu[:2], float)) @ e_m) * max(t - t_bp, 0.0),
                         0.3 * self.r0)
            self._init_meas.append((t, h * r_pred))
            if len(self._init_meas) < c.h0_n and t - self._init_meas[0][0] < c.h0_window_s:
                return                                 # wait for enough initial bboxes while holding breakpoint velocity
            K0 = float(np.median([k for _, k in self._init_meas]))
            lam0 = math.log(K0)
            # rho = r_pred * cos(el); ln K uncertainty is correlated with radial range uncertainty
            rho_m = r_pred * cos_el
            sl0 = c.sigma_lnK0 if c.estimate_K else 0.0
            P0 = np.zeros((5, 5))
            P0[:2, :2] = _rot_cov(e_m, rho_m * math.sqrt(sl0 ** 2 + s2_ln), rho_m * s_b)
            P0[2:4, 2:4] = np.eye(2) * c.sigma_v0_mps ** 2
            P0[4, 4] = sl0 ** 2
            P0[:2, 4] = P0[4, :2] = rho_m * sl0 ** 2 * e_m
            q_lam = c.sigma_lnK_rate ** 2 if c.estimate_K else 0.0
            self.kf = _TargetKF(t, np.array([*(pd + rho_m * e_m), *self.v_prior, lam0]), P0, c.sigma_a_mps2, q_lam)
            self.kf_t0 = t
            self.K = K0
            self._note(f"t = {t:.2f} s: Follow and film: K0 = {self.K:.3f} m (median h*r of first {len(self._init_meas)} bboxes, "
                       f"r0 {self.r0:.1f} m)"
                       + (" — K estimated online" if c.estimate_K else ""))
        else:
            kf = self.kf
            if self._resync_bearing:
                self._resync_bearing = False
                rho_new = math.exp(kf.x[4]) / h * cos_el
                if clipped:                            # clipped bbox gives a lower bound on h -> upper bound on rho
                    rho_new = min(rho_new, rho_pred)
                kf.x[:2] = pd + rho_new * e_m
                Pll = kf.P[4, 4]
                kf.P[:2, :2] = _rot_cov(e_m, rho_new * math.sqrt(Pll + s2_ln), rho_new * s_b)
                kf.P[:2, 2:4] = kf.P[2:4, :2] = 0.0
                kf.P[:2, 4] = kf.P[4, :2] = rho_new * Pll * e_m
                kf.P[2:4, 2:4] = np.eye(2) * (2.0 * c.sigma_v0_mps) ** 2    # widen velocity covariance to re-converge quickly
                self._lnrho_hist.clear()
                self._h_raw.clear()
                self._nis = 0.0
                self.n_resync += 1
                self._note(f"t = {t:.2f} s: Follow and film: prediction drifted (bbox rejected by the bearing gate "
                           f"{c.bearing_resync_n}x in a row) -> reset target to the bbox, range {rho_new:.1f} m")
            fx_ = 0.5 * W / math.tan(math.radians(0.5 * prm.fov_h_deg))
            fy_ = 0.5 * H / math.tan(math.radians(0.5 * prm.fov_v_deg))
            off_now = math.hypot(math.atan((0.5 * (bb[0] + bb[2]) - 0.5 * W) / fx_),
                                 math.atan((0.5 * (bb[1] + bb[3]) - 0.5 * H) / fy_))
            v_before = kf.x[2:4].copy()
            dt_v = t - self.t_last_bbox if self.t_last_bbox is not None else 0.1
            y_b, H_b = kf.bearing_innov(pd, math.atan2(e_m[1], e_m[0]))
            kf.update(y_b, H_b, s_b ** 2, freeze_lam=True,                  # bearing carries no scale/range information
                      perp_to=e_m if c.bearing_perp_only else None)
            if not clipped:
                ln_h = math.log(h)
                y, H_s = kf.size_innov(pd, ln_h, cos_el)
                hph = float(H_s @ kf.P @ H_s)
                S = hph + s2_ln
                d2 = y * y / S
                if c.noise_adapt > 0:                  # adapt effective sigma_ln from residual variance minus predicted variance
                    s2 = self._s2_ln if self._s2_ln is not None else s2_nom
                    self._s2_ln = min((1.0 - c.noise_adapt) * s2 + c.noise_adapt * min(max(y * y - hph, 0.0), 9.0 * s2),
                                      max(c.sigma_ln_max ** 2, s2_nom))
                if c.corr_adapt > 0:
                    # Subtract running mean (self._nis) so sustained one-sided maneuver residuals are not misclassified as correlated noise
                    yn_ = y / math.sqrt(S) - self._nis
                    if self._y_prev is not None:
                        a_ = c.corr_adapt
                        self._phi_num = (1 - a_) * self._phi_num + a_ * yn_ * self._y_prev
                        self._phi_den = (1 - a_) * self._phi_den + a_ * yn_ * yn_
                    self._y_prev = yn_
                if c.maneuver_adapt > 0:
                    # Sustained one-sided normalized residuals indicate target acceleration -> inflate process noise
                    self._nis = (1.0 - c.maneuver_adapt) * self._nis + c.maneuver_adapt * max(-3.0, min(3.0, y / math.sqrt(S)))
                    kf.q_scale = min(c.maneuver_q_max, 1.0 + c.maneuver_gain * max(0.0, abs(self._nis) - c.maneuver_thr) ** 2)
                big = math.isfinite(self.h_target) and h >= c.near_resync_frac * self.h_target and y > 0
                if d2 <= c.gate_chi2:
                    if h > c.K_freeze_h:
                        # At close range treat K as known and drop position-lambda cross-covariance to avoid scale drift
                        kf.P[:4, 4] = kf.P[4, :4] = 0.0
                    # Learn lambda only from well-centered, in-gate frames while actively changing range (|u| >= K_learn_u_mps)
                    # after initial settling, so target maneuvers or motion blur cannot corrupt the scale estimate.
                    learn = (abs(self._u_last) >= c.K_learn_u_mps and t - self.kf_t0 >= c.K_learn_delay_s
                             and abs(off_now) <= math.radians(c.K_learn_max_off_deg))
                    r_s = s2_ln
                    if c.huber_k > 0 and d2 > c.huber_k ** 2:   # Huber down-weighting for single-frame size spikes
                        r_s = s2_ln * d2 / c.huber_k ** 2
                    kf.update(y, H_s, r_s, freeze_lam=h > c.K_freeze_h or d2 > 4.0 or not learn)
                    self._n_rej_run = 0
                else:
                    self.n_size_rejected += 1
                    self._n_rej_run += 1
                    if self._n_rej_run >= c.resync_n or (big and self._n_rej_run >= 2):   # require 2 consecutive oversized bboxes
                        # Prediction drifted or target is much closer than predicted: resync range directly from bbox
                        rho_new = math.exp(kf.x[4]) / h * cos_el
                        kf.x[:2] = pd + rho_new * e_m
                        Pll = kf.P[4, 4]
                        kf.P[:2, :2] = _rot_cov(e_m, rho_new * math.sqrt(Pll + s2_ln), rho_new * s_b)
                        kf.P[:2, 2:4] = kf.P[2:4, :2] = 0.0
                        kf.P[:2, 4] = kf.P[4, :2] = rho_new * Pll * e_m
                        kf.P[2:4, 2:4] = np.maximum(kf.P[2:4, 2:4], np.eye(2) * (0.5 * c.sigma_v0_mps) ** 2)
                        self._n_rej_run = 0
                        self.n_resync += 1
            self.K = math.exp(kf.x[4])
            dv = kf.x[2:4] - v_before                  # clamp per-bbox target velocity jump to a_tgt_max * dt
            ndv, lim_v = float(np.linalg.norm(dv)), c.a_tgt_max_mps2 * max(min(dt_v, 0.5), 0.03)
            if ndv > lim_v:
                kf.x[2:4] = v_before + dv * (lim_v / ndv)
        x = self.kf.x
        r = x[:2] - pd
        self.rho_hat = max(float(np.linalg.norm(r)), 0.3)
        self.e_hat = r / self.rho_hat
        # ---- altitude: dz = filtered horizontal range * tan(ray elevation)
        dz_b = self.rho_hat * math.tan(el)
        self.dz = dz_b
        r_z = (self.rho_hat * c.sigma_bearing_rad / max(math.cos(el) ** 2, 0.05)) ** 2 + (0.1 * abs(dz_b)) ** 2 + 0.01
        z_m = float(st.p_enu[2]) + dz_b
        if self.zkf is None:
            self.zkf = _AltKF(t, z_m, r_z, 0.5, c.sigma_az_mps2)
        else:
            self.zkf.update(t, z_m, r_z)
        from .camera_mount import camera_axes_R
        xc, _, _ = camera_axes_R(st.R_body, prm.cam_tilt_deg, **mount_kw(prm))
        self._el_axis = math.asin(max(-1.0, min(1.0, float(xc[2]))))
        # ---- horizontal image centering: integrate bbox horizontal angle offset (+ = right) into yaw trim
        fx = 0.5 * W / math.tan(math.radians(0.5 * prm.fov_h_deg))
        off = math.atan((0.5 * (bb[0] + bb[2]) - 0.5 * W) / fx)
        self.cx_off_deg = math.degrees(off)
        if self.t_last_bbox is not None and c.k_yaw_i > 0:
            dt_i = min(max(t - self.t_last_bbox, 0.0), 0.5)
            lim_i = math.radians(c.yaw_i_max_deg)
            self.yaw_bias = max(-lim_i, min(lim_i, self.yaw_bias - c.k_yaw_i * off * dt_i))
        self.v_ff = x[2:4].copy()
        self._lnrho_hist.append((t, math.log(self.rho_hat)))
        while self._lnrho_hist and self._lnrho_hist[0][0] < t - c.rate_window_s:
            self._lnrho_hist.popleft()
        if len(self._lnrho_hist) >= 4 and self._lnrho_hist[-1][0] - self._lnrho_hist[0][0] >= 0.5 * c.rate_window_s:
            a_ = np.array(self._lnrho_hist)
            tt = a_[:, 0] - a_[:, 0].mean()
            yy = a_[:, 1] - a_[:, 1].mean()
            stt = max(float(tt @ tt), 1e-9)
            lam = float(tt @ yy) / stt
            res = yy - lam * tt
            s_lam = math.sqrt(float(res @ res) / max(len(tt) - 2, 1) / stt)
            # Only act on statistically significant log-range slopes (> 2 sigma) to avoid noise-triggered backoff
            self.lam_meas = lam if abs(lam) > 2.0 * s_lam else None
        else:
            self.lam_meas = None
        n = float(np.linalg.norm(self.v_ff))
        if n > prm.v_max_mps:
            self.kf.x[2:4] *= prm.v_max_mps / n
            self.v_ff = self.kf.x[2:4].copy()
        self.h_meas = self.K / math.hypot(self.rho_hat, self.dz) if self.K else math.nan
        if self.t_last_bbox is not None:
            self._bbox_dts.append(max(t - self.t_last_bbox, 1e-3))
        self.t_last_bbox = t
        self.n_used += 1

    # ------------------------------------------------------------------ control law
    def _targets(self, prm: PlannerParams) -> None:
        c = self.cfg
        h0 = self.h0 if self.h0 is not None else (self.h_last_raw if math.isfinite(self.h_last_raw) else 0.01)
        h_new = float(self.zoom_frac) if self.zoom_frac is not None and self.zoom_frac > 0 else float(h0)
        if math.isfinite(self.h_target) and h_new < 0.95 * self.h_target:
            self._t_zoom_out = self._t_now_cmd                # Zoom reduced: engage smooth backoff rate limit
        self.h_target = h_new
        K = self.K if self.K else self.r0 * h0
        r_star = min(max(K / max(self.h_target, 1e-4), prm.safe_dist_m, 0.5), c.d_max_m)
        self.r_target = r_star
        # Keep rho* >= rho_min so vertical view angle stays within FOV edge margin and <= max_view_angle_deg
        dep_max = min(prm.cam_tilt_deg + 0.5 * prm.fov_v_deg - c.edge_margin_deg if self.dz < 0 else
                      0.5 * prm.fov_v_deg - prm.cam_tilt_deg - c.edge_margin_deg, c.max_view_angle_deg)
        rho_min = abs(self.dz) / math.tan(math.radians(max(dep_max, 5.0)))
        self.rho_star = max(math.sqrt(max(r_star * r_star - self.dz * self.dz, 0.25)), rho_min)

    def _command(self, prm: PlannerParams, t_now: float, p_drone: np.ndarray, blind: bool):
        """Return (v_cmd 3D, yaw_goal, yaw_rate_ff) predicted to t_now. When `blind=True`, never close in."""
        c = self.cfg
        self._t_now_cmd = t_now
        self._targets(prm)
        xs, _ = self.kf.predicted(t_now)
        r = xs[:2] - np.asarray(p_drone[:2], float)
        rho = max(float(np.linalg.norm(r)), 0.3)
        e = r / rho
        vt = xs[2:4]
        self.err = rho - self.rho_star
        x = math.log(rho / max(self.rho_star, 0.3))     # > 0: farther than target (bbox smaller than desired)
        # Engage aggressive backoff (k_log_back) only past max(back_knee, 2 sigma_1s) to avoid noise-induced jerks
        s_ln = math.sqrt(max(self._s2_ln or 0.0, c.sigma_ln ** 2))
        dt_b = float(np.median(self._bbox_dts)) if self._bbox_dts else 0.1
        knee = max(c.back_knee, 2.0 * s_ln * math.sqrt(min(dt_b, 1.0)))
        if math.isfinite(self.h_target) and self.h_target > c.near_knee_h:
            knee = max(knee, c.near_knee)        # larger deadband at high Zoom where bbox jitter is larger
        closing = float((np.asarray(self._v_drone_now[:2], float) - vt) @ e)   # estimated closing speed
        lam = self.lam_meas if self.lam_meas is not None and not blind else None
        if lam is not None:
            closing = max(closing, -lam * rho)           # use measured optical closing speed if higher than model
        zooming_out = self._t_zoom_out is not None and t_now - self._t_zoom_out <= c.zoom_out_window_s
        if x >= -knee or (zooming_out and closing <= 0.0):
            # Farther than target, or smoothly backing off after a Zoom-out while not closing
            u = max(c.k_log * rho * x, -c.zoom_out_rate_frac * rho)
        else:                                            # closer than target beyond knee: aggressive backoff
            u = -rho * (c.k_log * knee + c.k_log_back * (-x - knee))
        if self.err < 0 and closing > 0 and rho / closing < c.ttc_min_s:
            u = min(u, -c.ttc_gain * closing)            # inside target range while still closing rapidly: cancel closing rate
        if lam is not None:
            # Measured log-range closing rate damping: tighter threshold and higher gain once near/inside target range
            near = x < c.rate_near_x
            thr = c.close_rate_frac * (1.0 if near else c.rate_brake_frac)
            if -lam > thr:
                u -= (c.k_rate_near if near else c.k_rate) * rho * (-lam - thr)
        if c.k_i_log > 0:
            # Small bounded log-range integrator near equilibrium to remove residual steady-state offset
            dt_i = min(max(t_now - self._t_ui, 0.0), 0.2) if self._t_ui is not None else 0.0
            self._t_ui = t_now
            if blind or abs(x) > c.i_log_band or zooming_out:
                self._ui *= math.exp(-dt_i / 2.0)
            else:
                self._ui += c.k_i_log * rho * x * dt_i
            lim_i = c.i_max_frac * rho
            self._ui = max(-lim_i, min(lim_i, self._ui))
            u += self._ui
        if self._h_raw and not blind and math.isfinite(self.h_target):
            h_med = float(np.median([hh for _, hh in self._h_raw]))
            if h_med >= c.raw_big_frac * self.h_target:
                u = min(u, -c.k_log_back * rho * math.log(h_med / self.h_target))
        if u > 0:
            u = 0.0 if blind else min(u, c.close_rate_frac * rho)
        else:
            u = max(u, -c.back_rate_frac * rho)
        # Absolute radial speed safety cap relative to the target
        u = max(-c.v_back_max_mps, min(c.v_close_max_mps, u))
        self._u_last = u
        if c.tau_ff_s > 0:
            # Optional low-pass filtered target velocity feedforward (uses faster braking estimate along LOS for safety)
            if self._vt_slow is None or blind:
                self._vt_slow = np.array(vt, float)
            else:
                g = _lp(t_now - self._t_vt_slow, c.tau_ff_s)
                self._vt_slow = self._vt_slow + g * (np.asarray(vt, float) - self._vt_slow)
            self._t_vt_slow = t_now
            vt_a = np.asarray(vt, float)
            par = min(float(vt_a @ e), float(self._vt_slow @ e))
            vt_ff = vt_a + (par - float(vt_a @ e)) * e
        else:
            vt_ff = vt
        v_h = vt_ff + u * e
        nv = float(np.linalg.norm(v_h))
        if nv > prm.v_max_mps:
            v_h *= prm.v_max_mps / nv
        # LOS angular rate for yaw feedforward: psi_dot = (r x v_rel) / rho^2
        v_rel = vt - v_h
        psi_rate = float(r[0] * v_rel[1] - r[1] * v_rel[0]) / (rho * rho) if c.yaw_ff else 0.0
        lim = 0.5 * math.radians(prm.yaw_rate_max_dps)
        psi_rate = max(-lim, min(lim, psi_rate))
        v_z = 0.0
        if c.vertical and self.zkf is not None and not blind:
            zx, _ = self.zkf.predicted(t_now)
            dz = float(zx[0]) - float(p_drone[2])
            dz_star = rho * math.tan(self._el_axis)         # target on optical axis (for gimbal: el = -cam_tilt)
            # Omit vz_ff by default: scale error in K injects (1 - s) * v_drone into estimated v_z, risking positive feedback
            v_z = (float(zx[1]) if c.vz_ff else 0.0) + c.k_z * (dz - dz_star)
            # Vertical error integral (k_z_i) removes steady lag against climbing/descending targets
            if c.k_z_i > 0.0:
                if self._t_vz_i is not None:
                    dt_i = min(max(t_now - self._t_vz_i, 0.0), 0.5)
                    lim_i = min(c.vz_i_max_mps, c.vz_max_mps)
                    self.vz_i = max(-lim_i, min(lim_i, self.vz_i + c.k_z_i * (dz - dz_star) * dt_i))
                self._t_vz_i = t_now
                v_z += self.vz_i
            # Feedforward change in dz* = rho * tan(el_axis) while closing/backing off (rho_dot ~= -u)
            v_z += self._u_last * math.tan(self._el_axis) if c.vz_tilt_ff else 0.0
            v_z = max(-c.vz_max_mps, min(c.vz_max_mps, v_z))
            if float(p_drone[2]) <= prm.u_min_m + 1.0 and v_z < 0.0:
                v_z = 0.0                                    # minimum-altitude geofence
                self.vz_i = max(self.vz_i, 0.0)              # prevent downward integral windup
        return np.array([v_h[0], v_h[1], v_z]), math.atan2(e[1], e[0]) + self.yaw_bias, psi_rate

    @staticmethod
    def _shape_rows(v0: np.ndarray, v_cmd: np.ndarray, tau: np.ndarray, prm: PlannerParams, tau_v: float):
        """Shape v(tau) toward v_cmd exponentially with time constant `tau_v`, starting with a linear
        accel-limited ramp if initial acceleration would exceed horizontal `a_max` or vertical `az`.
        Returns (v, a) with continuous acceleration."""
        tau = np.clip(np.asarray(tau, float), 0.0, None)
        T = max(tau_v, 1e-3)
        v = np.empty((len(tau), 3))
        a = np.empty((len(tau), 3))
        for idx, amax in ((slice(0, 2), max(prm.a_max_mps2, 1e-3)),
                          (slice(2, 3), max(min(prm.az_up_max_mps2, prm.az_dn_max_mps2), 1e-3))):
            d = (v_cmd - v0)[idx]
            n = float(np.linalg.norm(d))
            if n < 1e-9:
                v[:, idx] = v_cmd[idx]
                a[:, idx] = 0.0
                continue
            u = d / n
            t1 = max((n - amax * T) / amax, 0.0)          # linear ramp duration until remaining delta equals amax * T
            rem0 = min(n, amax * T)
            lin = tau < t1
            ex = np.exp(-np.clip(tau - t1, 0.0, None) / T)
            s = np.where(lin, amax * tau, n - rem0 * ex)  # accumulated speed change along u
            ac = np.where(lin, amax, rem0 / T * ex)
            v[:, idx] = v0[idx][None, :] + s[:, None] * u[None, :]
            a[:, idx] = ac[:, None] * u[None, :]
        return v, a

    @staticmethod
    def _yaw_rows(yaw0: float, yaw_goal: float, rate_ff: float, tau: np.ndarray, prm: PlannerParams, tau_yaw: float):
        """Shape yaw(tau) exponentially toward `yaw_goal + rate_ff * tau`, clamped to `yaw_rate_max`."""
        lim = math.radians(prm.yaw_rate_max_dps)
        goal = yaw_goal + rate_ff * tau
        d0 = float(wrap_pi(yaw_goal - yaw0))
        ideal = goal - d0 * np.exp(-tau / max(tau_yaw, 1e-3))     # equals yaw0 at tau = 0
        ideal = yaw0 + (ideal - ideal[0])
        out = np.empty_like(tau)
        out[0] = yaw0
        for k in range(1, len(tau)):
            step = ideal[k] - out[k - 1]
            dmax = lim * (tau[k] - tau[k - 1])
            out[k] = out[k - 1] + max(-dmax, min(dmax, step))
        return wrap_pi(out)

    def _note(self, s: str) -> None:
        self._notes.append(s)
        del self._notes[:-50]
