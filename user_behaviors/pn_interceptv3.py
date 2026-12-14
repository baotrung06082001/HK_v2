"""user_behaviors/pn_interceptv3.py — Terminal 3D Proportional Navigation + Center-Lock Coast guidance (LastPhase).

Implements the LastPhase pipeline contract:
  * Pure Python (no ROS / GUI / MAVLink imports), operating entirely in the ENU frame.
  * Uses ctx.states.at(t) + pixel_ray_enu(..., mount_kw(prm)) to compensate body attitude and camera mount
    (fixed-tilt or horizon-stabilized gimbal) at the exact image timestamp.
  * 8-state decoupled Kalman filter (6D inertial LOS [u, du] + 2D log-scale [ln(h), d(ln h)/dt]) with
    Mahalanobis outlier gating, glint-adaptive measurement noise R_los(w, h), and latency-compensated prediction.
  * 3D Proportional Navigation + axial closing speed control along the LOS.
  * Active Center-Lock Coast (LOCKED_COAST): once bbox width >= lock_w_thresh and the target stays centered
    (|ax|, |ay| <= lock_center_deg for lock_hold_s), locks the inertial collision velocity vector and yaw,
    disabling bbox feedback to eliminate close-range glint oscillation.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

from core.behavior import BehaviorContext, LastPhase
from core.camera_mount import mount_kw
from core.geo import wrap_pi
from core.planner_api import PHASE_FOLLOW, PlanTable, effective_limits
from core.visual import bbox_center_angles, pixel_ray_enu


# =============================================================================
# 1. CONFIGURATION PARAMETERS
# =============================================================================

@dataclass(frozen=True)
class PNInterceptConfig:
    # ---- 3D PN + Axial Closing Guidance
    n_pn: float = 3.2                 # Proportional navigation constant N
    k_close: float = 1.4              # 1/s: axial closing speed gain along LOS
    k_xy_align: float = 2.0           # 1/s: lateral collision-cone velocity alignment gain (zeroes v_rel_perp XY)
    k_z_align: float = 2.5            # 1/s: vertical collision-cone velocity alignment gain (counters FC Z-lag)
    a_align_max: float = 8.0          # m/s^2: clamp on collision-cone alignment acceleration
    v_close_des: float = 20.0         # m/s: desired closing velocity along LOS (V_c)
    v_c_min_pn: float = 5.0           # m/s: minimum V_c floor used in PN gain
    v_c_max: float = 35.0             # m/s: V_c ceiling to limit noise amplification
    alpha_vc_vis: float = 0.25        # optical V_c fusion weight (0..1) when ctx.target_now exists
    no_axial_brake: bool = False      # True (DnB): never brake axially when stabilized; stability- & range-aware speed control
    warmup_align_s: float = 0.25      # s: brief collision-cone alignment blend right after re-engaging pn_track (no_axial_brake)
    # ---- DnB stability- & range-aware speed regulation (active when no_axial_brake=True)
    dnb_vc_unstab: float = 10.0       # m/s: calm closing speed target while drone is still stabilizing
    dnb_vc_near: float = 21.5         # m/s: desired closing speed at short range (<= dnb_r_near_m) when stabilized
    dnb_vc_far: float = 25.0          # m/s: desired closing speed at far range (>= dnb_r_far_m) when stabilized
    dnb_r_near_m: float = 35.0        # m: close-range distance where extra sprinting saves negligible time
    dnb_r_far_m: float = 120.0        # m: far-range distance where higher cruise closing speed is worthwhile
    dnb_v_term_frac: float = 0.80     # fraction of drag terminal speed (leaves >=75% lateral tilt/thrust authority)
    dnb_a_ax_near: float = 17.0       # m/s^2: axial acceleration cap at short range when stabilized (scaled down when unstabilized)
    dnb_a_ax_far: float = 18.0        # m/s^2: axial acceleration cap at far range when stabilized
    dnb_unstab_brake_max: float = 8.0 # m/s^2: stabilizing speed bleed ONLY when severely unstabilized & overspeeding
    dnb_stab_los_dps: float = 6.0     # deg/s: LOS angular rate scale for stability score
    dnb_stab_center_deg: float = 9.0  # deg: bbox off-center angle scale for stability score
    dnb_stab_a_lat_mps2: float = 6.5  # m/s^2: lateral PN acceleration scale for stability score
    dnb_a_lat_h_max: float = 10.5     # m/s^2: horizontal lateral PN accel cap (prevents violent roll & FOV loss)
    dnb_a_lat_z_max: float = 8.0      # m/s^2: vertical lateral PN accel cap
    dnb_a_slew_mps3: float = 22.0     # m/s^3: slew-rate limit on lateral PN acceleration command
    dnb_yaw_rate_max_dps: float = 90.0  # deg/s: calm yaw rate cap during terminal PN tracking

    # ---- Camera lever-arm & vertical aim-point compensation (ENU / body FLU)
    # In ksisr_fixed_cam/model.sdf, cam_link sits at (+0.09, 0, 0) in base_link FLU.
    # At 66 deg nose-down pitch, cam_link hangs 8.2 cm below CG, creating upward parallax & spurious
    # upward LOS rate if uncompensated. aim_z_bias_m shifts the CG aim point slightly down into target core.
    cam_offset_body_m: tuple = (0.09, 0.0, 0.0)
    aim_z_bias_m: float = 0.0         # m: optional ENU Z aim bias (0.0 = pure physical cam_link->CG compensation)
    lever_arm_min_range_m: float = 1.5
    k_calib_samples: int = 7          # initial frames for robust median K = h * r calibration

    # ---- Kinematic limits (further clamped by ctx.prm)
    v_max: float = 40.0               # m/s: max 3D speed (<= prm.v_max_mps)
    a_max: float = 20.0               # m/s^2: max 3D accel (<= prm.a_max_mps2)
    vz_max: float = 12.0              # m/s: max vertical speed
    az_max: float = 16.0              # m/s^2: max vertical accel

    # ---- Yaw control (with integral term to remove ~3 deg FC static yaw bias on Gazebo)
    k_yaw: float = 2.0                # 1/s
    k_yaw_i: float = 0.25             # 1/s
    yaw_i_max_deg: float = 10.0       # deg

    # ---- Kalman Filter (Inertial LOS + log-height) with glint-adaptive noise
    kf_sigma_a_los: float = 0.6       # rad/s^2: LOS angular acceleration process noise
    kf_sigma_z_los: float = 0.025     # rad: baseline LOS measurement noise (~1.4 deg)
    kf_glint_gain: float = 0.15       # rad / bbox_frac: noise inflation proportional to bbox size
    kf_sigma_a_lnh: float = 2.5       # 1/s^2: process noise for ln(h)
    kf_sigma_z_lnh: float = 0.06      # measurement noise for ln(h)
    kf_gate_chi2_los: float = 13.82   # Chi-square 3 DOF (p ~ 0.997) outlier gate
    kf_max_pred_s: float = 0.15       # s: max open-loop KF prediction lead

    # ---- Active Center-Lock Coast (LOCKED_COAST) at close range
    lock_w_thresh: float = 0.12       # 12% frame width (~3.5-4.0 m) so PN corrects Z/Y down to close range
    lock_center_deg: float = 4.5      # deg: bbox center within +/-4.5 deg horizontally and vertically
    lock_hold_s: float = 0.05         # s: continuous confirmation (~2 frames) before locking
    close_lock_range_m: float = 3.2   # m: force LOCKED_COAST below this slant range to punch through CPA
    lock_coast_min_s: float = 0.45    # s: minimum coast duration to guarantee full punch-through past CPA
    lock_coast_max_s: float = 1.50    # s: maximum coast duration
    lock_coast_margin_s: float = 0.40 # s: extra punch-through margin past predicted CPA before braking

    # ---- Dropout handling & Blind Coast fallback
    lost_after_s: float = 0.10        # s: close-range dropout threshold -> BLIND_COAST
    far_lost_hold_s: float = 0.40     # s: far-range KF predict-only tolerance before dropping to hold
    blind_h_thresh: float = 0.20      # bbox height / H threshold for close-range BLIND_COAST
    blind_tgo_s: float = 0.50         # s: optical t_go threshold for close-range BLIND_COAST
    blind_range_m: float = 6.0        # m: slant range threshold for close-range BLIND_COAST
    coast_lead_s: float = 0.04        # s: lead acceleration compensation when ctx.target_now is None
    hit_range_m: float = 0.8          # m: reference proximity threshold (kept for config compatibility)
    finish_after_coast: bool = False  # False -> re-acquire and re-attack on miss instead of hovering

    # ---- Miss recovery & re-attack (reacquire)
    max_reattacks: int = 5            # max miss-recovery re-attack cycles before giving up (0 = hover after 1st miss)
    hold_to_reacquire_s: float = 0.80 # s: time in hold without target before escalating to active reacquire
    acquire_to_reacquire_s: float = 1.20  # s: time in initial acquire without target before active reacquire
    reacquire_dist_m: float = 18.0    # m: staging standoff distance behind estimated target for re-attack
    reacquire_kp_xy: float = 0.85     # 1/s: horizontal position gain toward moving staging point
    reacquire_kp_z: float = 1.20      # 1/s: vertical position gain toward moving staging point
    reacquire_v_corr_max: float = 22.0  # m/s: max horizontal correction speed relative to target
    reacquire_vz_max: float = 10.0    # m/s: max vertical correction speed
    reacquire_a_max: float = 18.0     # m/s^2: max acceleration during reacquire braking/repositioning
    reacquire_tau_v: float = 0.30     # s: velocity tracking time constant in reacquire
    reacquire_min_alt_m: float = 3.0  # m: minimum safe ENU altitude during reacquire
    reacquire_confirm_frames: int = 2 # consecutive consistent detections required to re-engage pn_track
    reacquire_confirm_window_s: float = 0.40  # s: max time span across re-acquisition confirmation frames
    reacquire_ray_step_deg: float = 15.0      # deg: max angular jump between consecutive confirmation rays
    reacquire_min_range_m: float = 4.0        # m: min range to re-engage when not actively closing
    reacquire_scan_after_s: float = 1.8       # s: time in reacquire without bbox before starting local yaw sweep
    reacquire_full_scan_after_s: float = 4.2  # s: time in reacquire without bbox before full 360-deg search rotation
    reacquire_full_scan_dps: float = 70.0     # deg/s: continuous 360-deg yaw search rate
    reacquire_scan_base_deg: float = 40.0     # deg: initial yaw sweep half-amplitude
    reacquire_scan_max_deg: float = 90.0      # deg: max local yaw sweep half-amplitude
    reacquire_scan_hz: float = 0.22           # Hz: sinusoidal local yaw sweep frequency
    reacquire_timeout_s: float = 30.0         # s: max continuous blind search duration before giving up -> done
    reattack_zem_dv_max: float = 5.0          # m/s: max ZEM velocity trim when prior disagrees on re-attack
    reattack_prior_mismatch_mps: float = 4.5  # m/s: perpendicular mismatch threshold to prefer ZEM over stale prior

    # ---- PlanTable rollout
    plan_period_s: float = 0.05       # 20 Hz (+ immediate replan on new detection)
    horizon_s: float = 1.5            # s
    dt_s: float = 0.05                # s: PlanTable integration step
    tau_a_decay: float = 0.40         # s: PN acceleration decay constant along rollout horizon
    tau_v_hold: float = 0.25          # s: velocity smoothing time constant in coast/hold


# =============================================================================
# 2. INERTIAL LOS (ENU) & BBOX LOG-SCALE KALMAN FILTER
# =============================================================================

class InertialLOSKalmanFilter:
    """
    Decoupled Kalman filter tracking:
      1) Inertial LOS unit vector u_enu and rate du_enu: x_los = [ux, uy, uz, dux, duy, duz]^T
      2) Log angular bbox height s = ln(h) and expansion rate ds = dh/h = Vc/r = 1/t_go: x_s = [s, ds]^T
    Uses size-adaptive measurement noise R_los(w, h) to suppress close-range bbox glint.
    """

    def __init__(self, cfg: PNInterceptConfig) -> None:
        self.cfg = cfg
        self.initialized = False
        self.t_last: float = 0.0
        self._gate_rejects: int = 0

        self.x_los = np.zeros(6, dtype=np.float64)
        self.P_los = np.eye(6, dtype=np.float64)
        self.H_los = np.hstack([np.eye(3), np.zeros((3, 3))])

        self.x_s = np.zeros(2, dtype=np.float64)
        self.P_s = np.eye(2, dtype=np.float64)
        self.H_s = np.array([[1.0, 0.0]], dtype=np.float64)
        self.R_s = np.array([[cfg.kf_sigma_z_lnh ** 2]], dtype=np.float64)

    def reset(self) -> None:
        self.initialized = False
        self._gate_rejects = 0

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
            [0.5 * dt3 * q * I,        dt2 * q * I],
        ])

    def update(self, u_meas: np.ndarray, h_meas: float, w_meas: float, t: float) -> bool:
        u_norm = float(np.linalg.norm(u_meas))
        if u_norm < 1e-6 or h_meas <= 1e-5:
            return False
        u_z = np.asarray(u_meas, dtype=np.float64) / u_norm
        s_z = math.log(h_meas)

        if not self.initialized:
            self.x_los[:3] = u_z
            self.x_los[3:] = 0.0
            self.P_los = np.diag([0.01, 0.01, 0.01, 0.3, 0.3, 0.3])
            self.x_s[:] = [s_z, 0.0]
            self.P_s = np.diag([0.05, 1.0])
            self.t_last = t
            self.initialized = True
            return True

        dt = t - self.t_last
        if dt <= 1e-4:
            return False
        if dt > 1.0:
            self.reset()
            return self.update(u_z, h_meas, w_meas, t)

        # ---- 1. Predict & update 3D LOS with bbox-size-adaptive measurement noise
        sigma_z = self.cfg.kf_sigma_z_los + self.cfg.kf_glint_gain * max(h_meas, w_meas)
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
                # Escape path: consecutive rejections mean the target maneuvered past the gate -> re-init
                self.reset()
                return self.update(u_z, h_meas, w_meas, t)
            return False
        self._gate_rejects = 0

        K_l = P_lp @ self.H_los.T @ S_l_inv
        x_lu = x_lp + K_l @ y_l
        I_KH = np.eye(6) - K_l @ self.H_los
        self.P_los = I_KH @ P_lp @ I_KH.T + K_l @ R_los_eff @ K_l.T

        # Re-project onto unit sphere S^2 and tangent plane (du _|_ u)
        u_hat = x_lu[:3]
        un = float(np.linalg.norm(u_hat))
        if un > 1e-6:
            u_hat = u_hat / un
        du_hat = x_lu[3:] - float(np.dot(x_lu[3:], u_hat)) * u_hat
        self.x_los[:3] = u_hat
        self.x_los[3:] = du_hat

        # ---- 2. Predict & Update log(h)
        F_s = self._F_block(dt, 1)
        Q_s = self._Q_block(dt, 1, self.cfg.kf_sigma_a_lnh)
        x_sp = F_s @ self.x_s
        P_sp = F_s @ self.P_s @ F_s.T + Q_s

        y_s = np.array([s_z - x_sp[0]], dtype=np.float64)
        S_s = P_sp[0, 0] + self.R_s[0, 0]
        K_s = (P_sp[:, 0:1]) / S_s
        self.x_s = x_sp + (K_s @ y_s).ravel()
        I_KH_s = np.eye(2) - K_s @ self.H_s
        self.P_s = I_KH_s @ P_sp @ I_KH_s.T + K_s @ self.R_s @ K_s.T

        self.t_last = t
        return True

    def predict_at(self, t_query: float):
        """Latency-compensated prediction to t_query -> (u_hat, du_hat, h_hat, lnh_rate)."""
        dt = float(np.clip(t_query - self.t_last, 0.0, self.cfg.kf_max_pred_s))
        u_p = self.x_los[:3] + self.x_los[3:] * dt
        un = float(np.linalg.norm(u_p))
        u_hat = u_p / un if un > 1e-6 else self.x_los[:3].copy()
        du_hat = self.x_los[3:] - float(np.dot(self.x_los[3:], u_hat)) * u_hat

        s_p = self.x_s[0] + self.x_s[1] * dt
        h_hat = math.exp(float(np.clip(s_p, -9.0, 2.0)))
        lnh_rate = float(self.x_s[1])
        return u_hat, du_hat, h_hat, lnh_rate


# =============================================================================
# 3. PN INTERCEPT + CENTER-LOCK COAST BEHAVIOR (LASTPHASE)
# =============================================================================

class PNIntercept(LastPhase):
    implemented = True

    def __init__(self, cfg: Optional[PNInterceptConfig] = None) -> None:
        self.cfg = cfg or PNInterceptConfig()
        self.plan_period_s = self.cfg.plan_period_s
        self.kf = InertialLOSKalmanFilter(self.cfg)

        self.K: Optional[float] = None          # h * r_slant (m) calibrated from median of early frames
        self._k_samples: List[float] = []
        self.t_bbox: Optional[float] = None
        self.h = math.nan                       # normalized bbox height (h / H)
        self.w = math.nan                       # normalized bbox width (w / W)
        self.r_slant = math.nan                 # estimated 3D slant range (m)
        self.rho = math.nan                     # estimated horizontal range (m)
        self.t_go = math.nan                    # optical time-to-go (s)
        self.v_c = 0.0                          # closing speed (m/s)
        self.los_rate_dps = 0.0                 # LOS angular rate (deg/s)
        self.a_pn_mag = 0.0                     # PN acceleration magnitude (m/s^2)
        self.stability = 0.0                    # stability score in [0, 1] (DnB speed regulation)
        self.vc_des_cmd = self.cfg.v_close_des  # active desired closing speed (m/s)

        self.u_last = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.a_cmd_last = np.zeros(3, dtype=np.float64)
        self._a_pn_filt = np.zeros(3, dtype=np.float64)
        self._last_pn_plan_t: Optional[float] = None
        self.yaw_goal: Optional[float] = None
        self.yaw_i = 0.0
        self.ax = self.ay = math.nan            # bbox center angular offset (rad)

        # States: acquire | pn_track | locked_coast | blind_coast | hold | reacquire | done
        self.mode = "acquire"
        self._done = False
        self._t_lock_cond: Optional[float] = None   # timestamp when center-lock condition began
        self._close_force_count: int = 0            # consecutive close-force frames (guards against 1-frame bbox glitch)
        self._coast_start_t: Optional[float] = None
        self._coast_dur_s: float = self.cfg.lock_coast_min_s
        self._coast_v_ref = np.zeros(3, dtype=np.float64)
        self._coast_yaw_hold = 0.0

        # Miss recovery & re-attack state
        self.n_misses: int = 0
        self.n_reengages: int = 0
        self.n_attempts: int = 1
        self._hold_start_t: Optional[float] = None
        self._reacquire_start_t: Optional[float] = None
        self._reacquire_buf: Deque[Tuple[float, np.ndarray, float, float, float, float, float]] = deque(maxlen=8)
        self._reacquire_yaw_base: Optional[float] = None
        self._reacquire_sight_t: Optional[float] = None
        self._reacquire_sight_yaw: Optional[float] = None
        self._reacquire_turn_dir: float = 0.0
        self._last_tgt_vis_t: Optional[float] = None
        self._last_tgt_vis_p: Optional[np.ndarray] = None
        self._last_tgt_prior_p: Optional[np.ndarray] = None
        self._last_tgt_v = np.zeros(3, dtype=np.float64)
        self._vis_tgt_vel: Optional[np.ndarray] = None
        self._t_pn_enter: Optional[float] = None

        self.v_cmd = np.zeros(3, dtype=np.float64)
        self.v_base = np.zeros(2, dtype=np.float64)
        self._notes: List[str] = []

    # ---------------------------------------------------------------- LastPhase interface
    def start(self, ctx: BehaviorContext) -> None:
        c = self.cfg
        self._notes.append(
            f"t = {ctx.t_now_s:.2f} s: PNIntercept start "
            f"(N={c.n_pn:.1f}, Vc_des={c.v_close_des:.1f} m/s, "
            f"lock_w>={c.lock_w_thresh*100:.0f}%, |ax,ay|<={c.lock_center_deg:.1f} deg)"
        )

    def done(self, ctx: BehaviorContext) -> bool:
        return self._done

    def status(self) -> dict:
        f = lambda x, k=4: None if x is None or not math.isfinite(x) else round(float(x), k)  # noqa: E731
        return dict(
            mode=self.mode,
            locked=(self.mode == "locked_coast"),
            reacquiring=(self.mode == "reacquire"),
            n_misses=self.n_misses,
            n_reengages=self.n_reengages,
            n_attempts=self.n_attempts,
            w_meas=f(self.w),
            h_meas=f(self.h),
            rho_m=f(self.rho, 2),
            r_slant_m=f(self.r_slant, 2),
            K=self.K,
            v_c_mps=f(self.v_c, 2),
            vc_des_mps=f(self.vc_des_cmd, 2),
            stability=f(self.stability, 2),
            t_go_s=f(self.t_go, 2),
            los_rate_dps=f(self.los_rate_dps, 2),
            a_pn_mps2=f(self.a_pn_mag, 2),
            v_target_enu=[round(float(x), 2) for x in self.v_base],
            v_cmd_enu=[round(float(x), 2) for x in self.v_cmd],
        )

    def pop_notes(self) -> List[str]:
        n, self._notes = self._notes, []
        return n

    # ---------------------------------------------------------------- main planner
    def plan(self, ctx: BehaviorContext) -> Optional[PlanTable]:
        st = ctx.states.latest() if ctx.states is not None else None
        if st is None:
            return None

        c, prm = self.cfg, ctx.prm
        tgt = ctx.target_now
        v_tgt_3d = (np.asarray(tgt.v_enu[:3], float) if tgt is not None else np.asarray(st.v_enu[:3], float)).copy()
        self.v_base = v_tgt_3d[:2].copy()

        # Initial PlanTable state smoothly anchored to the previous pn_intercept plan.
        # Prefer ctx.drone.yaw_rad over st.yaw_rad because atan2(R[1,0], R[0,0]) couples with
        # high pitch/roll during aggressive maneuvers and can fight the yaw controller.
        p0 = np.asarray(st.p_enu, float) + np.asarray(st.v_enu, float) * max(ctx.t_now_s - st.t_s, 0.0)
        v0 = np.asarray(st.v_enu, float)
        yaw0 = float(ctx.drone.yaw_rad) if (ctx.drone is not None and math.isfinite(ctx.drone.yaw_rad)) else float(st.yaw_rad)

        pl = ctx.follow_plan
        if pl is not None and pl.planner == "pn_intercept" and pl.t_s[0] <= ctx.t_now_s <= pl.t_s[-1]:
            pr, vr, yr = pl.at(ctx.t_now_s)
            if (np.linalg.norm(pr - p0) < 4.0 and
                    np.linalg.norm(vr - v0) < 3.0 and
                    abs(float(wrap_pi(yr - yaw0))) < 0.35):
                p0, v0, yaw0 = pr, vr, float(yr)

        # In locked_coast ignore detections to stay immune to close-range bbox glint.
        # In reacquire validate detections through confirmation buffer before re-engaging pn_track.
        if self.mode == "reacquire":
            for d in ctx.detections:
                if self.mode == "reacquire":
                    self._try_reacquire_confirm(ctx, d, p0, v0, v_tgt_3d)
                else:
                    self._measure(ctx, d)
        elif self.mode != "locked_coast":
            for d in ctx.detections:
                self._measure(ctx, d)

        n = int(round(c.horizon_s / c.dt_s)) + 1
        ts = ctx.t_now_s + c.dt_s * np.arange(n)

        dt_lost = (ctx.t_now_s - self.t_bbox) if self.t_bbox is not None else math.inf
        fresh = (self.t_bbox is not None and dt_lost <= c.lost_after_s and self.kf.initialized)
        max_frac = max(
            self.w if math.isfinite(self.w) else 0.0,
            self.h if math.isfinite(self.h) else 0.0,
        )
        is_terminal_close = (
            (math.isfinite(self.w) and self.w >= c.lock_w_thresh) or
            (math.isfinite(self.h) and self.h >= c.blind_h_thresh) or
            (math.isfinite(self.t_go) and self.t_go <= c.blind_tgo_s and max_frac >= 0.06) or
            (math.isfinite(self.r_slant) and self.r_slant <= c.blind_range_m and max_frac >= 0.08)
        )

        # ---- 1. Update finite state machine (FSM)
        if self.mode == "reacquire":
            elapsed_req = ctx.t_now_s - (self._reacquire_start_t if self._reacquire_start_t is not None else ctx.t_now_s)
            if elapsed_req >= c.reacquire_timeout_s:
                self.mode = "done"
                self._done = True
                self._notes.append(
                    f"t = {ctx.t_now_s:.2f} s: PNIntercept REACQUIRE timeout ({elapsed_req:.1f} s) -> DONE"
                )

        elif self.mode == "locked_coast":
            # Hold locked collision velocity vector until full punch-through past CPA
            elapsed = ctx.t_now_s - (self._coast_start_t or ctx.t_now_s)
            if elapsed >= self._coast_dur_s:
                if c.finish_after_coast or self.n_misses >= c.max_reattacks:
                    self.mode = "done"
                    self._done = True
                    self._notes.append(
                        f"t = {ctx.t_now_s:.2f} s: PNIntercept LOCKED_COAST complete ({elapsed:.2f} s) -> DONE"
                    )
                else:
                    self._enter_reacquire(ctx, p0, yaw0, f"LOCKED_COAST miss ({elapsed:.2f} s)", count_miss=True)

        elif fresh:
            if self.mode == "blind_coast":
                self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept re-acquired target -> pn_track")
            if self.mode != "pn_track":
                self._t_pn_enter = ctx.t_now_s
            self.mode = "pn_track"
            self._coast_start_t = None
            self._hold_start_t = None

            # Trigger LOCKED_COAST at close range: scale-invariant via calibrated r_slant so wide-wingspan UAVs
            # (2.5–16 m span) stay in closed-loop PNG until genuinely close instead of locking at 20–30 m.
            # Also require real apparent angular size (or short optical t_go) before force-locking so a
            # mis-calibrated K (when visual bias / target turn shifts r_prior) never triggers premature coasting
            # while the target is still small and off-center.
            pn_age = (ctx.t_now_s - self._t_pn_enter) if self._t_pn_enter is not None else math.inf
            can_lock = (pn_age >= 0.10)
            center_lim = math.radians(c.lock_center_deg)
            apparent_close = (max_frac >= c.lock_w_thresh) or (math.isfinite(self.t_go) and self.t_go <= 0.30)
            angles_reasonable = (
                (max_frac >= 0.25)
                or (
                    math.isfinite(self.ax) and math.isfinite(self.ay)
                    and abs(self.ax) <= 2.0 * center_lim and abs(self.ay) <= 2.0 * center_lim
                )
            )
            close_force = (
                can_lock
                and math.isfinite(self.r_slant) and self.r_slant <= c.close_lock_range_m
                and apparent_close and angles_reasonable
            )
            range_allows_w_lock = (
                (not math.isfinite(self.r_slant))
                or (self.r_slant <= 8.0)
                or (math.isfinite(self.w) and self.w >= 0.50)
            )
            cond_ok = close_force or (
                can_lock and
                range_allows_w_lock and
                math.isfinite(self.w) and self.w >= c.lock_w_thresh and
                math.isfinite(self.ax) and math.isfinite(self.ay) and
                abs(self.ax) <= center_lim and abs(self.ay) <= center_lim
            )
            if close_force:
                self._close_force_count += 1
            else:
                self._close_force_count = 0
            if cond_ok:
                if close_force and self._close_force_count >= 2:
                    self._enter_locked_coast(ctx, p0, v0, yaw0, v_tgt_3d, prm)
                else:
                    if self._t_lock_cond is None:
                        self._t_lock_cond = ctx.t_now_s
                    if (ctx.t_now_s - self._t_lock_cond) >= c.lock_hold_s:
                        self._enter_locked_coast(ctx, p0, v0, yaw0, v_tgt_3d, prm)
            else:
                self._t_lock_cond = None

        else:
            self._t_lock_cond = None
            self._close_force_count = 0
            if self.mode == "pn_track":
                if is_terminal_close:
                    self.mode = "blind_coast"
                    self._coast_start_t = ctx.t_now_s
                    vc_est = max(0.5 * (max(self.v_c, 0.0) + c.v_close_des), 5.0)
                    self._coast_dur_s = self._compute_coast_duration(self.r_slant, vc_est)
                    self._coast_v_ref = self._clamp_velocity(v0 + self.a_cmd_last * c.coast_lead_s, prm)
                    self._coast_yaw_hold = yaw0
                    self._notes.append(
                        f"t = {ctx.t_now_s:.2f} s: PNIntercept -> BLIND_COAST "
                        f"(w={self.w*100:.1f}%, r={self.r_slant:.1f} m, dur={self._coast_dur_s:.2f} s)"
                    )
                elif dt_lost <= c.far_lost_hold_s and self.kf.initialized:
                    # Brief far-range detection gap: keep pn_track using open-loop KF prediction
                    pass
                else:
                    self.mode = "hold"
                    self._hold_start_t = ctx.t_now_s
                    self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept bbox lost far ({dt_lost:.2f} s) -> hold")
            elif self.mode == "blind_coast":
                elapsed = ctx.t_now_s - (self._coast_start_t or ctx.t_now_s)
                if elapsed >= self._coast_dur_s:
                    if c.finish_after_coast or self.n_misses >= c.max_reattacks:
                        self.mode = "done"
                        self._done = True
                        self._notes.append(f"t = {ctx.t_now_s:.2f} s: PNIntercept BLIND_COAST complete ({elapsed:.2f} s) -> DONE")
                    else:
                        self._enter_reacquire(ctx, p0, yaw0, f"BLIND_COAST miss ({elapsed:.2f} s)", count_miss=True)
            elif self.mode == "hold":
                if self._hold_start_t is None:
                    self._hold_start_t = ctx.t_now_s
                if (not c.finish_after_coast and self.n_misses < c.max_reattacks
                        and (ctx.t_now_s - self._hold_start_t) >= c.hold_to_reacquire_s):
                    self._enter_reacquire(ctx, p0, yaw0, f"target lost in hold ({dt_lost:.2f} s)", count_miss=False)
            elif self.t_bbox is None:
                self.mode = "acquire"
                if (not c.finish_after_coast and self.n_misses < c.max_reattacks
                        and (ctx.t_now_s - ctx.t_breakpoint_s) >= c.acquire_to_reacquire_s):
                    self._enter_reacquire(ctx, p0, yaw0, "no target in FOV on initial acquire", count_miss=False)

        # ---- 2. Generate PlanTable for the active mode
        if self.mode == "pn_track":
            p, v, a, yaw = self._plan_pn_track(ctx, p0, v0, yaw0, v_tgt_3d, ts, n, prm)
        elif self.mode in ("locked_coast", "blind_coast"):
            p, v, a, yaw = self._plan_vel_hold(p0, v0, yaw0, self._coast_v_ref, self._coast_yaw_hold, ts, n, prm)
        elif self.mode == "reacquire":
            p, v, a, yaw = self._plan_reacquire(ctx, p0, v0, yaw0, v_tgt_3d, ts, n, prm)
        else:
            # acquire / hold / done: hold safe baseline velocity and yaw
            if c.no_axial_brake and self.mode == "acquire":
                v_hold = v0.copy()
                yaw_aim = yaw0
                if tgt is not None and np.all(np.isfinite(tgt.p_enu[:3])):
                    rel3 = np.asarray(tgt.p_enu[:3], float) - p0
                    r3 = float(np.linalg.norm(rel3))
                    if r3 > 2.0:
                        u_tgt = rel3 / r3
                        yaw_aim = math.atan2(float(rel3[1]), float(rel3[0]))
                        # Align velocity gently toward target without braking away aligned momentum
                        lim_d = effective_limits(prm)
                        v_top = float(lim_d["v_top_mps"])
                        v_term = float(lim_d["v_term_mps"])
                        v_safe = min(v_top, c.dnb_v_term_frac * v_term) if math.isfinite(v_term) else v_top
                        v_cap = min(c.v_max, float(prm.v_max_mps), v_safe)
                        vc_cur = float(np.dot(v0 - v_tgt_3d, u_tgt))
                        vc_acq = float(np.clip(vc_cur, c.dnb_vc_unstab, c.dnb_vc_near))
                        v_hold = self._clamp_velocity(v_tgt_3d + vc_acq * u_tgt, prm)
                        vn = float(np.linalg.norm(v_hold))
                        if vn > v_cap and vn > 1e-9:
                            v_hold = v_hold * (v_cap / vn)
                p, v, a, yaw = self._plan_vel_hold(p0, v0, yaw0, v_hold, yaw_aim, ts, n, prm)
            else:
                v_hold = np.array([v_tgt_3d[0], v_tgt_3d[1], 0.0], dtype=np.float64)
                p, v, a, yaw = self._plan_vel_hold(p0, v0, yaw0, v_hold, yaw0, ts, n, prm)

        self.v_cmd = v[min(2, n - 1)].copy()
        return PlanTable(
            t_s=ts, p_enu=p, v_enu=v, a_enu=a, yaw_rad=yaw,
            phase=np.full(n, PHASE_FOLLOW),
            t_ref_s=ctx.t_now_s,
            planner="pn_intercept",
            info=dict(status="ok", mode=self.mode, n_misses=self.n_misses, n_attempts=self.n_attempts),
        )

    # ---------------------------------------------------------------- center-lock coast entry
    def _enter_locked_coast(self, ctx: BehaviorContext, p0: np.ndarray, v0: np.ndarray,
                            yaw0: float, v_tgt_3d: np.ndarray, prm) -> None:
        c = self.cfg
        u_hat, du_hat, h_hat, lnh_rate = self.kf.predict_at(ctx.t_now_s)
        self.u_last = u_hat
        r_est = (self.K / max(h_hat, 1e-4)) if self.K is not None else self.r_slant
        self.r_slant = r_est
        self._record_visual_anchor(ctx, p0, u_hat, r_est, v_tgt_3d)

        # Collision velocity vector along inertial LOS u_hat:
        # For a constant-velocity target v_tgt_3d, v_lock = v_tgt_3d + v_c_lock * u_hat
        # drives (p_t - p_d) -> 0 along u_hat without further bbox feedback.
        v_c_lock = max(self.v_c, c.v_close_des)
        if c.no_axial_brake:
            # Preserve full closing momentum with pure optical ZEM lateral trim (no braking, immune to stale priors)
            dv_zem = np.zeros(3, dtype=np.float64)
            if math.isfinite(r_est) and r_est > 0.2:
                dv_raw = r_est * du_hat
                dvn = float(np.linalg.norm(dv_raw))
                if dvn > c.reattack_zem_dv_max and dvn > 1e-9:
                    dv_raw = dv_raw * (c.reattack_zem_dv_max / dvn)
                dv_zem = dv_raw
            v_lock_raw = v0 + dv_zem
        elif ctx.target_now is not None:
            v_lock_raw = v_tgt_3d + v_c_lock * u_hat
            # On re-attacks, guard against stale open-loop target velocity priors by comparing
            # against the visual Zero-Effort-Miss inertial velocity v0 + r_est * du_hat.
            if self.n_misses > 0 and math.isfinite(r_est) and r_est > 0.2:
                dv_zem = r_est * du_hat
                dvn = float(np.linalg.norm(dv_zem))
                if dvn > c.reattack_zem_dv_max and dvn > 1e-9:
                    dv_zem = dv_zem * (c.reattack_zem_dv_max / dvn)
                v_zem = v0 + dv_zem
                dv_diff = v_lock_raw - v_zem
                dv_perp = dv_diff - float(np.dot(dv_diff, u_hat)) * u_hat
                if float(np.linalg.norm(dv_perp)) > c.reattack_prior_mismatch_mps:
                    v_lock_raw = v_zem
        else:
            v_lock_raw = v0 + self.a_cmd_last * c.coast_lead_s

        self._coast_v_ref = self._clamp_velocity(v_lock_raw, prm)
        # Use conservative average closing speed (accounting for FC accel ramp) so coast never cuts off before CPA
        if ctx.target_now is not None:
            vc_now = float(np.dot(v0 - v_tgt_3d, u_hat))
            vc_target = float(np.dot(self._coast_v_ref - v_tgt_3d, u_hat))
            vc_actual = max(0.5 * (max(vc_now, 0.0) + max(vc_target, 0.0)), 5.0)
        else:
            vc_actual = max(0.5 * (max(self.v_c, 0.0) + v_c_lock), 5.0)
        self._coast_dur_s = self._compute_coast_duration(r_est, vc_actual)
        self._coast_yaw_hold = yaw0
        self._coast_start_t = ctx.t_now_s
        self.mode = "locked_coast"

        self._notes.append(
            f"t = {ctx.t_now_s:.2f} s: PNIntercept LOCKED "
            f"(w={self.w*100:.1f}%, ax={math.degrees(self.ax):.1f} deg, ay={math.degrees(self.ay):.1f} deg, "
            f"r={r_est:.1f} m, dur={self._coast_dur_s:.2f} s)"
        )

    def _compute_coast_duration(self, r_est: float, vc: float) -> float:
        c = self.cfg
        if math.isfinite(r_est) and r_est > 0.0 and vc > 1.0:
            dur = (r_est / vc) + c.lock_coast_margin_s
        else:
            dur = c.lock_coast_min_s
        return float(np.clip(dur, c.lock_coast_min_s, c.lock_coast_max_s))

    # ---------------------------------------------------------------- miss recovery & re-acquisition
    def _record_visual_anchor(self, ctx: BehaviorContext, p0: np.ndarray, u_hat: np.ndarray,
                              r_est: float, v_tgt_3d: np.ndarray) -> None:
        if not (math.isfinite(r_est) and 0.5 <= r_est <= 250.0):
            return
        self._last_tgt_vis_t = ctx.t_now_s
        self._last_tgt_vis_p = np.asarray(p0, dtype=np.float64) + float(r_est) * np.asarray(u_hat, dtype=np.float64)
        if ctx.target_now is not None and np.all(np.isfinite(ctx.target_now.p_enu[:3])):
            dt_prior = max(ctx.t_now_s - float(ctx.target_now.t_s), 0.0)
            v_p = np.asarray(v_tgt_3d[:3], dtype=np.float64)
            self._last_tgt_prior_p = np.asarray(ctx.target_now.p_enu[:3], dtype=np.float64) + v_p * dt_prior
            self._last_tgt_v = v_p.copy()
        elif self._vis_tgt_vel is not None:
            self._last_tgt_v = self._vis_tgt_vel.copy()

    def _enter_reacquire(self, ctx: BehaviorContext, p0: np.ndarray, yaw0: float,
                         reason: str, count_miss: bool = True) -> None:
        if count_miss:
            self.n_misses += 1
        self.mode = "reacquire"
        self._reacquire_start_t = ctx.t_now_s
        self._reacquire_buf.clear()
        self._reacquire_yaw_base = yaw0
        self._reacquire_sight_t = None
        self._reacquire_sight_yaw = None
        self._reacquire_turn_dir = 0.0
        self.kf.reset()
        self._t_lock_cond = None
        self._close_force_count = 0
        self._coast_start_t = None
        self._hold_start_t = None
        self._t_pn_enter = None
        self._a_pn_filt[:] = 0.0
        self._last_pn_plan_t = None
        self.stability = 0.0
        self.t_bbox = None
        self.w = math.nan
        self.h = math.nan
        self.ax = math.nan
        self.ay = math.nan
        self.r_slant = math.nan
        self.rho = math.nan
        self.t_go = math.nan
        self.yaw_i = 0.0
        self._notes.append(
            f"t = {ctx.t_now_s:.2f} s: PNIntercept {reason} -> REACQUIRE "
            f"(misses={self.n_misses}/{self.cfg.max_reattacks})"
        )

    def _estimate_target_reacquire(self, ctx: BehaviorContext, p0: np.ndarray,
                                   v_tgt_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        tgt = ctx.target_now
        if tgt is not None and np.all(np.isfinite(tgt.p_enu[:3])):
            v_est = np.asarray(tgt.v_enu[:3], dtype=np.float64) if np.all(np.isfinite(tgt.v_enu[:3])) else self._last_tgt_v.copy()
            dt_prior = max(ctx.t_now_s - float(tgt.t_s), 0.0)
            p_prior = np.asarray(tgt.p_enu[:3], dtype=np.float64) + v_est * dt_prior
            if (self._last_tgt_vis_p is not None and self._last_tgt_prior_p is not None
                    and self._last_tgt_vis_t is not None):
                dt_vis = max(ctx.t_now_s - self._last_tgt_vis_t, 0.0)
                delta = self._last_tgt_vis_p - self._last_tgt_prior_p
                # Anchor post-miss estimate to exact last visual 3D target position, decaying gently over 15 s
                p_est = p_prior + delta * math.exp(-dt_vis / 15.0)
            else:
                p_est = p_prior.copy()
            return p_est, v_est

        v_est = self._vis_tgt_vel.copy() if self._vis_tgt_vel is not None else self._last_tgt_v.copy()
        if self._last_tgt_vis_p is not None and self._last_tgt_vis_t is not None:
            dt_vis = max(ctx.t_now_s - self._last_tgt_vis_t, 0.0)
            p_est = self._last_tgt_vis_p + v_est * dt_vis
            return p_est, v_est

        # Last-resort fallback: place estimated target slightly ahead along last LOS
        p_est = np.asarray(p0, dtype=np.float64) + 15.0 * self.u_last
        return p_est, v_tgt_3d.copy()

    def _try_reacquire_confirm(self, ctx: BehaviorContext, d: dict, p0: np.ndarray,
                               v0: np.ndarray, v_tgt_3d: np.ndarray) -> bool:
        c = self.cfg
        meas = self._extract_measurement(ctx, d, calibrate_k=(self.K is None))
        if meas is None:
            return False
        t, st, ray_cg, h, w, ax, ay, r_prior, r_est = meas

        # Reject full-frame terrain false positives during search
        if w > 0.70 and h > 0.70 and r_prior > 15.0:
            return False

        # Avoid immediate re-lock when still passing right next to target while opening away
        vc_kin = float(np.dot(v0 - v_tgt_3d, ray_cg)) if ctx.target_now is not None else 0.0
        if math.isfinite(r_est) and r_est < c.reacquire_min_range_m and vc_kin < 2.0:
            return False

        # Immediately steer reacquire yaw toward any valid sighting (cancelling search sweep)
        sight_yaw = math.atan2(float(ray_cg[1]), float(ray_cg[0]))
        self._reacquire_yaw_base = sight_yaw
        self._reacquire_sight_t = t
        self._reacquire_sight_yaw = sight_yaw
        self._reacquire_turn_dir = 0.0
        if self._reacquire_start_t is not None:
            # Pause search-sweep timer while actively centering a sighted target
            self._reacquire_start_t = max(self._reacquire_start_t, t - 0.5 * c.reacquire_scan_after_s)

        while self._reacquire_buf and (t - self._reacquire_buf[0][0]) > c.reacquire_confirm_window_s:
            self._reacquire_buf.popleft()
        if self._reacquire_buf:
            prev = self._reacquire_buf[-1]
            if t <= prev[0] + 1e-4:
                return False
            step_deg = math.degrees(math.acos(float(np.clip(np.dot(ray_cg, prev[1]), -1.0, 1.0))))
            if step_deg > c.reacquire_ray_step_deg:
                self._reacquire_buf.clear()
        self._reacquire_buf.append((t, ray_cg, h, w, ax, ay, r_est))
        if len(self._reacquire_buf) < max(1, c.reacquire_confirm_frames):
            return False

        # Confirmed! Replay confirmation frames into KF so LOS and LOS rate are warm immediately
        self.kf.reset()
        accepted_any = False
        for s_t, s_ray, s_h, s_w, s_ax, s_ay, s_r in self._reacquire_buf:
            if self.kf.update(s_ray, s_h, s_w, s_t):
                self.h = s_h
                self.w = s_w
                self.ax = s_ax
                self.ay = s_ay
                self.t_bbox = s_t
                self.r_slant = s_r
                accepted_any = True
        self._reacquire_buf.clear()
        if not accepted_any:
            return False

        self.mode = "pn_track"
        self._t_pn_enter = ctx.t_now_s
        self._reacquire_start_t = None
        self._reacquire_turn_dir = 0.0
        self._t_lock_cond = None
        self._coast_start_t = None
        self._hold_start_t = None
        self.n_reengages += 1
        self.n_attempts += 1
        self.yaw_goal = float(st.yaw_rad) - self.ax - self.yaw_i
        self._notes.append(
            f"t = {ctx.t_now_s:.2f} s: PNIntercept RE-ACQUIRED target "
            f"(attempt #{self.n_attempts}, r≈{self.r_slant:.1f} m) -> pn_track"
        )
        return True

    def _plan_reacquire(self, ctx: BehaviorContext, p0: np.ndarray, v0: np.ndarray,
                        yaw0: float, v_tgt_3d: np.ndarray, ts: np.ndarray, n: int, prm):
        c = self.cfg
        p_t0, v_t = self._estimate_target_reacquire(ctx, p0, v_tgt_3d)

        # Target horizontal flight direction (fallback to last LOS or current yaw if target is nearly stationary)
        vh_t = math.hypot(float(v_t[0]), float(v_t[1]))
        if vh_t >= 2.0:
            e_t = np.array([float(v_t[0]) / vh_t, float(v_t[1]) / vh_t, 0.0], dtype=np.float64)
        else:
            uh = math.hypot(float(self.u_last[0]), float(self.u_last[1]))
            if uh > 1e-4:
                e_t = np.array([float(self.u_last[0]) / uh, float(self.u_last[1]) / uh, 0.0], dtype=np.float64)
            else:
                e_t = np.array([math.cos(yaw0), math.sin(yaw0), 0.0], dtype=np.float64)

        # Stage behind estimated target at an elevation matching camera tilt so target sits centered in FOV
        d_back = c.reacquire_dist_m
        h_off = (d_back * math.tan(math.radians(float(prm.cam_tilt_deg)))) if bool(getattr(prm, "cam_gimbal", False)) else 0.0
        h_max = max(abs(float(prm.offset_h_m)), 15.0)
        h_off = float(np.clip(h_off, -10.0, h_max))
        offset_stage = -d_back * e_t + np.array([0.0, 0.0, h_off], dtype=np.float64)

        a_lim = min(c.reacquire_a_max, c.a_max, float(prm.a_max_mps2))
        az_lim = min(c.az_max, float(prm.az_up_max_mps2), float(prm.az_dn_max_mps2))
        az_lim = max(az_lim, 4.0)

        elapsed_req = ctx.t_now_s - (self._reacquire_start_t if self._reacquire_start_t is not None else ctx.t_now_s)
        full_scan = (elapsed_req >= c.reacquire_full_scan_after_s)

        p = np.zeros((n, 3), dtype=np.float64)
        v = np.zeros((n, 3), dtype=np.float64)
        a = np.zeros((n, 3), dtype=np.float64)
        p[0] = p0
        v[0] = v0
        for i in range(n - 1):
            tau = i * c.dt_s
            p_stage_i = p_t0 + v_t * tau + offset_stage
            p_stage_i[2] = max(float(p_stage_i[2]), c.reacquire_min_alt_m)
            e_pos = p_stage_i - p[i]

            vx_c = c.reacquire_kp_xy * float(e_pos[0])
            vy_c = c.reacquire_kp_xy * float(e_pos[1])
            vh_c = math.hypot(vx_c, vy_c)
            if vh_c > c.reacquire_v_corr_max and vh_c > 1e-9:
                sc = c.reacquire_v_corr_max / vh_c
                vx_c *= sc
                vy_c *= sc
            vz_c = float(np.clip(c.reacquire_kp_z * float(e_pos[2]), -c.reacquire_vz_max, c.reacquire_vz_max))
            v_des = self._clamp_velocity(v_t + np.array([vx_c, vy_c, vz_c], dtype=np.float64), prm)

            a_step = (v_des - v[i]) / max(c.reacquire_tau_v, c.dt_s)
            a_step[2] = float(np.clip(a_step[2], -az_lim, az_lim))
            an = float(np.linalg.norm(a_step))
            if an > a_lim and an > 1e-9:
                a_step *= a_lim / an
            v_next = self._clamp_velocity(v[i] + a_step * c.dt_s, prm)
            a[i] = (v_next - v[i]) / c.dt_s
            v[i + 1] = v_next
            p[i + 1] = p[i] + 0.5 * (v[i] + v_next) * c.dt_s
        a[-1] = 0.5 * a[-2]

        # Aim camera directly at any fresh visual sighting, otherwise at estimated target position
        rel = p_t0 - p0
        r_h = math.hypot(float(rel[0]), float(rel[1]))
        if (self._reacquire_sight_t is not None and self._reacquire_sight_yaw is not None
                and (ctx.t_now_s - self._reacquire_sight_t) <= 0.35):
            yaw_to_tgt = self._reacquire_sight_yaw
        elif r_h >= 3.0:
            yaw_to_tgt = math.atan2(float(rel[1]), float(rel[0]))
            self._reacquire_yaw_base = yaw_to_tgt
        elif self._reacquire_yaw_base is not None:
            yaw_to_tgt = self._reacquire_yaw_base
        else:
            yaw_to_tgt = math.atan2(float(e_t[1]), float(e_t[0]))

        lim = math.radians(float(prm.yaw_rate_max_dps))
        tau_arr = ts - ts[0]
        if full_scan:
            # Continuous 360-deg search rotation so even a target that turned sharply off the prior is found
            rate = min(math.radians(c.reacquire_full_scan_dps), lim)
            scan_dir = self._reacquire_turn_dir if self._reacquire_turn_dir != 0.0 else 1.0
            yaw = np.asarray(wrap_pi(yaw0 + scan_dir * rate * tau_arr), dtype=np.float64)
        else:
            yaw_goal = yaw_to_tgt
            if elapsed_req >= c.reacquire_scan_after_s:
                t_scan = elapsed_req - c.reacquire_scan_after_s
                amp_deg = min(c.reacquire_scan_max_deg, c.reacquire_scan_base_deg + 18.0 * t_scan)
                yaw_goal = float(wrap_pi(yaw_to_tgt + math.radians(amp_deg) * math.sin(2.0 * math.pi * c.reacquire_scan_hz * t_scan)))

            # Lock 180-deg turn sign when target is directly behind so wrap_pi cannot chatter +/-pi
            dyaw = float(wrap_pi(yaw_goal - yaw0))
            if abs(dyaw) > math.radians(150.0):
                if self._reacquire_turn_dir == 0.0:
                    self._reacquire_turn_dir = 1.0 if dyaw >= 0.0 else -1.0
                dyaw = abs(dyaw) * self._reacquire_turn_dir
            elif abs(dyaw) < math.radians(90.0):
                self._reacquire_turn_dir = 0.0

            yaw = np.asarray(wrap_pi(yaw0 + np.clip(dyaw * (1.0 - np.exp(-c.k_yaw * tau_arr)), -lim * tau_arr, lim * tau_arr)),
                             dtype=np.float64)
        return p, v, a, yaw

    # ---------------------------------------------------------------- 3D PN guidance law
    def _plan_pn_track(self, ctx: BehaviorContext, p0: np.ndarray, v0: np.ndarray,
                       yaw0: float, v_tgt_3d: np.ndarray, ts: np.ndarray, n: int, prm):
        c = self.cfg
        u_hat, du_hat, h_hat, lnh_rate = self.kf.predict_at(ctx.t_now_s)
        self.u_last = u_hat

        # Update slant range & optical t_go estimates
        r_est = (self.K / max(h_hat, 1e-4)) if self.K is not None else 30.0
        nh = math.hypot(float(u_hat[0]), float(u_hat[1]))
        el = math.atan2(float(u_hat[2]), max(nh, 1e-6))
        self.r_slant = r_est
        self.rho = r_est * math.cos(el)
        self.t_go = (1.0 / lnh_rate) if lnh_rate > 0.05 else math.nan

        # Fuse closing velocity V_c from optical expansion rate and kinematics
        vc_vis = float(np.clip(r_est * lnh_rate, -10.0, c.v_c_max))
        if ctx.target_now is not None:
            vc_kin = float(np.dot(v0 - v_tgt_3d, u_hat))
            if c.no_axial_brake and r_est >= 60.0:
                alpha = 0.0
            else:
                alpha = c.alpha_vc_vis if r_est > 10.0 else min(0.5, c.alpha_vc_vis + 0.2)
            vc = alpha * vc_vis + (1.0 - alpha) * vc_kin
        else:
            vc = vc_vis

        self.v_c = float(np.clip(vc, -10.0, c.v_c_max))
        vc_eff = float(np.clip(self.v_c, c.v_c_min_pn, c.v_c_max))

        # Keep visual anchor fresh for immediate post-miss recovery if target is lost or missed
        if self.t_bbox is not None and (ctx.t_now_s - self.t_bbox) <= c.lost_after_s:
            if self.K is not None and lnh_rate > 0.05 and 1.0 <= r_est <= 60.0:
                v_kin_raw = v0 - vc_vis * u_hat + r_est * du_hat
                vn_k = float(np.linalg.norm(v_kin_raw))
                if vn_k > 40.0 and vn_k > 1e-9:
                    v_kin_raw = v_kin_raw * (40.0 / vn_k)
                self._vis_tgt_vel = v_kin_raw if self._vis_tgt_vel is None else (0.85 * self._vis_tgt_vel + 0.15 * v_kin_raw)
            self._record_visual_anchor(ctx, p0, u_hat, r_est, v_tgt_3d)

        # 3D Proportional Navigation (in 3D: (u x du) x u = du)
        los_omega = np.cross(u_hat, du_hat)
        self.los_rate_dps = math.degrees(float(np.linalg.norm(los_omega)))

        a_pn = c.n_pn * vc_eff * du_hat
        if c.no_axial_brake:
            # 1. Range-blended collision-cone alignment: far away (>10 m) pure PN gain N*Vc/r is weak,
            #    so keep alignment active on attempt #1 to kill lateral/vertical drift early, fading smoothly
            #    to 0 below 10 m where pure visual PN dominates (immune to open-loop prior drift).
            v_rel_perp_norm = 0.0
            if ctx.target_now is not None:
                v_rel = v0 - v_tgt_3d
                v_rel_perp = v_rel - float(np.dot(v_rel, u_hat)) * u_hat
                v_rel_perp_norm = float(np.linalg.norm(v_rel_perp))
                w_r = float(np.clip((r_est - 10.0) / 20.0, 0.0, 1.0)) if self.n_misses == 0 else 0.0
                w_w = 0.0
                if self._t_pn_enter is not None:
                    dt_pn = max(ctx.t_now_s - self._t_pn_enter, 0.0)
                    if dt_pn < c.warmup_align_s:
                        w_w = 1.0 - dt_pn / max(c.warmup_align_s, 1e-3)
                w_align = max(w_r, w_w)
                if w_align > 1e-3:
                    a_align = w_align * np.array([
                        -c.k_xy_align * float(v_rel_perp[0]),
                        -c.k_xy_align * float(v_rel_perp[1]),
                        -c.k_z_align * float(v_rel_perp[2]),
                    ], dtype=np.float64)
                    a_align_lim = min(c.a_align_max, 5.5)
                    an_align = float(np.linalg.norm(a_align))
                    if an_align > a_align_lim and an_align > 1e-9:
                        a_align *= a_align_lim / an_align
                    a_pn = a_pn + a_align

            # 2. Calm lateral PN clamping + slew-rate limiting (prevents violent roll & FOV loss on 1-axis gimbal)
            a_pn_raw = a_pn.copy()
            ah_pn = math.hypot(float(a_pn_raw[0]), float(a_pn_raw[1]))
            if ah_pn > c.dnb_a_lat_h_max and ah_pn > 1e-9:
                sc = c.dnb_a_lat_h_max / ah_pn
                a_pn_raw[0] *= sc
                a_pn_raw[1] *= sc
            a_pn_raw[2] = float(np.clip(a_pn_raw[2], -c.dnb_a_lat_z_max, c.dnb_a_lat_z_max))
            if self._last_pn_plan_t is not None and 0.0 < (ctx.t_now_s - self._last_pn_plan_t) <= 0.25:
                dt_slew = ctx.t_now_s - self._last_pn_plan_t
                da = a_pn_raw - self._a_pn_filt
                da_n = float(np.linalg.norm(da))
                da_lim = c.dnb_a_slew_mps3 * dt_slew
                if da_n > da_lim and da_n > 1e-9:
                    a_pn_raw = self._a_pn_filt + da * (da_lim / da_n)
            self._a_pn_filt = a_pn_raw.copy()
            self._last_pn_plan_t = ctx.t_now_s
            a_pn = a_pn_raw

            # 3. Online stability score in [0, 1] with deadbands so small sensor/parallax jitter does not
            #    penalize a genuinely stabilized drone, while high LOS rate / off-center / banking drops score -> 0.
            pn_age = (ctx.t_now_s - self._t_pn_enter) if self._t_pn_enter is not None else 1.0
            w_warm = float(np.clip(pn_age / 0.12, 0.0, 1.0))
            e_los = max(0.0, self.los_rate_dps - 1.5) / max(c.dnb_stab_los_dps - 1.5, 1e-3)
            if math.isfinite(self.ax) and math.isfinite(self.ay):
                ang_deg = math.hypot(math.degrees(self.ax), math.degrees(self.ay))
            else:
                ang_deg = c.dnb_stab_center_deg
            e_ang = max(0.0, ang_deg - 2.5) / max(c.dnb_stab_center_deg - 2.5, 1e-3)
            e_lat = max(0.0, float(np.linalg.norm(a_pn)) - 1.5) / max(c.dnb_stab_a_lat_mps2 - 1.5, 1e-3)
            e_vperp = (max(0.0, v_rel_perp_norm - 1.5) / 5.0) if (ctx.target_now is not None and self.n_misses == 0) else 0.0
            e_instab = max(e_los, e_ang, e_lat, e_vperp)
            s_stab = w_warm * float(np.clip(1.0 - e_instab, 0.0, 1.0))
            self.stability = s_stab

            # 4. Stability- & range-aware closing speed target (never saturate drag terminal speed or sprint at short range)
            lim_d = effective_limits(prm)
            v_top = float(lim_d["v_top_mps"])
            v_term = float(lim_d["v_term_mps"])
            v_drag_safe = min(v_top, c.dnb_v_term_frac * v_term) if math.isfinite(v_term) else v_top
            v_spd_cap = min(c.v_max, float(prm.v_max_mps), v_drag_safe)

            frac_r = float(np.clip((r_est - c.dnb_r_near_m) / max(c.dnb_r_far_m - c.dnb_r_near_m, 1.0), 0.0, 1.0))
            vc_range = c.dnb_vc_near + frac_r * (c.dnb_vc_far - c.dnb_vc_near)
            vc_des = c.dnb_vc_unstab + s_stab * (vc_range - c.dnb_vc_unstab)
            v_along = float(np.dot(v0, u_hat))
            v_tgt_along = float(np.dot(v_tgt_3d, u_hat)) if ctx.target_now is not None else max(0.0, v_along - self.v_c)
            vc_cap_air = max(c.dnb_vc_unstab, v_spd_cap - v_tgt_along)
            vc_des = min(vc_des, vc_cap_air)
            self.vc_des_cmd = vc_des

            # 5. Asymmetric axial acceleration:
            #    - Below vc_des: accelerate smoothly (capped by range & stability so unstabilized drone stabilizes first)
            #    - Above vc_des & stabilized (or very close): STRICT NO-BRAKE (preserve momentum)
            #    - Above vc_des & severely unstabilized & not yet terminal: gentle bleed to regain control authority
            a_ax_lim = c.dnb_a_ax_near + frac_r * (c.dnb_a_ax_far - c.dnb_a_ax_near)
            dv_c = vc_des - self.v_c
            if dv_c > 0.0 and v_along < v_spd_cap:
                stab_scale = (0.15 + 0.85 * s_stab) if self.v_c >= c.dnb_vc_unstab else (0.40 + 0.60 * s_stab)
                a_ax_mag = min(a_ax_lim * stab_scale, c.k_close * dv_c, max(0.0, c.k_close * (v_spd_cap - v_along)))
                a_axial = a_ax_mag * u_hat
            elif dv_c < -3.0 and s_stab < 0.45 and r_est > 8.0:
                w_bleed = (0.45 - s_stab) / 0.45
                a_brake = min(c.dnb_unstab_brake_max, c.k_close * w_bleed * (-dv_c - 3.0))
                a_axial = -a_brake * u_hat
            else:
                a_axial = np.zeros(3, dtype=np.float64)

            a_cmd_0 = self._clamp_accel_priority(a_pn, a_axial, prm)
        else:
            self.stability = 1.0
            self.vc_des_cmd = c.v_close_des
            a_axial = c.k_close * (c.v_close_des - self.v_c) * u_hat
            # 3D collision-cone velocity alignment: drives perpendicular relative velocity v_rel_perp -> 0
            # so both lateral and vertical errors converge cleanly before close range, while PN cancels
            # target velocity uncertainty and maneuvers.
            if ctx.target_now is not None:
                v_rel = v0 - v_tgt_3d
                v_rel_perp = v_rel - float(np.dot(v_rel, u_hat)) * u_hat
                a_align = np.array([
                    -c.k_xy_align * float(v_rel_perp[0]),
                    -c.k_xy_align * float(v_rel_perp[1]),
                    -c.k_z_align * float(v_rel_perp[2]),
                ], dtype=np.float64)
                an_align = float(np.linalg.norm(a_align))
                if an_align > c.a_align_max and an_align > 1e-9:
                    a_align *= c.a_align_max / an_align
                a_pn = a_pn + a_align
            a_cmd_0 = self._clamp_accel(a_pn + a_axial, prm)

        self.a_pn_mag = float(np.linalg.norm(a_pn))
        self.a_cmd_last = a_cmd_0.copy()

        # Integrate PlanTable with decaying PN acceleration along rollout horizon
        v = np.zeros((n, 3), dtype=np.float64)
        a = np.zeros((n, 3), dtype=np.float64)
        v[0] = v0
        for i in range(n - 1):
            tau = i * c.dt_s
            decay = math.exp(-tau / c.tau_a_decay)
            if c.no_axial_brake:
                a_step = self._clamp_accel_priority(a_pn * decay, a_axial * math.exp(-tau / (1.5 * c.tau_a_decay)), prm)
            else:
                a_step = self._clamp_accel(a_pn * decay + a_axial * math.exp(-tau / (1.5 * c.tau_a_decay)), prm)
            v_next = self._clamp_velocity(v[i] + a_step * c.dt_s, prm)
            a[i] = (v_next - v[i]) / c.dt_s
            v[i + 1] = v_next
        a[-1] = a[-2] * 0.5
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.dt_s, axis=0)])

        # Point yaw directly at the inertial LOS azimuth (immune to high-pitch/roll yaw_rad coupling),
        # with integral bias yaw_i to cancel ~3 deg static FC yaw offset on Gazebo.
        yaw_goal = float(wrap_pi(math.atan2(float(u_hat[1]), float(u_hat[0])) - self.yaw_i))
        yaw_lim_dps = min(float(prm.yaw_rate_max_dps), c.dnb_yaw_rate_max_dps) if c.no_axial_brake else float(prm.yaw_rate_max_dps)
        yaw = self._rollout_yaw(yaw0, yaw_goal, ts, prm, rate_lim_dps=yaw_lim_dps)
        return p, v, a, yaw

    # ---------------------------------------------------------------- velocity hold (LOCKED_COAST / BLIND_COAST / HOLD)
    def _plan_vel_hold(self, p0: np.ndarray, v0: np.ndarray, yaw0: float,
                       v_ref: np.ndarray, yaw_goal: float, ts: np.ndarray, n: int, prm):
        c = self.cfg
        a_lim = min(c.a_max, float(prm.a_max_mps2))
        v = np.zeros((n, 3), dtype=np.float64)
        v[0] = v0
        alpha = 1.0 - math.exp(-c.dt_s / c.tau_v_hold)
        for i in range(1, n):
            dv = (v_ref - v[i - 1]) * alpha
            dn = float(np.linalg.norm(dv))
            if dn > a_lim * c.dt_s and dn > 1e-9:
                dv *= (a_lim * c.dt_s) / dn
            v[i] = self._clamp_velocity(v[i - 1] + dv, prm)
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.dt_s, axis=0)])
        a = np.vstack([np.diff(v, axis=0) / c.dt_s, np.zeros((1, 3))])
        yaw = self._rollout_yaw(yaw0, yaw_goal, ts, prm)
        return p, v, a, yaw

    # ---------------------------------------------------------------- detection measurement
    def _extract_measurement(self, ctx: BehaviorContext, d: dict, calibrate_k: bool = True):
        if d.get("state") != "TRACK" or d.get("bbox") is None:
            return None
        t = float(d["t"])
        st = ctx.states.at(t) or ctx.states.latest()
        if st is None:
            return None

        x0, y0, x1, y1 = (float(b) for b in d["bbox"])
        W = float(d.get("width") or 1440)
        H = float(d.get("height") or 1080)
        w = (x1 - x0) / W
        h = (y1 - y0) / H
        if h <= 1e-4 or w <= 1e-4:
            return None

        prm = ctx.prm
        ray = pixel_ray_enu(
            0.5 * (x0 + x1), 0.5 * (y0 + y1), W, H,
            prm.fov_h_deg, prm.fov_v_deg, prm.cam_tilt_deg,
            st.R_body, **mount_kw(prm),
        )
        if float(np.linalg.norm(ray)) < 1e-6:
            return None

        # Reject physically impossible full-frame terrain false positives and single-frame giant bbox glitches
        tgt = ctx.target_now
        r_prior = float(np.linalg.norm(np.asarray(tgt.p_enu, float) - np.asarray(st.p_enu, float))) if tgt is not None else 30.0
        if r_prior > 20.0 and w > 0.65 and h > 0.65:
            return None
        if (self.kf.initialized and self.t_bbox is not None and math.isfinite(self.w)
                and self.w < 0.08 and max(w, h) > 0.35 and 0.0 <= (t - self.t_bbox) < 0.35):
            return None
        if calibrate_k and len(self._k_samples) < self.cfg.k_calib_samples and r_prior > 5.0:
            self._k_samples.append(h * r_prior)
            self.K = float(np.median(self._k_samples))
            if len(self._k_samples) == 1 or len(self._k_samples) == self.cfg.k_calib_samples:
                self._notes.append(
                    f"t = {t:.2f} s: PNIntercept K = {self.K:.3f} m "
                    f"(n={len(self._k_samples)}, r_prior={r_prior:.1f} m)"
                )

        # Compensate camera lever-arm (cam_link offset in body FLU) and vertical aim-point bias
        # so the LOS ray is referenced to drone CG (base_link) -> target core.
        # This removes both static vertical parallax and spurious upward LOS rate as r -> 0.
        r_curr = (self.K / max(h, 1e-4)) if self.K is not None else r_prior
        r_eff = max(r_curr, self.cfg.lever_arm_min_range_m)
        r_cam_enu = st.R_body @ np.asarray(self.cfg.cam_offset_body_m, dtype=np.float64)
        aim_bias = np.array([0.0, 0.0, self.cfg.aim_z_bias_m], dtype=np.float64)
        ray_cg = ray * r_eff + r_cam_enu + aim_bias
        ray_cg_norm = float(np.linalg.norm(ray_cg))
        if ray_cg_norm < 1e-6:
            return None
        ray_cg = ray_cg / ray_cg_norm

        ax, ay = bbox_center_angles((x0, y0, x1, y1), W, H, prm.fov_h_deg, prm.fov_v_deg)
        return t, st, ray_cg, h, w, ax, ay, r_prior, r_curr

    def _measure(self, ctx: BehaviorContext, d: dict) -> None:
        meas = self._extract_measurement(ctx, d, calibrate_k=True)
        if meas is None:
            return
        t, st, ray_cg, h, w, ax, ay, _r_prior, _r_curr = meas

        accepted = self.kf.update(ray_cg, h, w, t)
        if not accepted:
            return

        self.h = h
        self.w = w
        self.ax, self.ay = ax, ay
        if self.t_bbox is not None and self.cfg.k_yaw_i > 0.0 and self.mode == "pn_track":
            lim = math.radians(self.cfg.yaw_i_max_deg)
            dt_i = min(max(t - self.t_bbox, 0.0), 0.5)
            self.yaw_i = float(np.clip(self.yaw_i + self.cfg.k_yaw_i * ax * dt_i, -lim, lim))
        self.yaw_goal = float(st.yaw_rad) - ax - self.yaw_i
        self.t_bbox = t

    # ---------------------------------------------------------------- clamping helpers
    def _clamp_accel(self, a: np.ndarray, prm) -> np.ndarray:
        c = self.cfg
        out = np.asarray(a, dtype=np.float64).copy()
        out[2] = float(np.clip(out[2], -c.az_max, c.az_max))
        a_lim = min(c.a_max, float(prm.a_max_mps2))
        an = float(np.linalg.norm(out))
        if an > a_lim and an > 1e-9:
            out *= a_lim / an
        return out

    def _clamp_accel_priority(self, a_lat: np.ndarray, a_ax: np.ndarray, prm) -> np.ndarray:
        """Clamp lateral PN acceleration first, then allocate remaining acceleration budget to axial closing."""
        c = self.cfg
        a_lim = min(c.a_max, float(prm.a_max_mps2))
        lat = np.asarray(a_lat, dtype=np.float64).copy()
        lat[2] = float(np.clip(lat[2], -c.az_max, c.az_max))
        ln = float(np.linalg.norm(lat))
        if ln > a_lim and ln > 1e-9:
            lat *= a_lim / ln
            ln = a_lim
        rem = math.sqrt(max(a_lim * a_lim - ln * ln, 0.0))
        ax = np.asarray(a_ax, dtype=np.float64).copy()
        axn = float(np.linalg.norm(ax))
        if axn > rem and axn > 1e-9:
            ax *= rem / axn
        out = lat + ax
        out[2] = float(np.clip(out[2], -c.az_max, c.az_max))
        an = float(np.linalg.norm(out))
        if an > a_lim and an > 1e-9:
            out *= a_lim / an
        return out

    def _clamp_velocity(self, v: np.ndarray, prm) -> np.ndarray:
        c = self.cfg
        out = np.asarray(v, dtype=np.float64).copy()
        out[2] = float(np.clip(out[2], -c.vz_max, c.vz_max))
        v_lim = min(c.v_max, float(prm.v_max_mps))
        vn = float(np.linalg.norm(out))
        if vn > v_lim and vn > 1e-9:
            out *= v_lim / vn
        return out

    def _rollout_yaw(self, yaw0: float, yaw_goal: float, ts: np.ndarray, prm,
                     rate_lim_dps: Optional[float] = None) -> np.ndarray:
        lim = math.radians(float(prm.yaw_rate_max_dps) if rate_lim_dps is None else float(rate_lim_dps))
        dyaw = float(wrap_pi(yaw_goal - yaw0))
        tau = ts - ts[0]
        yaw = wrap_pi(yaw0 + np.clip(dyaw * (1.0 - np.exp(-self.cfg.k_yaw * tau)), -lim * tau, lim * tau))
        return np.asarray(yaw, dtype=np.float64)


# =============================================================================
# 4. ENVIRONMENT-LOADED FACTORIES
# =============================================================================

def make_pn_intercept() -> PNIntercept:
    """Default factory: DRONE_CHASE_FOLLOW_IMPL=user_behaviors.pn_interceptv3:make_pn_intercept"""
    return PNIntercept(PNInterceptConfig())


def make_pn_intercept_fast() -> PNIntercept:
    """High-speed factory (exploits TWR=6.0, v_max=43 m/s)."""
    return PNIntercept(PNInterceptConfig(
        n_pn=3.3,
        v_close_des=26.0,
        v_max=42.0,
        a_max=28.0,
        vz_max=15.0,
        az_max=22.0,
    ))

