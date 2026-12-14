"""core/planner_api.py — planner interface: input/output data types and abstract base class.

The GUI, ROS nodes, and `vehicle_interface` depend only on this module; concrete planners
(e.g., `core/planner.SocpPlanner` or `core/planner_stub.py`) subclass `Planner` and implement `plan()`.

Conventions (docs/CONVENTIONS.md): ENU, SI, rad; psi measured CCW from +East. Follow offset is
expressed in the target FLU frame: [dE, dN] = R(psi) @ [dx, dy] (dx > 0 ahead, dy > 0 left),
h > 0 above target.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

from .geo import GeoFrame, wrap_pi, yaw_enu_to_bearing
from .predictor import ENUPrediction

PLAN_SCHEMA = "drone_chase.plan/1"
PHASE_APPROACH, PHASE_FOLLOW = 0, 1
PHASE_NAMES = {PHASE_APPROACH: "approach", PHASE_FOLLOW: "follow"}

APPROACH_DIRECT = "direct"
APPROACH_BEHIND = "behind"
APPROACH_DIRECT_INTCPTV_1 = "direct_intcptv_1"
APPROACH_DNB = "dnb"
APPROACH_UTI = "uti"
APPROACH_DNBR = "dnbr"
APPROACH_UTR = "utr"
APPROACH_MODE_KEYS = (
    APPROACH_DIRECT,
    APPROACH_BEHIND,
    APPROACH_DIRECT_INTCPTV_1,
    APPROACH_DNB,
    APPROACH_UTI,
    APPROACH_DNBR,
    APPROACH_UTR,
)
APPROACH_BEHIND_MODES = (APPROACH_BEHIND, APPROACH_UTI, APPROACH_UTR)
APPROACH_SEAMLESS_INTERCEPT_MODES = (APPROACH_DNB, APPROACH_UTI)
APPROACH_SEAMLESS_RECON_MODES = (APPROACH_DNBR, APPROACH_UTR)
APPROACH_SEAMLESS_MODES = APPROACH_SEAMLESS_INTERCEPT_MODES + APPROACH_SEAMLESS_RECON_MODES


def auto_behavior_for_approach(mode: str) -> Optional[str]:
    """Return seamless post-approach behavior ('last_phase' | 'follow') for combined modes, else None."""
    if mode in APPROACH_SEAMLESS_INTERCEPT_MODES:
        return "last_phase"
    if mode in APPROACH_SEAMLESS_RECON_MODES:
        return "follow"
    return None


@dataclass(frozen=True)
class PlannerParams:
    """Configurable planner parameters. Defaults represent reasonable uncalibrated baselines for a
    1-3 kg quadcopter and should be calibrated (drag, tilt, FOV, latency) for the target airframe.
    """

    offset_dx_m: float = -12.0     # dx < 0: follow behind target
    offset_dy_m: float = 0.0
    offset_h_m: float = 15.0       # altitude above target
    v_max_mps: float = 20.0        # maximum horizontal speed
    a_max_mps2: float = 4.0        # maximum horizontal acceleration
    horizon_s: float = 15.0        # planning horizon (first 10-20 s of prediction table)
    dt_s: float = 0.1              # PlanTable sampling step (GUIDED 20-30 Hz streams interpolate from this)

    # ---- point-mass kinematic and aerodynamic limits
    vz_up_max_mps: float = 4.0
    vz_dn_max_mps: float = 3.0
    az_up_max_mps2: float = 4.0    # maximum upward vertical acceleration (above g)
    az_dn_max_mps2: float = 3.0
    j_max_mps3: float = 8.0
    tilt_max_deg: float = 25.0     # maximum thrust-vector tilt angle (combined pitch/roll)
    drag_per_m: float = 0.005      # quadratic drag coefficient c_d (1/m) in a_drag = (c_lin + c_d*|v|)*v; 0 = disabled
    drag_lin_per_s: float = 0.0    # linear drag coefficient c_lin (1/s) (rotor H-force ~ omega*v); 0 = quadratic only
    thrust_acc_max_mps2: float = 0.0  # max |thrust|/m = TWR * g (m/s^2); 0 = unconstrained
    plan_margin: float = 0.9       # peak throttle factor applied to accel/tilt/thrust/jerk/vz limits
    cruise_throttle: float = 0.9   # cruise speed fraction of min(v_max, drag-limited terminal speed at peak throttle)
    min_clear_over_car_m: float = 4.0     # enforce U >= U_target + min_clear_over_car_m
    max_height_above_car_m: float = 120.0
    u_min_m: float = -1.0e9        # optional absolute ENU Up floor (geofence)
    u_max_m: float = 1.0e9
    safe_dist_m: float = 1.0       # d_min: minimum 3D standoff distance to target

    # ---- latency: tau = tau_link + tau_dyn; target quantities are evaluated at t + tau
    tau_link_s: float = 0.05       # uncompensated command/link latency (to be measured on target hardware)
    tau_dyn_s: float = 0.25        # drone position tracking response lag to GUIDED setpoints

    # ---- approach phase
    approach_objective: str = "min_time"  # "min_time" | "blend" | "min_energy"
    time_weight_rel: float = 1.0        # blend weight: lambda = rel * J(T_min) / T_min
    time_margin_s: float = 0.5          # min_time: set T_c = T_min + margin to preserve control authority
    time_window_s: float = 6.0          # blend: search T_c in [T_min, T_min + window]
    min_follow_s: float = 3.0           # minimum follow time required inside horizon before falling back to pursuit
    capture_pos_tol_m: float = 3.0      # skip approach phase if already within position and velocity tolerances
    max_capture_horizon_s: float = 45.0  # extend horizon up to this value when target is unreachable in horizon_s
    approach_grid: str = "cosine"        # "cosine" (short segments at start/end) or "uniform"
    tc_bisect_iters: int = 7             # bisection iterations for minimum capture time T_c
    capture_vel_tol_mps: float = 2.0
    # Behind-approach constraint: over the last `behind_window_s` before T_c, require the drone to be
    # behind the target (h_hat . (p - c) <= 0) and moving along target heading (h_hat . v >= 0),
    # completing any head-on turnaround prior to rendezvous.
    approach_from_behind: bool = False
    behind_window_s: float = 5.0
    approach_mode: str = APPROACH_DIRECT   # "direct" | "behind" | "direct_intcptv_1" | "dnb" | "uti" | "dnbr" | "utr"
    direct_miss_lost_s: float = 0.45       # Direct Intcptv_1: bbox lost duration threshold [s] -> fallback recovery
    direct_n_pn: float = 3.2               # Direct Intcptv_1: 3D Proportional Navigation gain N

    # ---- camera (body FLU: x forward, y left, z up); geometry in core/camera_mount.py
    cam_tilt_deg: float = 45.0     # optical axis downward tilt: from horizon if cam_gimbal, else from body +x
    cam_gimbal: bool = True        # 1-axis pitch-stabilized gimbal; False = fixed body-mounted camera
    gimbal_min_deg: float = -90.0  # mechanical gimbal pitch limit relative to body (+ = downward)
    gimbal_max_deg: float = 90.0
    fov_h_deg: float = 90.0        # full horizontal FOV (camera x-y plane)
    fov_v_deg: float = 73.74       # 4:3 sensor (1440x1080) with 90 deg horizontal FOV: 2 * atan(tan(45 deg) * 3/4)
    fov_margin_deg: float = 5.0    # attitude-tracking margin inside FOV edges
    fov_sigma_k: float = 2.0       # keep k-sigma EKF covariance ellipsoid inside FOV
    fov_infl_cap_m: float = 5.0    # cap on covariance inflation radius at long prediction horizons
    car_radius_m: float = 2.5      # target half-size added to FOV margin
    alt_sigma_cap_m: float = 2.0   # cap on vertical sigma when altitude filter has no measurements
    yaw_rate_max_dps: float = 60.0
    fov_lead_s: float = 2.0        # activate FOV constraint this many seconds before capture

    # ---- objective weights and discretization
    w_jerk: float = 1.0
    w_acc: float = 0.1             # acceleration regularization integral |a|^2
    w_track: float = 30.0          # follow position tracking error weight
    w_vel: float = 3.0
    sigma_ref_m: float = 5.0       # uncertainty discount u = 1 / (1 + (sigma / sigma_ref)^2)
    w_fov_slack: float = 60.0
    w_safe_slack: float = 600.0
    n_app: int = 8                 # constant-jerk segments for approach / follow (S = n_app + n_fol)
    n_fol: int = 8
    n_scp: int = 2                 # successive convexification iterations (frozen attitude -> FOV/tilt/safety)

    def __post_init__(self) -> None:
        if not (self.v_max_mps > 0 and self.a_max_mps2 > 0 and self.dt_s > 0 and self.horizon_s > self.dt_s):
            raise ValueError("v_max, a_max, dt must be > 0 and horizon > dt")
        if self.approach_grid not in ("cosine", "uniform"):
            raise ValueError("approach_grid must be in {cosine, uniform}")
        if self.approach_objective not in ("min_time", "blend", "min_energy"):
            raise ValueError("approach_objective must be in {min_time, blend, min_energy}")
        if not (0.2 <= self.plan_margin <= 1.0):
            raise ValueError("plan_margin must be in [0.2, 1]")
        if not (0.2 <= self.cruise_throttle <= 1.0):
            raise ValueError("cruise_throttle must be in [0.2, 1]")
        if not (0.0 < self.tilt_max_deg < 80.0 and 0.0 < self.fov_h_deg < 170.0 and 0.0 < self.fov_v_deg < 170.0):
            raise ValueError("tilt must be in (0, 80) deg and FOV in (0, 170) deg")
        if self.thrust_acc_max_mps2 < 0 or (0 < self.thrust_acc_max_mps2 <= 9.80665):
            raise ValueError("thrust_acc_max_mps2 must be 0 (disabled) or > g (TWR > 1)")
        if not (self.behind_window_s >= 0.0):
            raise ValueError("behind_window_s must be >= 0")
        if self.approach_mode not in APPROACH_MODE_KEYS:
            raise ValueError(f"approach_mode must be in {APPROACH_MODE_KEYS}")
        if not (self.direct_miss_lost_s >= 0.05):
            raise ValueError("direct_miss_lost_s >= 0.05")
        if not (2.0 <= self.direct_n_pn <= 8.0):
            raise ValueError("direct_n_pn must be in [2.0, 8.0]")
        if self.n_app < 2 or self.n_fol < 2:
            raise ValueError("n_app and n_fol must be >= 2")
        if self.fov_margin_deg >= 0.5 * min(self.fov_h_deg, self.fov_v_deg):
            raise ValueError("fov_margin must be less than half FOV")

    @property
    def effective_approach_mode(self) -> str:
        """Resolved approach mode preserving backward compatibility with `approach_from_behind`."""
        if self.approach_mode != APPROACH_DIRECT:
            return self.approach_mode
        return APPROACH_BEHIND if self.approach_from_behind else APPROACH_DIRECT

    @classmethod
    def fpv(cls, v_target_peak_mps: float, ratio: float = 2.5, **kw) -> "PlannerParams":
        """FPV racing quadcopter preset (uncalibrated baseline): v_max = ratio * v_target_peak (ratio 2-3),
        TWR 6, max tilt 70 deg, horizontal accel 30 m/s^2, jerk 120 m/s^3, yaw 360 deg/s, drag c_d = 0.006
        (terminal speed ~67 m/s at 70 deg). Override any field via **kw."""
        base = dict(v_max_mps=ratio * v_target_peak_mps, a_max_mps2=30.0, vz_up_max_mps=20.0, vz_dn_max_mps=20.0,
                    az_up_max_mps2=25.0, az_dn_max_mps2=8.0, j_max_mps3=120.0, tilt_max_deg=70.0, drag_per_m=0.006,
                    thrust_acc_max_mps2=6.0 * 9.80665, yaw_rate_max_dps=360.0, horizon_s=20.0, tau_link_s=0.05,
                    tau_dyn_s=0.10, safe_dist_m=1.0, max_height_above_car_m=250.0, capture_pos_tol_m=3.0,
                    capture_vel_tol_mps=3.0, time_margin_s=0.3, n_scp=3,
                    n_app=12)     # 12 approach segments give finer min-time resolution than 8 without extra cost
        base.update(kw)
        return cls(**base)


@dataclass
class DroneState:
    t_s: float
    p_enu: np.ndarray            # (3,) [E, N, U]
    v_enu: np.ndarray            # (3,)
    yaw_rad: float = 0.0         # ENU yaw
    a_enu: Optional[np.ndarray] = None   # (3,) current acceleration; None -> 0. Pass in for continuous jerk across replans.


@dataclass
class CarState:
    """Current target state estimate (k = 0 preceding the prediction table, which starts at k = 1)."""

    t_s: float
    p_enu: np.ndarray            # (3,)
    v_enu: np.ndarray            # (3,)
    psi_rad: float = math.nan    # NaN if heading is undefined for the motion model


@dataclass
class PlanTable:
    """Planned drone trajectory. Row 0 is the initial drone state; rows are spaced uniformly by `dt`."""

    t_s: np.ndarray
    p_enu: np.ndarray            # (N, 3)
    v_enu: np.ndarray            # (N, 3)
    a_enu: np.ndarray            # (N, 3)
    yaw_rad: np.ndarray          # (N,) desired ENU yaw
    phase: np.ndarray            # (N,) PHASE_APPROACH | PHASE_FOLLOW
    t_ref_s: float = 0.0
    planner: str = ""
    clock: str = "SIM"
    info: dict = field(default_factory=dict)   # planner diagnostics (status, T_c, solve_ms, yaw_rate_rad, ...)
    _yaw_unwrapped: np.ndarray = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self.t_s = np.asarray(self.t_s, float)
        self.p_enu, self.v_enu, self.a_enu = (np.asarray(a, float) for a in (self.p_enu, self.v_enu, self.a_enu))
        self.yaw_rad = np.asarray(self.yaw_rad, float)
        self.phase = np.asarray(self.phase, int)
        n = self.t_s.shape[0]
        for name in ("p_enu", "v_enu", "a_enu"):
            if getattr(self, name).shape != (n, 3):
                raise ValueError(f"{name} must have shape ({n}, 3)")
        if self.yaw_rad.shape != (n,) or self.phase.shape != (n,):
            raise ValueError("yaw_rad/phase must have length N")
        if n < 2 or not np.all(np.diff(self.t_s) > 0):
            raise ValueError("PlanTable requires >= 2 rows with strictly increasing t_s")
        self._yaw_unwrapped = np.unwrap(self.yaw_rad)

    def __len__(self) -> int:
        return self.t_s.shape[0]

    def acc_at(self, t: float) -> np.ndarray:
        """Linearly interpolated acceleration at t (clamped to table endpoints)."""
        t = float(np.clip(t, self.t_s[0], self.t_s[-1]))
        return np.array([np.interp(t, self.t_s, self.a_enu[:, i]) for i in range(3)])

    def at(self, t: float):
        """Linearly interpolated (p, v, yaw) at t (clamped to table endpoints)."""
        t = float(np.clip(t, self.t_s[0], self.t_s[-1]))
        p = np.array([np.interp(t, self.t_s, self.p_enu[:, i]) for i in range(3)])
        v = np.array([np.interp(t, self.t_s, self.v_enu[:, i]) for i in range(3)])
        yaw = float(wrap_pi(np.interp(t, self.t_s, self._yaw_unwrapped)))
        return p, v, yaw

    # ---- CSV / pandas: GPS+NED columns ready for SET_POSITION_TARGET_GLOBAL_INT, plus ENU columns for debugging
    def to_dataframe(self, frame: GeoFrame):
        import pandas as pd

        lat, lon, alt = frame.enu_to_geodetic(self.p_enu)
        v_ned = frame.vel_enu_to_ned(self.v_enu, lat, lon)
        a_ned = frame.vel_enu_to_ned(self.a_enu, lat, lon)
        cols = {
            "t_s": self.t_s, "lat_deg": lat, "lon_deg": lon, "alt_amsl_m": alt,
            "vN_mps": v_ned[:, 0], "vE_mps": v_ned[:, 1], "vD_mps": v_ned[:, 2],
            "aN_mps2": a_ned[:, 0], "aE_mps2": a_ned[:, 1], "aD_mps2": a_ned[:, 2],
            "yaw_bearing_rad": yaw_enu_to_bearing(self.yaw_rad),
            "pE_m": self.p_enu[:, 0], "pN_m": self.p_enu[:, 1], "pU_m": self.p_enu[:, 2],
            "vE_enu_mps": self.v_enu[:, 0], "vN_enu_mps": self.v_enu[:, 1], "vU_enu_mps": self.v_enu[:, 2],
            "yaw_enu_rad": self.yaw_rad, "phase": [PHASE_NAMES.get(int(k), str(k)) for k in self.phase],
        }
        return pd.DataFrame(cols)

    def to_csv(self, path: Union[str, Path], frame: GeoFrame) -> None:
        header = (f"# schema={PLAN_SCHEMA}\n# clock={self.clock}\n# t_ref_s={self.t_ref_s!r}\n# planner={self.planner}\n"
                  f"# alt_datum=AMSL\n# vel_frame=NED\n# yaw=bearing_rad_from_North_clockwise\n")
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            f.write(header)
            self.to_dataframe(frame).to_csv(f, index=False, lineterminator="\n", float_format="%.9g")


def drag_terminal_speed(a_eq: float, prm: PlannerParams) -> float:
    """Speed v > 0 where drag (c_lin + c_d * v) * v = a_eq; inf if drag is zero."""
    c1, c2 = max(prm.drag_lin_per_s, 0.0), max(prm.drag_per_m, 0.0)
    if c2 > 0:
        return (-c1 + math.sqrt(c1 * c1 + 4.0 * c2 * a_eq)) / (2.0 * c2)
    return a_eq / c1 if c1 > 0 else math.inf


def effective_limits(prm: PlannerParams, g: float = 9.80665) -> dict:
    """Effective horizontal speed and acceleration limits enforced by the planner, plus the binding
    constraints (matching `core/planner.py`). With m = plan_margin and c = cruise_throttle:
      a_h <= min(a_max * m, tan(tilt) * m * g, sqrt(T^2 - g^2))   (T = g + m * (T_max - g))
      v_top = min(v_max, 0.97 * v_term(a_eq))                     (a_eq = min(tan(tilt)*m*g, a_thr))
      v <= c * v_top                                              (cruise speed)."""
    m, c = prm.plan_margin, prm.cruise_throttle
    tanb = math.tan(math.radians(prm.tilt_max_deg)) * m
    thr = g + m * (prm.thrust_acc_max_mps2 - g) if prm.thrust_acc_max_mps2 > 0 else math.inf
    a_thr = math.sqrt(max(thr ** 2 - g ** 2, 0.0)) if math.isfinite(thr) else math.inf
    a_cands = {"a_max": prm.a_max_mps2 * m, "tilt": tanb * g, "thrust": a_thr}
    a_bind = min(a_cands, key=a_cands.get)
    a_eq = min(tanb * g, a_thr)
    v_term = drag_terminal_speed(a_eq, prm)
    v_cands = {"v_max": prm.v_max_mps, ("drag+tilt" if tanb * g <= a_thr else "drag+thrust"): 0.97 * v_term}
    v_bind = min(v_cands, key=v_cands.get)
    v_top = v_cands[v_bind]
    return dict(v_h_mps=c * v_top, v_top_mps=v_top, v_binding=v_bind, a_h_mps2=a_cands[a_bind], a_binding=a_bind,
                v_term_mps=v_term, margin=m, cruise_throttle=c)


class Planner(ABC):
    """Planner interface contract: receding-horizon replanning from the current state on each call."""

    name: str = "base"

    @abstractmethod
    def plan(self, drone: DroneState, car: ENUPrediction, car0: CarState, prm: PlannerParams) -> PlanTable:
        """Compute a trajectory given `car` (k = 1..N ENU prediction with covariance) and `car0` (k = 0 estimate)."""


# ---------------------------------------------------------------------------------------------------------------------
# Fixed-camera tilt computation for steady-speed following
# ---------------------------------------------------------------------------------------------------------------------
def steady_follow_pitch_deg(v_target_mps: float, prm: PlannerParams, g: float = 9.80665) -> float:
    """Steady-state nose-down pitch angle (+ = nose down) when following a straight-line target at
    `v_target_mps` at constant altitude with the nose pointed at the target.

    In steady level flight, thrust/m = (d, g) with d = (c_lin + c_d * |v|) * v, giving
    tan(theta) = (c_lin + c_d * |v|) * v_f / g where v_f is the velocity component along the line
    of sight (positive when behind the target, negative when ahead). Cross-track velocity induces
    roll only and does not affect pitch. Clamped to [-tilt_max_deg, tilt_max_deg]."""
    v = abs(float(v_target_mps))
    r = math.hypot(prm.offset_dx_m, prm.offset_dy_m)
    v_f = v * (-prm.offset_dx_m) / r if r > 1e-9 else 0.0
    th = math.degrees(math.atan2((prm.drag_lin_per_s + prm.drag_per_m * v) * v_f, g))
    return max(-prm.tilt_max_deg, min(prm.tilt_max_deg, th))


def auto_cam_tilt_deg(v_target_mps: float, prm: PlannerParams) -> float:
    """Compute `cam_tilt_deg` (+ = downward) so the optical axis points directly at the target during
    steady following at `v_target_mps`: delta = atan2(offset_h, sqrt(dx^2 + dy^2)).
    For a pitch-stabilized gimbal (`cam_gimbal=True`), gamma = delta (referenced to the horizon).
    For a fixed camera (`cam_gimbal=False`), gamma = delta - steady_follow_pitch_deg.
    Rounded to 0.1 deg within [-90, 90] deg."""
    r = math.hypot(prm.offset_dx_m, prm.offset_dy_m)
    delta = math.degrees(math.atan2(prm.offset_h_m, r))
    gamma = delta if prm.cam_gimbal else delta - steady_follow_pitch_deg(v_target_mps, prm)
    return round(max(-90.0, min(90.0, gamma)), 1)
