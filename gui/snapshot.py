"""gui/snapshot.py — immutable-by-convention frame snapshot of all state required for rendering and tables.

Separates rendering from simulation state: Session creates FrameSnapshot; views and tables only read it.
Arrays are in ENU (m, m/s) with columns [E, N] or [E, N, U]; None indicates unavailable data.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.io_schema import PredictionTable
from core.planner_api import PlanTable
from core.predictor import ENUPrediction

ERR_HORIZONS_S: Tuple[float, ...] = (5.0, 10.0, 30.0, 60.0)
MISSION_CONFIRM_DELAY_S: float = 5.0               # confirmation window after target drops off radar post-impact


@dataclass
class MeasEvent:
    t_rx_s: float
    t_meas_s: float
    delay_s: float
    e_m: float
    n_m: float
    status: str
    nis: float
    oosm: bool


@dataclass
class FrameSnapshot:
    t_now_s: float = 0.0
    t0_s: float = 0.0
    t1_s: Optional[float] = None
    source_name: str = ""
    has_truth: bool = False
    tracking: bool = False
    finished: bool = False
    arrived: bool = False                          # Simulation is paused at the follow point (can Resume)
    t_hover_s: float = math.nan                    # Time of entering hover phase (NaN if not yet)

    # ---- target
    # All position arrays have 3 columns [E, N, U] (U relative to Origin alt0); 2D renderer uses E, N; 3D uses all 3.
    truth_path: Optional[np.ndarray] = None        # (n, 3) ground-truth history up to t_now
    truth_now: Optional[np.ndarray] = None         # (3,) current ground-truth position
    truth_future: Optional[np.ndarray] = None      # (m, 3) next 60 s ground truth (for comparison only)
    track_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # EKF state estimate history
    est_pos: Optional[np.ndarray] = None           # (3,) [E, N, U]
    est_vel: Optional[np.ndarray] = None           # (3,)
    est_psi: float = math.nan
    est_sigma_pos: Optional[np.ndarray] = None     # (2,) current sigma_E, sigma_N
    meas_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))      # Accepted measurements (U = NaN if altitude missing)
    gated_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))     # Measurements rejected by gating
    pred: Optional[ENUPrediction] = None
    err_pairs: Optional[np.ndarray] = None         # (k, 2, 3): [predicted, truth] at error horizons
    err_by_h: Dict[float, float] = field(default_factory=dict)        # Horizontal error [m]
    err_up_by_h: Dict[float, float] = field(default_factory=dict)     # Signed vertical error (pred - truth) [m]
    est_err_now_m: float = math.nan
    est_err_up_now_m: float = math.nan

    # ---- drone
    drone_pos: Optional[np.ndarray] = None         # (3,)
    drone_vel: Optional[np.ndarray] = None
    drone_acc: Optional[np.ndarray] = None         # (3,) ENU acceleration [m/s^2]
    drone_yaw: float = 0.0
    drone_roll_rad: float = 0.0                    # body roll angle [rad] (+ right wing down)
    drone_pitch_rad: float = 0.0                   # body pitch angle [rad] (+ nose up)
    drone_throttle_pct: float = math.nan           # estimated throttle [0..100 %]
    drone_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    plan: Optional[PlanTable] = None
    plan_error: str = ""
    target_category: str = ""                      # "AIR" | "SRF" (auto-inferred when empty)

    # ---- table and diagnostics
    table: Optional[PredictionTable] = None
    pred_version: int = 0
    plan_version: int = 0
    log_version: int = 0
    recent_events: List[MeasEvent] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)
    last_status: str = ""

    # ---- mission (core/mission.py)
    phase: str = "tracking"                        # tracking | go | hover
    closed_loop: bool = False                      # After Let's go: True = EKF updates live, False = frozen prediction table
    t_go_s: float = math.nan
    t_end_s: float = math.nan                      # End time of frozen 60 s table (followed by extrapolation + camera)
    d_true_now_m: float = math.nan                 # Drone to true target distance (after Let's go, when truth is available)
    d_true_min_m: float = math.nan
    in_fov_now: Optional[bool] = None              # Whether true target is inside the camera FOV
    fov_fraction: float = math.nan                 # Fraction of time true target stayed in camera FOV since Let's go
    n_ignored: int = 0                             # Measurements arriving after Let's go (ignored in open-loop)
    meas_pos: Optional[np.ndarray] = None          # (3,) latest raw ISAC measurement (ENU; U = NaN if altitude missing)
    meas_vel: Optional[np.ndarray] = None          # (3,)
    radar_pos: Optional[np.ndarray] = None         # (3,) latest live ISAC radar-scanned position (ENU, independent of EKF freeze)
    radar_vel: Optional[np.ndarray] = None         # (3,) latest live ISAC radar-scanned velocity (ENU)
    radar_t_s: float = math.nan                    # timestamp of the latest live radar scan (same clock as t_now_s)
    radar_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))   # history of live radar detections
    target_impacted: bool = False                  # True once physical collision / target neutralization occurred
    t_impact_s: float = math.nan                   # timestamp of physical collision (same clock as t_now_s)
    t_target_lost_s: float = math.nan              # timestamp when impacted target disappeared from radar
    mission_accomplished: bool = False             # True once target remains absent from radar for MISSION_CONFIRM_DELAY_S
    t_accomplished_s: float = math.nan             # timestamp when mission_accomplished was confirmed
    truth_vel_now: Optional[np.ndarray] = None     # (3,) current ground-truth velocity (when truth is available)
    base_enu: Optional[np.ndarray] = None          # (3,) Base = ISAC station (sim) or ENU origin (if station unknown)
    base_name: str = "ENU origin"
    t_arrive_pred_s: float = math.nan              # Time from Let's go to first arrival at predicted follow point
    t_arrive_true_s: float = math.nan              # Time from Let's go to first arrival at true follow point
    d_follow_pred_m: float = math.nan              # Current distance to predicted follow point
    d_follow_true_m: float = math.nan

    # ---- automatic motion model selection
    active_model: str = ""
    model_probs: Dict[str, float] = field(default_factory=dict)

    # ---- truncate drawn plan at the same horizon as prediction ("Draw uncertainty up to")
    plan_t_end_s: float = math.inf                 # Draw plan segment only for t <= plan_t_end_s
    plan_ext: Optional[np.ndarray] = None          # (m, 3) dashed reference follow path extending past end of plan


def mission_state(s: FrameSnapshot) -> str:
    """Display state for status chip and phase timeline (gui/theme.STATES):
    tracking | flying | arrived | hover | accomplished.
    'arrived' applies both while stopped at the follow point and after Resume while following."""
    if s.mission_accomplished:
        return "accomplished"
    if s.phase == "tracking":
        return "tracking"
    if s.phase == "hover":
        return "hover"
    return "arrived" if math.isfinite(s.t_arrive_pred_s) else "flying"


def phase_segments(s: FrameSnapshot) -> List[Tuple[float, float, str]]:
    """Past phases up to t_now: consecutive [(t_start, t_end, state)] starting at t0 (absolute time, s)."""
    now = s.t_now_s
    marks = [(s.t0_s, "tracking")]
    if math.isfinite(s.t_go_s):
        marks.append((s.t_go_s, "flying"))
        if math.isfinite(s.t_arrive_pred_s):
            marks.append((s.t_go_s + s.t_arrive_pred_s, "arrived"))
    if math.isfinite(s.t_hover_s):
        marks.append((s.t_hover_s, "hover"))
    if s.mission_accomplished and math.isfinite(s.t_accomplished_s):
        marks.append((s.t_accomplished_s, "accomplished"))
    marks = sorted((min(t, now), k) for t, k in marks)
    out = []
    for i, (t, k) in enumerate(marks):
        t_end = marks[i + 1][0] if i + 1 < len(marks) else now
        if t_end > t + 1e-9 or (i + 1 == len(marks) and t_end >= t):
            out.append((t, t_end, k))
    return out


def mission_lines(s: FrameSnapshot) -> List[str]:
    """Mission status lines shared by 2D and 3D views."""
    if s.mission_accomplished:
        return ["MISSION ACCOMPLISHED — target neutralized"]
    if s.phase == "tracking":
        return ["READY: drone waiting at start — press “Launch”" if s.tracking else "waiting for EKF to initialise…"]
    t_go = s.t_now_s - s.t_go_s
    head = ((f"GO +{t_go:5.1f} s: closed loop, EKF keeps tracking, following the latest prediction" if s.closed_loop else
             (f"GO +{t_go:5.1f} s: EKF frozen, following prediction (table ends +{s.t_end_s - s.t_go_s:.0f} s)"
              if not s.t_now_s >= s.t_end_s else
              f"GO +{t_go:5.1f} s: 60 s table used up -> following extrapolation + camera")) if s.phase == "go"
            else f"HOVER (+{t_go:.1f} s since Let's go)")
    if s.phase == "go" and s.arrived:
        head = f"ARRIVED at follow point +{s.t_arrive_pred_s:.2f} s after Let's go (stopped; Resume)"
    out = [head]
    if np.isfinite(s.d_true_now_m):
        fov = "—" if s.in_fov_now is None else ("YES" if s.in_fov_now else "no")
        frac = "" if not np.isfinite(s.fov_fraction) else f" ({100 * s.fov_fraction:.0f}% of time)"
        out.append(f"TRUE target: dist {s.d_true_now_m:6.1f} m (min {s.d_true_min_m:.1f})   in frame: {fov}{frac}")
    return out


def plan_visible(s: FrameSnapshot):
    """Return (P (n, 3), phase (n,)) of the plan truncated at s.plan_t_end_s (at least 2 rows), or (None, None)."""
    p = s.plan
    if p is None:
        return None, None
    n = max(int(np.searchsorted(p.t_s, s.plan_t_end_s, side="right")), 2)
    return p.p_enu[:n], p.phase[:n]


def drone_speed_line(s: FrameSnapshot) -> Optional[str]:
    """Format current drone speed: 3D |v|, horizontal, and vertical (m/s and km/h)."""
    if s.drone_vel is None:
        return None
    v = np.asarray(s.drone_vel, float)
    vh, vz = float(np.hypot(v[0], v[1])), float(v[2])
    sp = float(np.linalg.norm(v))
    return f"drone speed = {sp:5.2f} m/s ({3.6 * sp:5.1f} km/h)   horiz {vh:5.2f}   vert {vz:+5.2f} m/s"


def estimate_throttle_pct(pos: Optional[np.ndarray], vel: Optional[np.ndarray],
                          acc: Optional[np.ndarray] = None, v_ref_mps: float = 35.0,
                          a_max_mps2: float = 15.0) -> float:
    """Estimate multirotor throttle [0..100 %] from altitude, velocity, and optional acceleration."""
    if pos is None or vel is None:
        return math.nan
    p = np.asarray(pos, float)
    v = np.asarray(vel, float)
    if not (np.all(np.isfinite(p[:3])) and np.all(np.isfinite(v[:3]))):
        return math.nan
    speed = float(np.linalg.norm(v))
    if p[2] < 0.35 and speed < 0.35:
        return 0.0
    g = 9.81
    if acc is not None and np.all(np.isfinite(acc[:3])):
        a = np.asarray(acc, float)
        thrust_ratio = float(np.linalg.norm(np.array([a[0], a[1], a[2] + g]))) / g
    else:
        # Approximate thrust ratio from hover (1.0g) + climb + aerodynamic drag tilt
        vz_term = max(v[2], -5.0) * 0.06
        drag_term = 0.45 * (min(speed, 1.5 * v_ref_mps) / max(v_ref_mps, 1.0)) ** 2
        thrust_ratio = 1.0 + vz_term + drag_term
    # Map hover (1.0g) -> ~48 %, high-power sprint/climb (1.0 + a_max/g) -> 100 %
    max_ratio = max(1.0 + a_max_mps2 / g, 1.8)
    pct = 48.0 + 52.0 * (thrust_ratio - 1.0) / max(max_ratio - 1.0, 0.5)
    return float(np.clip(pct, 15.0, 100.0))


def infer_target_category(source_name: str, pos: Optional[np.ndarray], explicit: str = "") -> str:
    """Return NTDS target category ('AIR' or 'SRF') from explicit metadata, scenario name, or altitude."""
    if explicit in ("AIR", "SRF"):
        return explicit
    low = (source_name or "").lower()
    if any(k in low for k in ("air", "aircraft", "uav", "drone", "heli", "glide", "flyover", "weave", "intercept")):
        return "AIR"
    if pos is not None and len(pos) >= 3 and math.isfinite(float(pos[2])) and float(pos[2]) > 3.5:
        return "AIR"
    return "SRF"


def dashboard_values(s: FrameSnapshot) -> dict:
    """Compute mission dashboard metrics.
    flight_s: elapsed time since Let's go (NaN beforehand). Target telemetry uses latest ISAC measurement
    before Go (source = "isac"), and ground truth after Go if available (source = "truth", else NaN).
    dist_m: 2D horizontal distance to Base (ISAC station). speed_mps: |v| (horizontal if vU is missing)."""
    def norm(v):
        if v is None or not np.all(np.isfinite(v[:2])):
            return math.nan
        return float(np.linalg.norm(v if np.isfinite(v[2]) else v[:2]))
    flying = s.phase != "tracking"
    if flying:
        pos, vel, src = s.truth_now, s.truth_vel_now, "truth"
    else:
        pos, vel, src = s.meas_pos, s.meas_vel, "isac"
    base = s.base_enu if s.base_enu is not None else np.zeros(3)
    rel = None if pos is None else np.asarray(pos, float) - base
    return dict(flight_s=(s.t_now_s - s.t_go_s) if flying and np.isfinite(s.t_go_s) else math.nan,
                dist_m=float(np.hypot(*rel[:2])) if rel is not None and np.all(np.isfinite(rel[:2])) else math.nan,
                speed_mps=norm(vel), source=src, flying=flying, base_name=s.base_name,
                t_arrive_pred=s.t_arrive_pred_s, t_arrive_true=s.t_arrive_true_s,
                d_follow_pred=s.d_follow_pred_m, d_follow_true=s.d_follow_true_m)
