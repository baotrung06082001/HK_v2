"""gui/params.py — collect all user-editable parameters into a single immutable dataclass tree and form specs.

Dotted paths ("tracker.ctrv.sigma_a_mps2", "planner.offset_dx_m", ...) are shared by the form, CLI, and session;
`set_path` returns a new GuiSettings instance (dataclasses.replace) so the active configuration is never mutated in place.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Tuple

from core.ekf import TrackerConfig
from core.models import CTRVParams, CVParams
from core.optics import fov_from_ff_focal
from core.planner_api import PlannerParams, auto_cam_tilt_deg


# Drone dynamics fields (presets only overwrite these fields; follow offset, camera, horizon, and tau stay intact)
DYNAMIC_KEYS: Tuple[str, ...] = (
    "v_max_mps", "a_max_mps2", "vz_up_max_mps", "vz_dn_max_mps", "az_up_max_mps2", "az_dn_max_mps2", "j_max_mps3",
    "tilt_max_deg", "drag_per_m", "drag_lin_per_s", "thrust_acc_max_mps2", "yaw_rate_max_dps", "plan_margin", "cruise_throttle", "time_margin_s",
    "capture_vel_tol_mps", "n_scp", "n_app")
FPV_REF_TARGET_MPS = 20.0          # Default FPV preset reference: v_max = 2.5 * 20 = 50 m/s


def planner_preset(name: str, base: PlannerParams, target_speed_mps: float = FPV_REF_TARGET_MPS) -> PlannerParams:
    """Return base with dynamics fields replaced by the 'fpv' (racing quad) or 'standard' (camera drone) preset."""
    if name == "fpv":
        ref = PlannerParams.fpv(max(float(target_speed_mps), 10.0))
    elif name == "standard":
        ref = PlannerParams()
    else:
        raise ValueError(f"unknown preset: {name!r}")
    out = replace(base, **{k: getattr(ref, k) for k in DYNAMIC_KEYS})
    if name == "fpv":            # Aggressive pursuit: 100% peak margin, 95% cruise throttle, minimal time margin
        out = replace(out, plan_margin=1.0, cruise_throttle=0.95, time_margin_s=0.1)
    return out


# Default GUI planner settings: follow 30 m behind target at matching altitude, level camera,
# v_max = 40 m/s, a_max = 5.5 m/s^2, with remaining dynamics from the FPV preset.
GUI_PLANNER_DEFAULTS = dict(offset_dx_m=-30.0, offset_h_m=0.0, min_clear_over_car_m=0.0, v_max_mps=40.0, a_max_mps2=5.5,
                            cam_tilt_deg=0.0, approach_mode="direct_intcptv_1")


def _gui_planner_params() -> PlannerParams:
    """Internal GUI simulates an ideal drone (tracks setpoints with zero lag), so tau = 0;
    use tau_* > 0 for SITL/hardware with real latency. Defaults to FPV dynamics + GUI_PLANNER_DEFAULTS."""
    return replace(planner_preset("fpv", PlannerParams(tau_link_s=0.0, tau_dyn_s=0.0)), **GUI_PLANNER_DEFAULTS)


@dataclass(frozen=True)
class DroneStart:
    e_m: float = 5.0
    n_m: float = 5.0
    u_m: float = 5.0           # Relative to Origin alt0 (ENU Up)


@dataclass(frozen=True)
class TargetStart:
    """Simulated target initial state. GPS uses WGS84 with AMSL altitude (same datum as Origin).

    override_start = False keeps the start pose from the scenario file (ENU relative to Origin).
    v_max_mps acts as both the speed cap for the simulated target (actual speed = min(segment speed, v_max))
    and the predictor sigma reach cap (v_max * h). For non-sim sources (CSV/UDP/manual), it only caps predictor sigma."""

    override_start: bool = True        # GUI default: start at ENU (1200, 0, 100) m, psi = 180 deg, speed cap 14 m/s
    start_frame: str = "enu"           # "gps": use lat/lon/alt; "enu": use e/n/u (m relative to Origin)
    lat_deg: float = float("nan")      # NaN falls back to Origin when override is enabled
    lon_deg: float = float("nan")
    alt_amsl_m: float = float("nan")
    e_m: float = 1200.0                # NaN = 0 (Origin) when start_frame == "enu"
    n_m: float = 0.0
    u_m: float = 100.0
    psi_deg: float = 180.0             # ENU heading: 0 = East, 90 = North (CCW); 180 deg heads West toward BS / origin
    v_max_mps: float = 14.0
    speed_from_scenario: bool = False  # True: adopt scenario design speed on load; False: preserve user v_max across scenarios

    def __post_init__(self) -> None:
        if self.start_frame not in ("gps", "enu"):
            raise ValueError("start_frame must be 'gps' or 'enu'")


CAMERA_SENSOR_PX = (1440, 1080)     # Fixed camera sensor resolution (= sim/gazebo_model.CAMERA_WIDTH/HEIGHT)


def apply_cam_focal(settings: "GuiSettings") -> "GuiSettings":
    """Return settings with planner.fov_h_deg / fov_v_deg computed from cam_focal_ff_mm (FF diagonal equivalent)."""
    h, v = (round(x, 2) for x in fov_from_ff_focal(settings.cam_focal_ff_mm, *CAMERA_SENSOR_PX))
    if (h, v) == (settings.planner.fov_h_deg, settings.planner.fov_v_deg):
        return settings
    return replace(settings, planner=replace(settings.planner, fov_h_deg=h, fov_v_deg=v))


def apply_auto_cam(settings: "GuiSettings") -> "GuiSettings":
    """Return settings with planner.cam_tilt_deg = auto_cam_tilt_deg(target.v_max_mps, planner) when auto_cam_tilt is on."""
    if not settings.auto_cam_tilt:
        return settings
    g = auto_cam_tilt_deg(settings.target.v_max_mps, settings.planner)
    if g == settings.planner.cam_tilt_deg:
        return settings
    return replace(settings, planner=replace(settings.planner, cam_tilt_deg=g))


@dataclass(frozen=True)
class GuiSettings:
    tracker: TrackerConfig
    bias_sigma_pos_m: float = 0.5        # TrajectoryPredictor: unobservable bias floor added to reported sigma
    bias_sigma_vel_mps: float = 0.1
    target: TargetStart = field(default_factory=TargetStart)
    planner: PlannerParams = field(default_factory=_gui_planner_params)
    drone: DroneStart = field(default_factory=DroneStart)
    predict_rate_hz: float = 10.0        # Recompute rate for the 120-row prediction table (sim time)
    plan_rate_hz: float = 1.5            # Receding-horizon planning rate (1-2 Hz)
    sim_duration_s: float = 120.0        # 0 = scenario/source length; > 0: timeline end = t0 + duration
                                         # (shorter sim scenarios are extended straight at terminal speed)
    closed_loop: bool = False            # Default open-loop: after Let's go, freeze the 60 s prediction table (no EKF updates).
                                         # True = closed-loop: EKF keeps updating and planner tracks the latest prediction.
    follow_a_max_mps2: float = 3.0       # Follow / Zoom phase (after first rendezvous): gentle horizontal accel limit
    lock_approach: bool = True           # Open-loop: lock the approach trajectory to rendezvous without replanning
                                         # (core/mission.ApproachLock, shared by GUI and chase_node)
    auto_cam_tilt: bool = True           # Automatically compute fixed camera pitch from target.v_max_mps + offset + drag
                                         # on parameter changes (never changed mid-flight; manual pitch edit disables auto)
    # Full-frame equivalent camera focal length [mm] (35 mm -> FOV 52.6 deg x 40.7 deg on 1440x1080 sensor, diagonal match).
    # Drives planner.fov_h_deg and planner.fov_v_deg. Editable in GUI: Drone > Camera.
    cam_focal_ff_mm: float = 35.0
    stop_at_arrival: bool = False        # "Auto-pause": pause simulation at the follow-point breakpoint (default unchecked)
    after_approach: str = "follow"       # Post-breakpoint behavior (core/behavior.py): "follow" | "last_phase"

    @classmethod
    def default(cls, root: Path) -> "GuiSettings":
        return apply_auto_cam(apply_cam_focal(cls(tracker=gui_tracker_config(root))))


def gui_tracker_config(root: Path) -> TrackerConfig:
    """Always enable automatic motion-model selection (CV / CA / CTRV) in the GUI regardless of the YAML `model` key."""
    return replace(TrackerConfig.from_yaml(root / "configs" / "tracker_default.yaml"), model="auto")


# ------------------------------------------------------------------ path accessors
def _pred_default(parent: Any, head: str) -> Any:
    """`pred_ctrv`/`pred_cv` may be None (sharing Q with the filter): clone from filter params when edited."""
    base = getattr(parent, head[len("pred_"):])
    return replace(base) if isinstance(base, (CTRVParams, CVParams)) else base


def get_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        nxt = getattr(obj, part)
        if nxt is None and part.startswith("pred_"):
            nxt = _pred_default(obj, part)
        obj = nxt
    return obj


def set_path(obj: Any, path: str, value: Any) -> Any:
    head, _, rest = path.partition(".")
    if not rest:
        return replace(obj, **{head: value})
    child = getattr(obj, head)
    if child is None:
        child = _pred_default(obj, head)
    return replace(obj, **{head: set_path(child, rest, value)})


# ------------------------------------------------------------------ form specifications
@dataclass(frozen=True)
class ParamSpec:
    path: str
    label: str
    lo: float
    hi: float
    step: float
    dec: int
    group: str
    models: Optional[Tuple[str, ...]] = None     # None = always shown; ("ctrv",) = shown only for that model
    tip: str = ""
    scale: float = 1.0                           # Displayed value = scale * stored value (e.g., -1: negative pitch = down)


G_QF = "Q — tracking filter"
G_QP = "Q — open-loop 60 s prediction (driver intent)"
G_R = "R — BS measurement noise"
G_G = "Gating & bias floor"

G_AUTO = "Automatic model selection (CV / CA / CTRV)"

TRACKER_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec("tracker.auto.cv.sigma_a_mps2", "CV  σ_a  [m/s²]", 0.01, 20, 0.05, 2, G_QF, None,
              "keep small: CV must be 'tight' on straight roads to win the likelihood test"),
    ParamSpec("tracker.auto.ca.sigma_j_mps3", "CA  σ_j  [m/s³]", 0.05, 50, 0.1, 2, G_QF, None, "1σ of Δa after 1 s"),
    ParamSpec("tracker.auto.ctrv.sigma_a_mps2", "CTRV  σ_a  [m/s²]", 0.01, 20, 0.05, 2, G_QF, None, "1σ of longitudinal Δv after 1 s"),
    ParamSpec("tracker.auto.ctrv.sigma_alpha_rad_s2", "CTRV  σ_α  [rad/s²]", 0.001, 2, 0.005, 3, G_QF, None, "1σ of Δω after 1 s"),
    ParamSpec("tracker.auto.tau_switch_s", "mean time between switches  [s]", 0.5, 120, 0.5, 1, G_AUTO, None,
              "Markov prior: larger = model changes need more evidence"),
    ParamSpec("tracker.auto.hysteresis", "switch hysteresis  (Δμ)", 0.0, 0.9, 0.05, 2, G_AUTO, None,
              "switch only when the new model's probability exceeds the active one by this much"),
    ParamSpec("tracker.pred_cv.sigma_a_mps2", "CV  σ_a  [m/s²]", 0.05, 20, 0.1, 2, G_QP),
    ParamSpec("tracker.pred_ca.sigma_j_mps3", "CA  σ_j  [m/s³]", 0.05, 50, 0.1, 2, G_QP),
    ParamSpec("tracker.pred_ca.tau_a_s", "CA  τ_a (acceleration decay)  [s]", 0.2, 60, 0.5, 1, G_QP, None,
              "Singer model: predicted acceleration decays as e^(−t/τ) instead of growing a·t²/2"),
    ParamSpec("tracker.pred_ctrv.sigma_a_mps2", "CTRV  σ_a  [m/s²]", 0.05, 20, 0.1, 2, G_QP),
    ParamSpec("tracker.pred_ctrv.sigma_alpha_rad_s2", "CTRV  σ_α  [rad/s²]", 0.001, 2, 0.01, 3, G_QP),
    ParamSpec("tracker.pred_ctrv.sigma_start_mps2", "CTRV  σ_start  [m/s²]", 0.0, 20, 0.5, 2, G_QP, None,
              "heading uncertainty when departing from standstill"),
    ParamSpec("tracker.ekf.r_pos_scale", "× position variance", 0.05, 1000, 0.5, 2, G_R, None,
              ">1: do not fully trust the position σ reported by the BS"),
    ParamSpec("tracker.ekf.r_vel_scale", "× velocity variance", 0.05, 1000, 0.5, 2, G_R),
    ParamSpec("tracker.ekf.r_pos_floor_m", "position σ floor  [m]", 0.0, 50, 0.1, 2, G_R, None, "added in quadrature to R"),
    ParamSpec("tracker.ekf.r_vel_floor_mps", "velocity σ floor  [m/s]", 0.0, 10, 0.05, 2, G_R),
    ParamSpec("tracker.ekf.gate_prob", "gating P(χ² ≤ threshold)", 0.9, 0.999999, 0.001, 6, G_G),
    ParamSpec("bias_sigma_pos_m", "unobservable position bias  [m]", 0.0, 20, 0.1, 2, G_G, None,
              "added to the σ of the prediction table (slow bias, clock skew)"),
    ParamSpec("bias_sigma_vel_mps", "velocity bias  [m/s]", 0.0, 5, 0.05, 2, G_G),
)

G_APPROACH = "Algorithms"
# Control algorithm selector (Settings -> Mission): (key, label)
APPROACH_MODES: Tuple[Tuple[str, str], ...] = (
    ("direct_intcptv_1", "DI_v1 (Direct Intercept v1)"),
    ("dnb", "DnB — Direct and Break (Direct min-time no-brake -> LAST_PHASE)"),
    ("uti", "UtI — U-turn & Intercept (From behind no-brake -> LAST_PHASE)"),
    ("dnbr", "DnBR — Direct & Break Recon (Direct min-time -> Follow & film)"),
    ("utr", "UtR — U-turn & Recon (From behind -> Follow & film)"),
)

PLANNER_SPECS: Tuple[ParamSpec, ...] = (
    ParamSpec("planner.offset_dx_m", "dx  (ahead of target > 0)  [m]", -200, 200, 1.0, 1, "Follow offset (target FLU frame)", None,
              "dx < 0: follow behind"),
    ParamSpec("planner.offset_dy_m", "dy  (left of target > 0)  [m]", -200, 200, 1.0, 1, "Follow offset (target FLU frame)"),
    ParamSpec("planner.offset_h_m", "h  (above target, < 0 = below)  [m]", -300, 300, 1.0, 1, "Follow offset (target FLU frame)",
              None, "negative h (drone below the target, e.g. birds) also needs a negative min clearance"),
    ParamSpec("planner.min_clear_over_car_m", "min clearance above target  [m]", -300, 300, 1.0, 1,
              "Follow offset (target FLU frame)", None, "hard limit U_drone ≥ U_target + this; negative allows flying below"),
    ParamSpec("planner.safe_dist_m", "d_min (3-D distance to target)  [m]", 0.5, 200, 0.5, 1, "Follow offset (target FLU frame)",
              None, "the drone never plans closer than this to the (predicted) target; Zoom is limited by it too"),
    ParamSpec("planner.behind_window_s", "turn-around done before rendezvous  [s]", 0.0, 30.0, 0.5, 1, G_APPROACH, None,
              "'UtI' / 'UtR' only: during this last part of the approach the drone must already be behind the target\n"
              "and flying in its direction (5 s: KSISR head-on in Gazebo braked at ~14 instead of ~35 m/s²)"),
    ParamSpec("planner.direct_miss_lost_s", "miss recovery after bbox lost  [s]", 0.05, 5.0, 0.05, 2, G_APPROACH, None,
              "'DI_v1' only: if the target bounding box is lost longer than Δt without collision,\n"
              "execute Fallback Recovery (Miss Recovery Arc / resume path) to re-acquire and re-engage"),
    ParamSpec("planner.direct_n_pn", "direct PN navigation constant  N", 2.0, 8.0, 0.1, 1, G_APPROACH, None,
              "'DI_v1' only: 3D Proportional Navigation gain N once the target is detected and confirmed (~200 m)"),
    ParamSpec("planner.v_max_mps", "v_max (horizontal)  [m/s]", 1, 120, 1.0, 1, "Limits & rates", None,
              "also limited by drag + tilt/thrust: see 'effective limits' below"),
    ParamSpec("planner.a_max_mps2", "a_max (horizontal)  [m/s²]", 0.5, 60, 0.5, 1, "Limits & rates", None,
              "also limited by max tilt: a_h ≤ g·tan(tilt)"),
    ParamSpec("planner.horizon_s", "planning horizon  [s]", 5, 30, 1.0, 0, "Limits & rates", None, "first 10–20 s of the prediction"),
    ParamSpec("planner.tilt_max_deg", "max tilt (pitch/roll)  [°]", 5, 79, 1.0, 0, "Limits & rates", None, "caps horizontal acceleration: |a_h| ≤ (g + a_z)·tan(tilt)"),
    ParamSpec("planner.j_max_mps3", "jerk max  [m/s³]", 1, 300, 1.0, 1, "Limits & rates"),
    ParamSpec("planner.vz_up_max_mps", "climb rate max  [m/s]", 0.5, 40, 0.5, 1, "Limits & rates"),
    ParamSpec("planner.vz_dn_max_mps", "descent rate max  [m/s]", 0.5, 40, 0.5, 1, "Limits & rates"),
    ParamSpec("planner.yaw_rate_max_dps", "yaw rate max  [°/s]", 10, 1000, 10, 0, "Limits & rates"),
    ParamSpec("planner.drag_per_m", "drag coefficient c_d  [1/m]", 0.0, 0.05, 0.0005, 4, "Airframe (sets the top speed)", None,
              "a_drag = (c_lin + c_d·|v|)·v; top speed ≈ √(g·tan(tilt)/c_d) when c_lin = 0. 0 = no drag (unrealistic)"),
    ParamSpec("planner.drag_lin_per_s", "linear drag c_lin  [1/s]", 0.0, 1.0, 0.002, 4, "Airframe (sets the top speed)", None,
              "linear part of a_drag = (c_lin + c_d·|v|)·v (rotor H-force ∝ ω·v). 0 = quadratic drag only"),
    ParamSpec("planner.thrust_acc_max_mps2", "thrust-to-weight ratio  (0 = unlimited)", 0.0, 15, 0.1, 2,
              "Airframe (sets the top speed)", None, "max thrust / weight; must be > 1. Racing quads: 4–8, camera quads: 2–3",
              scale=1.0 / 9.80665),
    ParamSpec("planner.cruise_throttle", "cruise throttle  [% of top speed]", 20, 100, 1, 0, "Airframe (sets the top speed)", None,
              "cruise speed = this × top speed (top speed = min(v_max, drag-limited speed)); v_max is a separate hard cap",
              scale=100.0),
    ParamSpec("planner.plan_margin", "peak throttle  [% of accel/tilt/thrust/jerk]", 20, 100, 1, 0, "Airframe (sets the top speed)",
              None, "share of the acceleration, tilt, thrust, jerk and climb limits used when accelerating, braking or turning",
              scale=100.0),
    ParamSpec("planner.tau_link_s", "τ link (residual)  [s]", 0.0, 2.0, 0.05, 2, "Delay compensation", None, "target is evaluated at t + τ; EKF already compensates measurement delay"),
    ParamSpec("planner.tau_dyn_s", "τ drone dynamics  [s]", 0.0, 2.0, 0.05, 2, "Delay compensation", None, "0 for the ideal simulated drone"),
    ParamSpec("planner.cam_tilt_deg", "camera pitch  (− = down)  [°]", -90, 90, 1.0, 1, "Camera", None,
              "optical axis vs. the HORIZON with the gimbal on (0 = level: the + of the camera view sits on the horizon),\n"
              "vs. the body x axis with a fixed camera; negative = pointing down (stored as cam_tilt_deg = −pitch)", scale=-1.0),
    ParamSpec("cam_focal_ff_mm", "focal length (full-frame equiv.)  [mm]", 8, 400, 5.0, 1, "Camera", None,
              "35 mm-equivalent focal length (diagonal match, 1440×1080 sensor). Sets both FOVs below.\n"
              "35 mm ≈ 53°×41°, 50 mm ≈ 38°×29°, 85 mm ≈ 23°×17°, 135 mm ≈ 15°×11° (horizontal × vertical)"),
    ParamSpec("planner.fov_h_deg", "FOV horizontal  [°]", 1, 160, 1.0, 1, "Camera", None,
              "computed from the focal length (read-only)"),
    ParamSpec("planner.fov_v_deg", "FOV vertical  [°]", 1, 160, 1.0, 1, "Camera", None,
              "computed from the focal length (read-only)"),
    ParamSpec("planner.fov_sigma_k", "keep k·σ ellipse in frame  (k)", 0.0, 4.0, 0.25, 2, "Camera"),
    ParamSpec("plan_rate_hz", "planning rate  [Hz]", 0.2, 5, 0.25, 2, "Limits & rates"),
    ParamSpec("follow_a_max_mps2", "a_max while following / zooming  [m/s²]", 0.5, 30, 0.5, 1, "Limits & rates", None,
              "after the first rendezvous (Gazebo): gentle horizontal acceleration so the fixed camera tilts little"),
    ParamSpec("predict_rate_hz", "prediction rate  [Hz]", 1, 30, 1.0, 0, "Limits & rates"),
    ParamSpec("drone.e_m", "E  [m]", -5000, 5000, 5.0, 1, "Drone start position (ENU; moves the drone until Let's go)"),
    ParamSpec("drone.n_m", "N  [m]", -5000, 5000, 5.0, 1, "Drone start position (ENU; moves the drone until Let's go)"),
    ParamSpec("drone.u_m", "U  [m]", -500, 3000, 1.0, 1, "Drone start position (ENU; moves the drone until Let's go)"),
)

MODEL_LABELS = {"cv": "CV  [pE, pN, vE, vN]", "ca": "CA  [pE, pN, vE, vN, aE, aN]", "ctrv": "CTRV  [pE, pN, v, ψ, ω]"}
