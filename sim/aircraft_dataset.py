"""sim/aircraft_dataset.py -- pure Python + numpy generator for Gazebo aircraft detector training videos.

Generates multi-model aircraft video scenarios at 60 fps, 1440x1080, 35 mm full-frame equivalent lens
(52.6 deg x 40.7 deg, core/optics.py), across multiple viewpoints focused on rear-aspect pursuit.
Output filename format: <model>_<view>_<NN>.mp4.

This module does NOT import gz/cv2: it generates SDFs (visual-only models + procedural world),
aircraft trajectories, chasing camera trajectories, and pinhole projections.
The Gazebo runner (gz-transport + video encoding) lives in scripts/gen_aircraft_videos.py.

Conventions: Gazebo ENU world (x = E, y = N, z = U); body FLU frame (+x nose); Gazebo pose
R = Rz(yaw) * Ry(pitch) * Rx(roll) (pitch > 0 = nose down, roll > 0 = right wing down).
Gazebo camera looks along sensor +x, with +y left and +z up.
Viewing angles (az, el) are measured in the aircraft's low-pass filtered heading frame:
az = 0 is directly behind, az > 0 shifts the camera to the aircraft's LEFT, and el > 0 places
the camera above the aircraft (looking down).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.optics import fov_from_ff_focal
from sim.gazebo_targets import MODELS_DIR, _model, flatten_visuals, model_config, rpy_to_R

FPS = 60
WIDTH, HEIGHT = 1440, 1080
FOCAL_FF_MM = 35.0
FOV_H_DEG, FOV_V_DEG = fov_from_ff_focal(FOCAL_FF_MM, WIDTH, HEIGHT)      # 52.6 deg x 40.7 deg
WORLD = "aircraft_ds"
CAMERA_TOPIC = "aircraft_ds/camera/image"
BBOX_TOPIC = "aircraft_ds/bbox"            # bounding-box camera (--relabel mode): AnnotatedAxisAligned2DBox_V
AIRCRAFT_LABEL = 1
PARK_Z = -500.0                                  # inactive aircraft parked underground (out of frame)
PX4_MODELS = Path.home() / "PX4-Autopilot" / "Tools" / "simulation" / "gz" / "models"
ARDU_MODELS = Path.home() / "ardupilot_gazebo" / "models"


# ------------------------------------------------------------------ aircraft catalog
@dataclass(frozen=True)
class Aircraft:
    name: str                 # identifier used in output video filenames
    kind: str                 # "copter" | "plane"
    span_m: float             # largest horizontal dimension (used to compute range from pixel size)
    dims_m: Tuple[float, float, float]   # approximate bounding box (length x, width y, height z) around aim point
    repo_model: Optional[str] = None     # model already present in sim/gazebo/models
    px4_model: Optional[str] = None      # PX4 model (visuals flattened into a single link)
    skip: Tuple[str, ...] = ()
    aim: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # geometric center in model frame
    speed: Tuple[float, float] = (2.0, 14.0)          # m/s


AIRCRAFT: Dict[str, Aircraft] = {a.name: a for a in (
    Aircraft("iris", "copter", 0.55, (0.55, 0.55, 0.2), repo_model="target_iris"),
    Aircraft("x500", "copter", 0.75, (0.7, 0.7, 0.3), px4_model="x500_base", aim=(0, 0, 0.0)),
    Aircraft("omnicopter", "copter", 0.55, (0.5, 0.5, 0.5), px4_model="omnicopter"),
    Aircraft("tailsitter", "copter", 2.14, (0.55, 2.14, 0.4), px4_model="quadtailsitter",
             aim=(0, 0, 0.4), speed=(2.0, 12.0)),
    Aircraft("vtol", "plane", 2.14, (1.2, 2.14, 0.35), repo_model="target_vtol", speed=(12.0, 24.0)),
    Aircraft("tiltrotor", "plane", 2.14, (1.2, 2.14, 0.35), px4_model="tiltrotor", speed=(10.0, 22.0)),
    Aircraft("cessna", "plane", 1.0, (0.9, 1.0, 0.3), repo_model="target_cessna", speed=(12.0, 24.0)),
    Aircraft("zephyr", "plane", 1.53, (0.8, 1.53, 0.15), repo_model="target_zephyr", speed=(12.0, 22.0)),
    Aircraft("shahed129", "plane", 16.0, (8.0, 16.0, 2.16), repo_model="target_shahed129", speed=(14.0, 35.0)),
    Aircraft("mohajer2", "plane", 3.80, (2.91, 3.80, 0.88), repo_model="target_mohajer2", speed=(14.0, 30.0)),
    Aircraft("ababil1", "plane", 3.25, (2.98, 3.25, 0.89), repo_model="target_ababil1", speed=(14.0, 35.0)),
    Aircraft("shahed171", "plane", 12.0, (4.60, 12.0, 1.03), repo_model="target_shahed171", speed=(14.0, 40.0)),
    Aircraft("shahed107", "plane", 3.00, (2.60, 3.00, 0.63), repo_model="target_shahed107", speed=(14.0, 32.0)),
    Aircraft("shahed136", "plane", 2.54, (3.56, 2.54, 0.58), repo_model="target_shahed136", speed=(14.0, 35.0)),
)}


def entity_name(a: Aircraft) -> str:
    return f"ac_{a.name}"


def write_px4_models(out_dir: Path, aircraft: Sequence[Aircraft] = tuple(AIRCRAFT.values()),
                     px4_dir: Path = PX4_MODELS) -> List[Path]:
    """Convert PX4 models into visual-only ds_<name> models (single link, no gravity/collisions/plugins);
    meshes remain referenced via model://<px4>/..."""
    out = []
    for a in aircraft:
        if not a.px4_model:
            continue
        src = Path(px4_dir) / a.px4_model / "model.sdf"
        vis = flatten_visuals(src, a.px4_model, 0.0, a.skip)
        body = []
        for v in vis:
            ET.indent(v, space="  ", level=3)
            body.append("      " + ET.tostring(v, encoding="unicode").rstrip())
        name = f"ds_{a.name}"
        d = Path(out_dir) / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "model.sdf").write_text(_model(name, f"Aircraft {a.name}: flattened visuals from PX4 model://{a.px4_model} "
                                                  "(sim/aircraft_dataset.py, auto-generated)", body))
        (d / "model.config").write_text(model_config(name, f"{a.name} -- visual-only (PX4 {a.px4_model})"))
        out.append(d)
    return out


def model_uri(a: Aircraft) -> str:
    return f"model://{a.repo_model}" if a.repo_model else f"model://ds_{a.name}"


def resource_paths(gen_models_dir: Path) -> List[str]:
    return [str(gen_models_dir), str(MODELS_DIR), str(ARDU_MODELS), str(PX4_MODELS)]


# ------------------------------------------------------------------ world (seeded procedural background)
def _box(name: str, pose, size, rgb, emissive: float = 0.0) -> str:
    c = " ".join(f"{x:.3f}" for x in rgb)
    return (f'    <model name="{name}"><static>true</static><pose>{" ".join(f"{x:.3f}" for x in pose)}</pose>'
            f'<link name="l"><visual name="v"><geometry><box><size>{size[0]:.2f} {size[1]:.2f} {size[2]:.2f}</size></box>'
            f'</geometry><material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual></link></model>\n')


def _tree(name: str, x: float, y: float, h: float, r: float, rgb) -> str:
    c = " ".join(f"{v:.3f}" for v in rgb)
    return (f'    <model name="{name}"><static>true</static><pose>{x:.2f} {y:.2f} 0 0 0 0</pose><link name="l">'
            f'<visual name="t"><pose>0 0 {h * 0.3:.2f} 0 0 0</pose><geometry><cylinder><radius>{r * 0.15:.2f}</radius>'
            f'<length>{h * 0.6:.2f}</length></cylinder></geometry><material><ambient>0.3 0.2 0.1 1</ambient>'
            f'<diffuse>0.3 0.2 0.1 1</diffuse></material></visual>'
            f'<visual name="c"><pose>0 0 {h * 0.7:.2f} 0 0 0</pose><geometry><sphere><radius>{r:.2f}</radius></sphere>'
            f'</geometry><material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material></visual></link></model>\n')


def world_sdf(aircraft: Sequence[Aircraft], seed: int = 0, extent_m: float = 1500.0,
              n_fields: int = 60, n_trees: int = 500, n_buildings: int = 160, bbox: bool = False,
              fov_h_deg: Optional[float] = None, clip_near_m: float = 0.05, clip_far_m: float = 4000.0,
              ground_m: Optional[float] = None) -> str:
    """Lockstep world with physics step = 1/FPS (one step per frame), free camera 'ds_cam', and all aircraft
    parked underground.
    When bbox=True, adds a 2D visible-only bounding-box camera matching the RGB camera pose/FOV/resolution
    and tags every aircraft with AIRCRAFT_LABEL via gz-sim-label-system, keeping the exact same scene seed.
    Optional fov_h_deg (defaults to FOV_H_DEG = 35 mm FF), clip_near_m/clip_far_m, and ground_m (defaults to
    6 * extent_m) override camera FOV, clipping planes, and flat ground plane size."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / FPS
    parts = []
    greens = [(0.33, 0.45, 0.25), (0.42, 0.52, 0.3), (0.5, 0.48, 0.3), (0.55, 0.5, 0.38), (0.3, 0.38, 0.22),
              (0.6, 0.58, 0.45), (0.38, 0.42, 0.33)]
    for i in range(n_fields):
        x, y = rng.uniform(-extent_m, extent_m, 2)
        sx, sy = rng.uniform(80, 400, 2)
        col = np.clip(np.array(greens[rng.integers(len(greens))]) * rng.uniform(0.85, 1.15), 0, 1)
        parts.append(_box(f"field_{i}", (x, y, 0.02 + 0.001 * i, 0, 0, rng.uniform(0, math.pi)), (sx, sy, 0.02), col))
    for i in range(8):                                   # roads
        x, y = rng.uniform(-extent_m, extent_m, 2)
        parts.append(_box(f"road_{i}", (x, y, 0.12, 0, 0, rng.uniform(0, math.pi)), (2 * extent_m, 8, 0.02),
                          (0.25, 0.25, 0.27)))
    for i in range(n_trees):
        x, y = rng.uniform(-extent_m, extent_m, 2)
        h = rng.uniform(5, 16)
        parts.append(_tree(f"tree_{i}", x, y, h, h * rng.uniform(0.2, 0.35),
                           np.clip(np.array((0.15, 0.32, 0.12)) * rng.uniform(0.7, 1.4), 0, 1)))
    for i in range(n_buildings):
        x, y = rng.uniform(-extent_m, extent_m, 2)
        sx, sy, sz = rng.uniform(8, 40), rng.uniform(8, 40), rng.uniform(4, 45)
        g = rng.uniform(0.45, 0.85)
        col = np.clip(np.array((g, g * rng.uniform(0.9, 1.05), g * rng.uniform(0.85, 1.05))), 0, 1)
        parts.append(_box(f"bldg_{i}", (x, y, sz / 2, 0, 0, rng.uniform(0, math.pi)), (sx, sy, sz), col))
    planes = []
    for k, a in enumerate(aircraft):
        label = (f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label">'
                 f'<label>{AIRCRAFT_LABEL}</label></plugin>') if bbox else ""
        planes.append(f'    <include><uri>{model_uri(a)}</uri><name>{entity_name(a)}</name>'
                      f'<pose>{25.0 * k:.1f} 0 {PARK_Z:.1f} 0 0 0</pose>{label}</include>\n')
    fov = math.radians(FOV_H_DEG if fov_h_deg is None else fov_h_deg)
    ground = 6 * extent_m if ground_m is None else ground_m
    bbox_sensor = f"""
        <sensor name="ds_bbox" type="boundingbox_camera">
          <topic>{BBOX_TOPIC}</topic>
          <camera>
            <box_type>2d</box_type>
            <horizontal_fov>{fov:.7f}</horizontal_fov>
            <image><width>{WIDTH}</width><height>{HEIGHT}</height></image>
            <clip><near>{clip_near_m:g}</near><far>{clip_far_m:g}</far></clip>
          </camera>
          <always_on>1</always_on>
          <update_rate>{FPS}</update_rate>
        </sensor>""" if bbox else ""
    return f"""<?xml version="1.0" ?>
<!-- AUTO-GENERATED by sim/aircraft_dataset.py (seed {seed}). Lockstep: max_step_size = 1/{FPS} s, camera {FPS} Hz. -->
<sdf version="1.9">
  <world name="{WORLD}">
    <physics name="frame" type="ignore">
      <max_step_size>{dt + 1e-9:.9f}</max_step_size>
      <real_time_factor>0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <scene>
      <ambient>0.55 0.55 0.58</ambient>
      <background>0.7 0.8 0.92</background>
      <sky></sky>
      <shadows>true</shadows>
    </scene>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 500 0 0 0</pose>
      <diffuse>0.9 0.9 0.88 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <direction>-0.5 0.2 -0.9</direction>
    </light>
    <model name="ground"><static>true</static><link name="l"><visual name="v">
      <geometry><plane><normal>0 0 1</normal><size>{ground:.0f} {ground:.0f}</size></plane></geometry>
      <material><ambient>0.42 0.48 0.36 1</ambient><diffuse>0.42 0.48 0.36 1</diffuse></material></visual></link></model>
{''.join(parts)}{''.join(planes)}    <model name="ds_cam">
      <pose>0 0 50 0 0 0</pose>
      <link name="cam_link">
        <gravity>false</gravity>
        <inertial><mass>0.01</mass><inertia><ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <sensor name="ds_camera" type="camera">
          <topic>{CAMERA_TOPIC}</topic>
          <camera>
            <horizontal_fov>{fov:.7f}</horizontal_fov>
            <image><width>{WIDTH}</width><height>{HEIGHT}</height><format>R8G8B8</format></image>
            <clip><near>{clip_near_m:g}</near><far>{clip_far_m:g}</far></clip>
            <noise><type>gaussian</type><mean>0</mean><stddev>0.006</stddev></noise>
          </camera>
          <always_on>1</always_on>
          <update_rate>{FPS}</update_rate>
          <visualize>0</visualize>
        </sensor>{bbox_sensor}
      </link>
    </model>
  </world>
</sdf>
"""


# ------------------------------------------------------------------ views
@dataclass(frozen=True)
class View:
    name: str
    az_deg: Tuple[float, float]       # azimuth range [deg] (0 = rear, > 0 = left)
    el_deg: Tuple[float, float]       # camera elevation relative to aircraft [deg] (> 0 = camera above)
    mirror: bool = False              # randomly flip azimuth sign (left/right)
    px_range: Tuple[float, float] = (12.0, 260.0)   # projected span_m [px], log-uniform start/end of clip
    r_min_m: Optional[float] = None   # minimum range [m]; None = max(3 * span, 2 m)
    track_err: float = 0.4            # slow tracking-error amplitude (fraction of half FOV)
    r_max_m: float = 180.0            # max camera distance [m]; raised for far-range views


_CLOSE = dict(px_range=(220.0, 1300.0), r_min_m=0.5, track_err=0.12)   # "rearclose*" views
_FAR = dict(px_range=(12.0, 140.0), r_min_m=None, r_max_m=2400.0, track_err=0.45)  # long-range tiny-target views (~12-140 px)
VIEWS: Dict[str, View] = {v.name: v for v in (
    View("rear", (-10, 10), (-6, 10)),
    View("rearhigh", (-15, 15), (15, 40)),
    View("rearlow", (-15, 15), (-35, -12)),
    View("rearleft", (25, 55), (-10, 20)),
    View("rearright", (-55, -25), (-10, 20)),
    View("side", (70, 110), (-10, 20), mirror=True),
    View("front", (150, 210), (-10, 20)),
    View("top", (-30, 30), (60, 82)),
    View("bottom", (-30, 30), (-82, -60)),
    # Sky-background views: camera below aircraft looking up 8-30 deg (half vertical FOV 20.3 deg)
    # so the ground stays near the bottom edge or out of frame
    View("rearsky", (-12, 12), (-25, -8)),
    View("rearleftsky", (25, 55), (-30, -8)),
    View("rearrightsky", (-55, -25), (-30, -8)),
    View("sidesky", (70, 110), (-30, -8), mirror=True),
    View("frontsky", (150, 210), (-30, -8)),
    # Rear near-level views with small elevation offsets
    View("rearlevel", (-8, 8), (-3, 3)),
    View("rearabove", (-8, 8), (3, 12)),
    View("rearbelow", (-8, 8), (-12, -3)),
    # Close-range rear views: span 220-1300 px (iris: r ~ 3.6 -> 0.6 m), slight angular offsets,
    # tighter tracking error (large target, may still clip frame edges)
    View("rearclose", (-5, 5), (-4, 4), **_CLOSE),
    View("rearcloseabove", (-6, 6), (4, 14), **_CLOSE),
    View("rearclosebelow", (-6, 6), (-14, -4), **_CLOSE),
    View("rearcloseleft", (6, 16), (-6, 8), **_CLOSE),
    View("rearcloseright", (-16, -6), (-6, 8), **_CLOSE),
    # Dead-center rear close view: fixed az = el = 0; image offset comes only from tracking error,
    # vibration, camera roll, and heading lag during turns
    View("rearclosecenter", (0, 0), (0, 0), **_CLOSE),
    # Far-range tiny-target views (~8.5-130 px span, up to 3.2 km for large UAVs like shahed129/shahed171)
    View("rearfar", (-12, 12), (-6, 12), **_FAR),
    View("rearfarsky", (-15, 15), (-25, -8), **_FAR),
    View("rearfarhigh", (-20, 20), (10, 28), **_FAR),
    View("sidefrontfar", (40, 175), (-18, 18), mirror=True, **_FAR),
)}
REAR_CLOSE = ("rearclose", "rearcloseabove", "rearclosebelow", "rearcloseleft", "rearcloseright", "rearclosecenter")
REAR_NEAR_LEVEL = ("rearlevel", "rearabove", "rearbelow", "rear")
FAR_VIEWS = ("rearfar", "rearfarsky", "rearfarhigh", "sidefrontfar")
SKY_VIEWS = ("rearsky", "rearleftsky", "rearrightsky", "sidesky", "frontsky", "rearlow", "bottom")
# Clips per model by view (36 total): 29/36 (~81%) rear; 16/36 (~44%) rear near-level |el| <= 12 deg;
# 14/36 (~39%) sky background (el <= -8 deg)
DEFAULT_PLAN: Dict[str, int] = {"rearlevel": 4, "rearabove": 4, "rearbelow": 4, "rear": 4,
                                "rearsky": 4, "rearlow": 2, "rearleftsky": 2, "rearrightsky": 2,
                                "rearleft": 1, "rearright": 1, "rearhigh": 1, "sidesky": 2, "side": 1,
                                "frontsky": 1, "front": 1, "top": 1, "bottom": 1}
CLOSE_PLAN: Dict[str, int] = {v: 4 for v in REAR_CLOSE}          # --plan close (seed offset +500; append new views at end to preserve seeds)
FAR_PLAN: Dict[str, int] = {v: 4 for v in FAR_VIEWS}             # --plan far (seed offset +1000)
PLANS: Dict[str, Tuple[Dict[str, int], int]] = {
    "default": (DEFAULT_PLAN, 0),
    "close": (CLOSE_PLAN, 500),
    "far": (FAR_PLAN, 1000),
}


@dataclass
class ClipSpec:
    aircraft: str
    view: str
    index: int
    seed: int
    duration_s: float = 12.0

    @property
    def stem(self) -> str:
        return f"{self.aircraft}_{self.view}_{self.index:02d}"


def make_plan(aircraft: Sequence[str], plan: Dict[str, int] = DEFAULT_PLAN, duration_s: float = 12.0,
              base_seed: int = 2026, seed_offset: int = 0) -> List[ClipSpec]:
    clips = []
    names = list(AIRCRAFT)
    for k0, a in enumerate(aircraft):
        ai = names.index(a) if a in names else k0     # seed by index in AIRCRAFT so --models filtering preserves seeds
        for vi, (v, n) in enumerate(plan.items()):
            for k in range(n):
                clips.append(ClipSpec(a, v, k + 1, base_seed * 100_000 + ai * 1000 + seed_offset + vi * 20 + k, duration_s))
    return clips


# ------------------------------------------------------------------ smooth random signals
def smooth_noise(rng: np.random.Generator, t: np.ndarray, amp: float, f_lo: float, f_hi: float, n: int = 3) -> np.ndarray:
    """Sum of n random-frequency sinusoids in [f_lo, f_hi] Hz with peak amplitude <= amp."""
    out = np.zeros_like(t)
    w = rng.uniform(0.3, 1.0, n)
    w = w / w.sum()
    for k in range(n):
        out += w[k] * np.sin(2 * math.pi * rng.uniform(f_lo, f_hi) * t + rng.uniform(0, 2 * math.pi))
    return amp * out


def _lowpass_angle(x: np.ndarray, dt: float, tau: float) -> np.ndarray:
    y = np.empty_like(x)
    y[0] = x[0]
    a = dt / (tau + dt)
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * math.remainder(x[i] - y[i - 1], 2 * math.pi)
    return y


# ------------------------------------------------------------------ trajectory
@dataclass
class Clip:
    spec: ClipSpec
    t: np.ndarray                     # (N,)
    ac_pos: np.ndarray                # (N, 3) model origin (ENU)
    ac_rpy: np.ndarray                # (N, 3)
    cam_pos: np.ndarray               # (N, 3)
    cam_rpy: np.ndarray               # (N, 3)
    range_m: np.ndarray               # (N,) camera-to-aircraft-center distance
    sun_dir: Tuple[float, float, float] = (-0.5, 0.2, -0.9)
    sun_diffuse: float = 0.9
    meta: Dict[str, float] = field(default_factory=dict)


def _px_to_range(a: Aircraft, px: float) -> float:
    fx = (WIDTH / 2) / math.tan(math.radians(FOV_H_DEG) / 2)
    return a.span_m * fx / px


def generate_clip(spec: ClipSpec) -> Clip:
    a, v = AIRCRAFT[spec.aircraft], VIEWS[spec.view]
    rng = np.random.default_rng(spec.seed)
    dt = 1.0 / FPS
    n = int(round(spec.duration_s * FPS))
    t = np.arange(n) * dt
    g = 9.81

    # --- aircraft: smooth speed, turn rate, and climb rate
    v_lo, v_hi = a.speed
    hover = a.kind == "copter" and rng.random() < 0.2
    v0 = rng.uniform(0.3, 2.0) if hover else rng.uniform(v_lo, v_hi)
    speed = np.clip(v0 + smooth_noise(rng, t, 0.25 * v0 + 0.5, 0.02, 0.12), 0.2 if hover else 0.6 * v_lo, v_hi * 1.15)
    w_max = (0.25 if a.kind == "plane" else 0.35) * (1.0 if spec.view.startswith("rear") else 0.6)
    omega = rng.uniform(-0.3, 0.3) * w_max + smooth_noise(rng, t, w_max, 0.02, 0.15)
    vz = smooth_noise(rng, t, rng.uniform(0.3, 2.5), 0.02, 0.1)
    psi = rng.uniform(-math.pi, math.pi) + np.cumsum(omega) * dt
    vel = np.stack([speed * np.cos(psi), speed * np.sin(psi), vz], 1)
    pos = np.cumsum(vel, 0) * dt

    # --- range: apparent size from View.px_range (default 12..260 px, log-uniform), varying smoothly over the clip
    px_a, px_b = np.exp(rng.uniform(math.log(v.px_range[0]), math.log(v.px_range[1]), 2))
    r_a, r_b = _px_to_range(a, px_a), _px_to_range(a, px_b)
    # close views: keep camera >= half fuselage length + 0.3 m from center to avoid clipping inside long aircraft
    r_min = max(3.0 * a.span_m, 2.0) if v.r_min_m is None else max(v.r_min_m, 0.5 * max(a.dims_m) + 0.3)
    r_a, r_b = np.clip([r_a, r_b], r_min, v.r_max_m)
    s = 0.5 - 0.5 * np.cos(math.pi * t / t[-1]) if n > 1 else np.zeros(n)
    rng_m = np.exp(np.log(r_a) + (np.log(r_b) - np.log(r_a)) * s) * (1 + smooth_noise(rng, t, 0.06, 0.05, 0.3))

    # --- viewing angles
    az0 = rng.uniform(*v.az_deg) * (rng.choice([-1, 1]) if v.mirror else 1)
    el0 = rng.uniform(*v.el_deg)
    span_az = 0.25 * (v.az_deg[1] - v.az_deg[0])
    span_el = 0.25 * (v.el_deg[1] - v.el_deg[0])
    az = np.radians(az0 + smooth_noise(rng, t, span_az, 0.03, 0.15))
    el = np.radians(np.clip(el0 + smooth_noise(rng, t, span_el, 0.03, 0.15), -85, 85))

    # --- altitude: keep camera >= 3 m and aircraft >= 8 m above ground
    rel_z = rng_m * np.sin(el)
    alt0 = rng.uniform(15, 120)
    z_ac = alt0 + pos[:, 2]
    need = np.maximum(8.0 - z_ac, 3.0 - (z_ac + rel_z)).max()
    alt_shift = max(need, 0.0)
    pos[:, 2] = z_ac + alt_shift
    pos[:, :2] += rng.uniform(-500, 500, 2)

    # --- aircraft attitude
    acc = np.gradient(vel, dt, axis=0)
    c, sn = np.cos(psi), np.sin(psi)
    a_fwd = acc[:, 0] * c + acc[:, 1] * sn
    a_lat = -acc[:, 0] * sn + acc[:, 1] * c                  # > 0 = left
    if a.kind == "copter":
        pitch = np.arctan2(a_fwd + 0.0245 * speed ** 2, g)    # drag balance: 12 m/s ~ 20 deg
        roll = -np.arctan2(a_lat, g)
        yaw = psi if not hover else psi + smooth_noise(rng, t, 0.5, 0.02, 0.08)
    else:
        gamma = np.arctan2(vz, speed)
        pitch = -gamma - math.radians(3.0)
        roll = -np.arctan(speed * omega / g)
        yaw = psi
    ac_rpy = np.stack([roll, pitch, yaw], 1)

    # --- camera: low-pass heading frame (chaser lags during turns)
    hdg = _lowpass_angle(psi, dt, 1.0)
    aim_w = np.array([rpy_to_R(*r) @ np.array(a.aim) for r in ac_rpy])
    tgt = pos + aim_w
    ch, sh = np.cos(hdg), np.sin(hdg)
    off_f = -rng_m * np.cos(el) * np.cos(az)                 # along heading (negative = behind)
    off_l = rng_m * np.cos(el) * np.sin(az)                  # to the left
    off = np.stack([off_f * ch - off_l * sh, off_f * sh + off_l * ch, rng_m * np.sin(el)], 1)
    cam = tgt + off
    d = tgt - cam
    cam_yaw = np.arctan2(d[:, 1], d[:, 0])
    cam_pitch = np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1]))
    # tracking error (target off-center) + body vibration + camera roll
    hx, hy = math.radians(FOV_H_DEG / 2), math.radians(FOV_V_DEG / 2)
    e_yaw = smooth_noise(rng, t, v.track_err * hx, 0.03, 0.25) + smooth_noise(rng, t, math.radians(0.15), 6, 14)
    e_pitch = smooth_noise(rng, t, v.track_err * hy, 0.03, 0.25) + smooth_noise(rng, t, math.radians(0.15), 6, 14)
    cam_roll = smooth_noise(rng, t, math.radians(rng.uniform(2, 12)), 0.05, 0.3)
    cam_rpy = np.stack([cam_roll, cam_pitch + e_pitch, cam_yaw + e_yaw], 1)

    # --- lighting
    sun_el = math.radians(rng.uniform(20, 75))
    sun_az = rng.uniform(-math.pi, math.pi)
    sun_dir = (-math.cos(sun_el) * math.cos(sun_az), -math.cos(sun_el) * math.sin(sun_az), -math.sin(sun_el))
    return Clip(spec, t, pos, ac_rpy, cam, cam_rpy, np.linalg.norm(d, axis=1), sun_dir,
                float(rng.uniform(0.6, 1.0)),
                {"az0_deg": az0, "el0_deg": el0, "range_a_m": float(r_a), "range_b_m": float(r_b),
                 "speed0_mps": float(v0), "hover": float(hover)})


# ------------------------------------------------------------------ projection (approximate bbox for metadata)
def camera_K() -> np.ndarray:
    fx = (WIDTH / 2) / math.tan(math.radians(FOV_H_DEG) / 2)
    return np.array([[fx, 0, WIDTH / 2], [0, fx, HEIGHT / 2], [0, 0, 1.0]])


def project(points_w: np.ndarray, cam_pos: np.ndarray, cam_rpy: Sequence[float]) -> np.ndarray:
    """World points (M, 3) -> pixels (M, 2) [u right, v down]; points behind camera -> NaN."""
    R = rpy_to_R(*cam_rpy)
    pc = (np.asarray(points_w) - cam_pos) @ R                 # sensor FLU frame: x forward, y left, z up
    K = camera_K()
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 2] - K[0, 0] * pc[:, 1] / pc[:, 0]
        vv = K[1, 2] - K[1, 1] * pc[:, 2] / pc[:, 0]
    uv = np.stack([u, vv], 1)
    uv[pc[:, 0] <= 1e-6] = np.nan
    return uv


def approx_bbox(a: Aircraft, ac_pos: np.ndarray, ac_rpy: Sequence[float], cam_pos: np.ndarray,
                cam_rpy: Sequence[float]) -> Tuple[float, float, float, float]:
    """Clipped bbox (x1, y1, x2, y2) [px] of the dims_m box around the aim point (looser than true silhouette bbox)."""
    L, W, H = a.dims_m
    corners = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    R = rpy_to_R(*ac_rpy)
    pw = ac_pos + (corners + np.array(a.aim)) @ R.T
    uv = project(pw, cam_pos, cam_rpy)
    if np.isnan(uv).any():
        return (math.nan,) * 4
    x1, y1 = np.clip(uv.min(0), 0, [WIDTH, HEIGHT])
    x2, y2 = np.clip(uv.max(0), 0, [WIDTH, HEIGHT])
    return float(x1), float(y1), float(x2), float(y2)
