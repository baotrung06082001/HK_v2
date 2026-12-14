"""sim/bird_dataset.py -- procedural bird, hard-background, and drone+bird Gazebo video generator for reducing detector false positives.

Generates training and evaluation data to help the drone detector distinguish drones from flying birds
at small pixel sizes (~5-14 px). Pure Python + numpy (no gz/cv2 imports):

  * 10 procedural bird species (sparrow, swallow, starling, pigeon, crow, gull, hawk, eagle, heron, goose):
    body + head + tail as one model, each wing split into 2 articulated segments (inner/outer) as separate
    models so the recorder sets per-segment poses every frame: flapping (folding outer wing on upstroke),
    gliding (gull M-shape, hawk shallow V), bounding flight (sparrow wing tuck), and V-formations.
  * Diverse worlds: multiple sky presets (blue / overcast / haze / dusk / grey), clouds, power lines,
    varied ground colors, layered on top of sim/aircraft_dataset.world_sdf (buildings, trees, fields, roads).
  * 3 clip types: birds-only ("bird<species>_<view>_NN", hard negatives), drone + birds
    ("<aircraft>_birdmix<view>_NN", drone-only positive labels), and background-only ("bgonly_<view>_NN").

Each bird receives a unique label (BIRD_LABEL0 + slot) for the bounding-box camera so per-bird ground-truth
bboxes (_birds.csv) can be extracted to measure false positives on birds or support 2-class drone/bird training.
Drones retain AIRCRAFT_LABEL = 1.

Conventions match sim/aircraft_dataset: ENU world, FLU body frame, R = Rz(yaw) * Ry(pitch) * Rx(roll), pitch > 0 = nose down.
"""
from __future__ import annotations

import math
import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sim import aircraft_dataset as ds
from sim.gazebo_targets import rpy_to_R

FPS = ds.FPS
BIRD_LABEL0 = 100                 # bird bbox label: BIRD_LABEL0 + global slot
SLOTS_PER_SPECIES = 12
PARTS = ("body", "inL", "outL", "inR", "outR")
BIRD_PARK_Z = -800.0


# ------------------------------------------------------------------ species catalog
@dataclass(frozen=True)
class Species:
    name: str
    span_m: float                     # wingspan [m]
    len_m: float                      # beak-to-tail length [m]
    body_w: float                     # lateral body half-width [m]
    aspect: float                     # wing aspect ratio (span^2 / area)
    taper: float                      # tip chord / root chord
    sweep_out_deg: float              # outer-wing sweepback angle [deg]
    flap_hz: float
    flap_amp_deg: float
    glide_frac: float                 # fraction of time not flapping
    bounding: bool                    # tuck wings close to body when not flapping (bounding flight) instead of gliding
    speed: Tuple[float, float]        # m/s
    flock: Tuple[int, int]
    formation: str                    # "cluster" | "v" | "line"
    glide_in_deg: float = 3.0         # inner-wing dihedral angle during glide [deg]
    glide_out_deg: float = 0.0        # relative outer-wing dihedral angle during glide [deg]
    soar: bool = False                # circular thermal soaring
    neck: float = 0.0                 # extended neck length (fraction of len_m) -- goose
    legs: bool = False                # trailing legs -- heron
    body_rgb: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    head_rgb: Optional[Tuple[float, float, float]] = None
    wing_rgb: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    tip_rgb: Optional[Tuple[float, float, float]] = None


SPECIES: Dict[str, Species] = {s.name: s for s in (
    Species("sparrow", 0.23, 0.15, 0.030, 5.0, 0.70, 10, 13.0, 55, 0.35, True, (7, 11), (1, 12), "cluster",
            body_rgb=(0.45, 0.33, 0.22), wing_rgb=(0.40, 0.30, 0.20), tip_rgb=(0.28, 0.22, 0.16)),
    Species("swallow", 0.33, 0.18, 0.024, 7.5, 0.35, 30, 7.0, 45, 0.45, False, (8, 16), (1, 8), "cluster",
            body_rgb=(0.08, 0.09, 0.16), head_rgb=(0.35, 0.12, 0.08), wing_rgb=(0.07, 0.08, 0.13)),
    Species("starling", 0.38, 0.21, 0.036, 6.0, 0.45, 25, 10.0, 50, 0.20, False, (10, 18), (4, 12), "cluster",
            body_rgb=(0.12, 0.12, 0.13), wing_rgb=(0.13, 0.13, 0.14)),
    Species("pigeon", 0.65, 0.32, 0.060, 6.0, 0.55, 15, 6.0, 50, 0.15, False, (10, 20), (1, 12), "cluster",
            body_rgb=(0.50, 0.52, 0.56), head_rgb=(0.35, 0.38, 0.42), wing_rgb=(0.60, 0.62, 0.66),
            tip_rgb=(0.25, 0.25, 0.28)),
    Species("crow", 0.95, 0.46, 0.070, 6.0, 0.75, 8, 3.5, 40, 0.20, False, (8, 14), (1, 5), "cluster",
            body_rgb=(0.06, 0.06, 0.07), wing_rgb=(0.07, 0.07, 0.08)),
    Species("gull", 1.30, 0.55, 0.075, 9.0, 0.40, 28, 2.8, 35, 0.55, False, (8, 15), (1, 6), "cluster",
            glide_in_deg=14.0, glide_out_deg=-22.0,
            body_rgb=(0.92, 0.92, 0.92), wing_rgb=(0.66, 0.69, 0.73), tip_rgb=(0.10, 0.10, 0.10)),
    Species("hawk", 1.20, 0.52, 0.080, 6.0, 0.85, 5, 3.2, 35, 0.75, False, (8, 14), (1, 2), "cluster",
            glide_in_deg=8.0, glide_out_deg=4.0, soar=True,
            body_rgb=(0.42, 0.30, 0.20), head_rgb=(0.55, 0.45, 0.35), wing_rgb=(0.38, 0.27, 0.18),
            tip_rgb=(0.20, 0.15, 0.10)),
    Species("eagle", 2.00, 0.85, 0.120, 6.5, 0.85, 5, 2.2, 30, 0.85, False, (10, 16), (1, 1), "cluster",
            glide_in_deg=7.0, glide_out_deg=5.0, soar=True,
            body_rgb=(0.25, 0.17, 0.10), head_rgb=(0.90, 0.90, 0.88), wing_rgb=(0.22, 0.15, 0.09),
            tip_rgb=(0.12, 0.10, 0.08)),
    Species("heron", 1.70, 0.95, 0.070, 6.5, 0.80, 8, 2.3, 35, 0.20, False, (9, 13), (1, 3), "line",
            glide_in_deg=-4.0, glide_out_deg=-6.0, legs=True,
            body_rgb=(0.60, 0.62, 0.66), head_rgb=(0.85, 0.85, 0.85), wing_rgb=(0.55, 0.57, 0.62),
            tip_rgb=(0.20, 0.20, 0.22)),
    Species("goose", 1.60, 0.85, 0.110, 8.0, 0.55, 15, 3.0, 40, 0.05, False, (14, 20), (3, 12), "v",
            neck=0.28, body_rgb=(0.45, 0.40, 0.33), head_rgb=(0.08, 0.08, 0.08), wing_rgb=(0.42, 0.38, 0.32),
            tip_rgb=(0.25, 0.22, 0.20)),
)}


@dataclass(frozen=True)
class WingGeom:
    semi: float        # semi-span measured from shoulder
    L_in: float
    L_out: float
    c_root: float
    c_mid: float
    c_tip: float
    sweep_in: float    # rad
    sweep_out: float
    shoulder_x: float
    shoulder_z: float
    thick: float


def wing_geom(s: Species) -> WingGeom:
    semi = s.span_m / 2 - s.body_w
    c_mean = s.span_m / s.aspect
    c_root = 2 * c_mean / (1 + s.taper) * 1.05
    c_tip = c_root * s.taper
    L_in = 0.42 * semi
    c_mid = c_root + (c_tip - c_root) * 0.3
    return WingGeom(semi, L_in, semi - L_in, c_root, c_mid, c_tip, math.radians(4.0), math.radians(s.sweep_out_deg),
                    0.12 * s.len_m, 0.25 * s.body_w, max(0.06 * c_root, 0.003))


# ------------------------------------------------------------------ STL meshes
def _prism_tris(poly: np.ndarray, thick: float) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convex polygon (N, 2) in xy plane (CCW viewed from +z) -> closed prism of thickness thick."""
    n = len(poly)
    top = [np.array([x, y, thick / 2]) for x, y in poly]
    bot = [np.array([x, y, -thick / 2]) for x, y in poly]
    tris = []
    for i in range(1, n - 1):
        tris.append((top[0], top[i], top[i + 1]))
        tris.append((bot[0], bot[i + 1], bot[i]))
    for i in range(n):
        j = (i + 1) % n
        tris.append((bot[i], bot[j], top[j]))
        tris.append((bot[i], top[j], top[i]))
    return tris


def _ccw(poly: np.ndarray) -> np.ndarray:
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return poly if area > 0 else poly[::-1]


def stl_bytes(tris) -> bytes:
    out = [b"\0" * 80, struct.pack("<I", len(tris))]
    for a, b, c in tris:
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        nrm = nrm / ln if ln > 0 else nrm
        out.append(struct.pack("<12fH", *nrm, *a, *b, *c, 0))
    return b"".join(out)


def wing_polys(g: WingGeom) -> Dict[str, np.ndarray]:
    """Left-wing segment polygons in their local hinge frames (y outboard, x forward). Right wing mirrors y."""
    le0 = 0.35 * g.c_root
    le1 = le0 - g.L_in * math.tan(g.sweep_in)
    inner = np.array([[le0, 0.0], [le1, g.L_in], [le1 - g.c_mid, g.L_in], [le0 - g.c_root, 0.0]])
    # outer segment: origin at inner segment hinge (0, L_in), so local y starts at 0
    le2 = le1 - g.L_out * math.tan(g.sweep_out)
    tip_te = le2 - g.c_tip
    outer = np.array([[le1, 0.0], [le2, g.L_out * 0.92], [0.5 * (le2 + tip_te) - 0.1 * g.c_tip, g.L_out],
                      [tip_te, g.L_out * 0.9], [le1 - g.c_mid, 0.0]])
    return {"in": inner, "out": outer}


def tail_poly(s: Species) -> np.ndarray:
    L = 0.32 * s.len_m
    w = (0.10 if s.name not in ("swallow",) else 0.13) * s.span_m
    x0 = -0.28 * s.len_m
    if s.name == "swallow":                               # forked tail
        return np.array([[x0, s.body_w * 0.6], [x0 - L, w / 2], [x0 - 0.55 * L, 0.0], [x0 - L, -w / 2],
                         [x0, -s.body_w * 0.6]])
    return np.array([[x0, s.body_w * 0.6], [x0 - L, w / 2], [x0 - L * 1.02, 0.0], [x0 - L, -w / 2],
                     [x0, -s.body_w * 0.6]])


def write_meshes(out_dir: Path, s: Species) -> Dict[str, Path]:
    """Write left/right wing-segment and tail STL meshes -> {part_name: path}."""
    g = wing_geom(s)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    polys = wing_polys(g)
    for seg, poly in polys.items():
        for side, sy in (("L", 1.0), ("R", -1.0)):
            p = _ccw(poly * np.array([1.0, sy]))
            th = g.thick if seg == "in" else g.thick * 0.7
            path = out_dir / f"{s.name}_{seg}{side}.stl"
            path.write_bytes(stl_bytes(_prism_tris(p, th)))
            res[f"{seg}{side}"] = path
    path = out_dir / f"{s.name}_tail.stl"
    path.write_bytes(stl_bytes(_prism_tris(_ccw(tail_poly(s)), g.thick * 0.6)))
    res["tail"] = path
    return res


# ------------------------------------------------------------------ SDF
def _mat(rgb) -> str:
    c = " ".join(f"{min(max(x, 0.0), 1.0):.3f}" for x in rgb)
    return (f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse>"
            f"<specular>0.04 0.04 0.04 1</specular></material>")


def _vis(name: str, pose, geom: str, rgb) -> str:
    p = " ".join(f"{x:.4f}" for x in pose)
    return (f'<visual name="{name}"><pose>{p}</pose><cast_shadows>false</cast_shadows>'
            f"<geometry>{geom}</geometry>{_mat(rgb)}</visual>")


def _ell(rx, ry, rz) -> str:
    return f"<ellipsoid><radii>{rx:.4f} {ry:.4f} {rz:.4f}</radii></ellipsoid>"


def _mesh_geom(path: Path) -> str:
    return f"<mesh><uri>file://{path}</uri></mesh>"


def body_visuals(s: Species, meshes: Dict[str, Path]) -> List[str]:
    L, w = s.len_m, s.body_w
    head = s.head_rgb or s.body_rgb
    rx = 0.30 * L
    vis = [_vis("body", (0, 0, 0, 0, 0, 0), _ell(rx, w, w * 0.9), s.body_rgb)]
    r_head = 0.62 * w if s.name not in ("swallow", "sparrow", "starling") else 0.8 * w
    x_head = rx + 0.55 * r_head
    if s.neck > 0:
        nl = s.neck * L
        vis.append(_vis("neck", (rx + nl / 2, 0, 0.1 * w, 0, math.pi / 2, 0),
                        f"<cylinder><radius>{0.32 * w:.4f}</radius><length>{nl:.4f}</length></cylinder>", head))
        x_head = rx + nl + 0.4 * r_head
    vis.append(_vis("head", (x_head, 0, 0.15 * w, 0, 0, 0), f"<sphere><radius>{r_head:.4f}</radius></sphere>", head))
    vis.append(_vis("beak", (x_head + r_head * 1.1, 0, 0.1 * w, 0, math.pi / 2, 0),
                    f"<cylinder><radius>{0.18 * r_head:.4f}</radius><length>{0.9 * r_head:.4f}</length></cylinder>",
                    (0.75, 0.6, 0.2) if s.name in ("heron", "gull", "eagle") else (0.15, 0.13, 0.1)))
    vis.append(_vis("tail", (0, 0, 0.05 * w, 0, 0, 0), _mesh_geom(meshes["tail"]), s.wing_rgb))
    if s.legs:
        ll = 0.35 * L
        for k, y in enumerate((0.25 * w, -0.25 * w)):
            vis.append(_vis(f"leg{k}", (-rx - ll / 2 + 0.2 * rx, y, -0.3 * w, 0, math.pi / 2, 0),
                            f"<cylinder><radius>{max(0.06 * w, 0.004):.4f}</radius><length>{ll:.4f}</length></cylinder>",
                            (0.25, 0.22, 0.15)))
    return vis


def _model_xml(name: str, visuals: Sequence[str], label: int, park_xyz) -> str:
    p = " ".join(f"{x:.2f}" for x in park_xyz)
    return (f'    <model name="{name}"><static>false</static><pose>{p} 0 0 0</pose><link name="l">'
            f"<gravity>false</gravity><inertial><mass>0.1</mass></inertial>{''.join(visuals)}</link>"
            f'<plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{label}</label></plugin>'
            f"</model>\n")


def part_name(slot: int, part: str) -> str:
    return f"bird{slot:03d}_{part}"


def slot_park(slot: int) -> Tuple[float, float, float]:
    return (8.0 * (slot % 40), 30.0 + 8.0 * (slot // 40), BIRD_PARK_Z)


def bird_models_xml(species_slots: Sequence[Tuple[str, int]], mesh_dir: Path) -> str:
    """species_slots: [(species, global_slot)]. Each slot creates 5 models (body + 4 wing segments) sharing label BIRD_LABEL0 + slot."""
    parts = []
    meshes = {}
    for sp, slot in species_slots:
        s = SPECIES[sp]
        if sp not in meshes:
            meshes[sp] = write_meshes(mesh_dir, s)
        m = meshes[sp]
        label = BIRD_LABEL0 + slot
        park = slot_park(slot)
        parts.append(_model_xml(part_name(slot, "body"), body_visuals(s, m), label, park))
        tip = s.tip_rgb or s.wing_rgb
        for seg in ("in", "out"):
            for side in ("L", "R"):
                rgb = s.wing_rgb if seg == "in" else tip
                vis = [_vis("w", (0, 0, 0, 0, 0, 0), _mesh_geom(m[f"{seg}{side}"]), rgb)]
                parts.append(_model_xml(part_name(slot, f"{seg}{side}"), vis, label, park))
    return "".join(parts)


# ------------------------------------------------------------------ world
SKIES = {
    #        background            ambient              sun diffuse   gz <sky>
    "blue": ((0.70, 0.80, 0.92), (0.55, 0.55, 0.58), (0.75, 1.00), True),
    "overcast": ((0.78, 0.80, 0.82), (0.70, 0.70, 0.72), (0.35, 0.55), False),
    "haze": ((0.86, 0.88, 0.91), (0.68, 0.68, 0.70), (0.55, 0.80), False),
    "dusk": ((0.88, 0.72, 0.58), (0.50, 0.45, 0.42), (0.45, 0.70), False),
    "grey": ((0.56, 0.59, 0.62), (0.50, 0.50, 0.52), (0.30, 0.45), False),
}
GROUNDS = [(0.42, 0.48, 0.36), (0.55, 0.50, 0.38), (0.36, 0.42, 0.30), (0.62, 0.60, 0.52), (0.30, 0.34, 0.26),
           (0.50, 0.46, 0.42)]


@dataclass(frozen=True)
class WorldSpec:
    index: int
    seed: int
    sky: str
    species: Tuple[str, ...]
    ground: int
    n_clouds: int
    n_power: int


def extras_xml(w: WorldSpec, extent_m: float = 1500.0) -> str:
    rng = np.random.default_rng([w.seed, 77])
    out = []
    for i in range(w.n_clouds):
        x, y = rng.uniform(-2500, 2500, 2)
        z = rng.uniform(350, 1400)
        rx, ry, rz = rng.uniform(120, 520), rng.uniform(100, 420), rng.uniform(25, 110)
        g = rng.uniform(0.82, 1.0) if w.sky != "grey" else rng.uniform(0.6, 0.8)
        out.append(f'    <model name="cloud_{i}"><static>true</static><pose>{x:.1f} {y:.1f} {z:.1f} 0 0 '
                   f'{rng.uniform(0, math.pi):.2f}</pose><link name="l">'
                   + _vis("v", (0, 0, 0, 0, 0, 0), _ell(rx, ry, rz), (g, g, g * 1.01)) + "</link></model>\n")
    for i in range(w.n_power):                    # pole line + 3 wires (visual only)
        x0, y0 = rng.uniform(-extent_m * 0.8, extent_m * 0.8, 2)
        hd = rng.uniform(0, math.pi)
        span, n_pole, hp = rng.uniform(45, 70), int(rng.integers(5, 12)), rng.uniform(10, 18)
        c, s = math.cos(hd), math.sin(hd)
        vis = []
        for k in range(n_pole):
            px, py = k * span * c, k * span * s
            vis.append(_vis(f"p{k}", (px, py, hp / 2, 0, 0, 0),
                            f"<cylinder><radius>0.15</radius><length>{hp:.2f}</length></cylinder>", (0.35, 0.33, 0.3)))
            vis.append(_vis(f"x{k}", (px, py, hp - 0.4, 0, 0, hd),
                            "<box><size>0.15 2.4 0.15</size></box>", (0.35, 0.33, 0.3)))
        for k in range(n_pole - 1):
            for j, off in enumerate((-1.0, 0.0, 1.0)):
                mx, my = (k + 0.5) * span * c - off * s, (k + 0.5) * span * s + off * c
                vis.append(_vis(f"w{k}_{j}", (mx, my, hp - 0.25 - 0.6 * (j == 1), 0, math.pi / 2, hd),
                                f"<cylinder><radius>0.02</radius><length>{span:.2f}</length></cylinder>",
                                (0.12, 0.12, 0.12)))
        out.append(f'    <model name="power_{i}"><static>true</static><pose>{x0:.1f} {y0:.1f} 0 0 0 0</pose>'
                   f'<link name="l">{"".join(vis)}</link></model>\n')
    return "".join(out)


def species_slots(w: WorldSpec) -> List[Tuple[str, int]]:
    return [(sp, k * SLOTS_PER_SPECIES + j) for k, sp in enumerate(w.species) for j in range(SLOTS_PER_SPECIES)]


def world_sdf(w: WorldSpec, mesh_dir: Path) -> str:
    """World = aircraft_dataset.world_sdf (dedicated seed, bbox camera) + customized sky/ground + clouds, power lines, and birds."""
    base = ds.world_sdf(list(ds.AIRCRAFT.values()), seed=w.seed, bbox=True)
    bg, amb, _, use_sky = SKIES[w.sky]
    scene = (f"<scene>\n      <ambient>{amb[0]} {amb[1]} {amb[2]}</ambient>\n"
             f"      <background>{bg[0]} {bg[1]} {bg[2]}</background>\n"
             + ("      <sky></sky>\n" if use_sky else "") + "      <shadows>true</shadows>\n    </scene>")
    base, n = re.subn(r"<scene>.*?</scene>", scene, base, count=1, flags=re.S)
    assert n == 1
    g = GROUNDS[w.ground % len(GROUNDS)]
    gc = f"{g[0]} {g[1]} {g[2]} 1"
    base = base.replace("<ambient>0.42 0.48 0.36 1</ambient><diffuse>0.42 0.48 0.36 1</diffuse>",
                        f"<ambient>{gc}</ambient><diffuse>{gc}</diffuse>", 1)
    add = extras_xml(w) + bird_models_xml(species_slots(w), mesh_dir)
    anchor = '    <model name="ds_cam">'
    assert base.count(anchor) == 1
    return base.replace(anchor, add + anchor)


# ------------------------------------------------------------------ patrol camera trajectory (no-drone clips)
@dataclass(frozen=True)
class PatrolView:
    name: str
    alt: Tuple[float, float]
    pitch_deg: Tuple[float, float]        # > 0 = looking down
    bird_px: Tuple[float, float]          # apparent wingspan [px] (log-uniform)
    speed: Tuple[float, float] = (0.0, 12.0)


PATROL_VIEWS: Dict[str, PatrolView] = {v.name: v for v in (
    PatrolView("sky", (5, 60), (-35, -8), (6, 90)),
    PatrolView("level", (20, 120), (-6, 8), (6, 90)),
    PatrolView("down", (40, 160), (12, 45), (6, 90)),
    PatrolView("far", (15, 120), (-15, 10), (5, 24)),
    PatrolView("near", (10, 80), (-25, 6), (50, 360)),
    PatrolView("clutter", (6, 30), (-4, 8), (6, 70), (0.0, 6.0)),     # level view toward tree lines / buildings
)}
BG_VIEWS = ("sky", "level", "down", "clutter")
# drone + birds: aircraft_dataset views (small drone, comparable in apparent size to birds)
MIX_VIEWS = ("rearfar", "rearfarsky", "rear", "rearsky", "sidefrontfar", "rearhigh")


def patrol_camera(rng, view: PatrolView, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dt = 1.0 / FPS
    v0 = rng.uniform(*view.speed)
    speed = np.clip(v0 + ds.smooth_noise(rng, t, 0.3 * v0 + 0.3, 0.02, 0.1), 0.0, None)
    hdg = rng.uniform(-math.pi, math.pi) + np.cumsum(ds.smooth_noise(rng, t, 0.15, 0.02, 0.1)) * dt
    vz = ds.smooth_noise(rng, t, 0.8, 0.02, 0.1)
    vel = np.stack([speed * np.cos(hdg), speed * np.sin(hdg), vz], 1)
    pos = np.cumsum(vel, 0) * dt
    pos[:, :2] += rng.uniform(-700, 700, 2)
    pos[:, 2] += rng.uniform(*view.alt)
    pos[:, 2] = np.maximum(pos[:, 2], 3.0)
    yaw = hdg + rng.uniform(-math.pi, math.pi) * (rng.random() < 0.5) + ds.smooth_noise(rng, t, 0.5, 0.02, 0.12)
    pitch = math.radians(rng.uniform(*view.pitch_deg)) + ds.smooth_noise(rng, t, math.radians(4), 0.03, 0.2)
    shake = math.radians(0.15)
    yaw = yaw + ds.smooth_noise(rng, t, shake, 6, 14)
    pitch = pitch + ds.smooth_noise(rng, t, shake, 6, 14)
    roll = ds.smooth_noise(rng, t, math.radians(rng.uniform(2, 12)), 0.05, 0.3)
    return pos, np.stack([roll, pitch, yaw], 1)


# ------------------------------------------------------------------ birds: flocks + flapping
def _smooth_frame(cam_rpy: np.ndarray, dt: float, tau: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    return ds._lowpass_angle(cam_rpy[:, 2], dt, tau), ds._lowpass_angle(cam_rpy[:, 1], dt, tau)


def _dir_cam(az, el):
    """Unit direction in camera FLU frame (x forward, y left, z up); az > 0 = left, el > 0 = up."""
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def _rot_yaw_pitch(yaw: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """(N, 3, 3) = Rz(yaw) * Ry(pitch)."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    R = np.zeros((len(yaw), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = cy * cp, -sy, cy * sp
    R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = sy * cp, cy, sy * sp
    R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = -sp, 0.0, cp
    return R


def fx_px() -> float:
    return (ds.WIDTH / 2) / math.tan(math.radians(ds.FOV_H_DEG) / 2)


@dataclass
class BirdTrack:
    slot: int
    species: str
    pos: np.ndarray        # (N, 3) body origin
    rpy: np.ndarray        # (N, 3)
    theta_in: np.ndarray   # (N,) inner-wing dihedral [rad]
    phi_in: np.ndarray     # (N,) inner-wing sweepback [rad]
    theta_out: np.ndarray  # (N,) relative outer-wing dihedral [rad]
    phi_out: np.ndarray


def flap_schedule(rng, s: Species, t: np.ndarray):
    """-> theta_in, phi_in, theta_out, phi_out (N,) rad."""
    dt = 1.0 / FPS
    n = len(t)
    flap = np.zeros(n)
    k = 0
    mean_flap = 0.35 if s.bounding else 1.5
    mean_off = mean_flap * s.glide_frac / max(1 - s.glide_frac, 1e-3)
    state = rng.random() > s.glide_frac
    while k < n:
        d = rng.exponential(mean_flap if state else max(mean_off, 0.05))
        m = max(int(d * FPS), 3)
        flap[k:k + m] = 1.0 if state else 0.0
        k += m
        state = not state
    a = dt / (0.08 + dt)                                     # smooth mode transition ~0.08 s
    w = np.empty(n)
    w[0] = flap[0]
    for i in range(1, n):
        w[i] = w[i - 1] + a * (flap[i] - w[i - 1])
    f = s.flap_hz * rng.uniform(0.9, 1.1) * (1 + 0.05 * ds.smooth_noise(rng, t, 1.0, 0.1, 0.5))
    psi = rng.uniform(0, 2 * math.pi) + 2 * math.pi * np.cumsum(f) * dt
    A = math.radians(s.flap_amp_deg) * rng.uniform(0.85, 1.1)
    up = 0.5 + 0.5 * np.cos(psi)                             # ~1 during upstroke
    th_in = w * (math.radians(8) + A * np.sin(psi))
    th_out = w * (0.45 * A * np.sin(psi - 0.6))
    ph_in = w * math.radians(10) * up ** 2
    ph_out = w * math.radians(35) * up ** 2
    off = 1 - w
    if s.bounding:                                           # tuck wings close to body
        th_in += off * math.radians(-6)
        ph_in += off * math.radians(72)
        th_out += off * math.radians(-4)
        ph_out += off * math.radians(100)
    else:
        th_in += off * math.radians(s.glide_in_deg + rng.uniform(-2, 2))
        th_out += off * math.radians(s.glide_out_deg)
        ph_out += off * math.radians(6)
    return th_in, ph_in, th_out, ph_out


def formation_offsets(rng, s: Species, n: int) -> np.ndarray:
    """Relative flock member offsets in the heading frame (x forward, y left, z up) [m]."""
    S = s.span_m
    if n == 1:
        return np.zeros((1, 3))
    if s.formation == "v":
        out = [np.zeros(3)]
        for i in range(1, n):
            j, side = (i + 1) // 2, (1 if i % 2 else -1)
            out.append(np.array([-1.0 * S * j, side * 1.1 * S * j, rng.normal(0, 0.1 * S)]))
        return np.array(out) + rng.normal(0, 0.12 * S, (n, 3))
    if s.formation == "line":
        return np.array([[-2.5 * S * i, rng.normal(0, 0.8 * S), rng.normal(0, 0.4 * S)] for i in range(n)])
    spread = S * rng.uniform(2.0, 6.0) * n ** (1 / 3) if n > 3 else S * rng.uniform(1.2, 2.5)
    return rng.uniform(-1, 1, (n, 3)) * np.array([spread, spread, 0.5 * spread])


def make_group(rng, s: Species, n_birds: int, slots: Sequence[int], t: np.ndarray, cam_pos: np.ndarray,
               cam_rpy: np.ndarray, px_range: Tuple[float, float], near_uv: Optional[np.ndarray] = None,
               min_alt: float = 3.0) -> Optional[List[BirdTrack]]:
    """Create a flock crossing the camera FOV (placed in the smoothed camera frame). near_uv: (az, el) [rad] anchors near that direction."""
    dt = 1.0 / FPS
    n = len(t)
    T = t[-1] if n > 1 else 1.0
    yaw_s, pitch_s = _smooth_frame(cam_rpy, dt)
    R = _rot_yaw_pitch(yaw_s, pitch_s)
    hx, hy = math.radians(ds.FOV_H_DEG / 2), math.radians(ds.FOV_V_DEG / 2)
    for _ in range(30):
        px = math.exp(rng.uniform(math.log(px_range[0]), math.log(px_range[1])))
        r0 = s.span_m * fx_px() / px
        if near_uv is not None:
            az0 = near_uv[0] + rng.uniform(-0.12, 0.12) * hx
            el0 = near_uv[1] + rng.uniform(-0.12, 0.12) * hy
        else:
            az0, el0 = rng.uniform(-0.85, 0.85) * hx, rng.uniform(-0.8, 0.8) * hy
        sweep = rng.uniform(0.0, 1.1) * hx * rng.choice([-1, 1])
        az = az0 + sweep * (t / T - 0.5)
        el = el0 + rng.uniform(-0.4, 0.4) * hy * (t / T - 0.5)
        r = r0 * np.exp(rng.uniform(-0.5, 0.5) * (t / T - 0.5))
        rel = _dir_cam(az, el) * r[:, None]
        center = cam_pos + np.einsum("nij,nj->ni", R, rel)
        if center[:, 2].min() >= min_alt + s.span_m * 2 and r.min() > 1.2:
            break
    else:
        return None
    return tracks_along(rng, s, n_birds, slots, t, center, min_alt)


def tracks_along(rng, s: Species, n_birds: int, slots: Sequence[int], t: np.ndarray, center: np.ndarray,
                 min_alt: float = 3.0) -> List[BirdTrack]:
    """Generate tracks for n_birds flying along center trajectory (N, 3) [m] at FPS: heading, bank, formation, and flapping."""
    dt = 1.0 / FPS
    vel = np.gradient(center, dt, axis=0)
    vh = np.hypot(vel[:, 0], vel[:, 1])
    psi_free = rng.uniform(-math.pi, math.pi) + (rng.choice([-1, 1]) * rng.uniform(0.15, 0.4) * t if s.soar
                                                  else ds.smooth_noise(rng, t, 0.3, 0.02, 0.1))
    psi_v = np.arctan2(vel[:, 1], vel[:, 0])
    use_v = (np.median(vh) > 3.0) and not s.soar
    hdg = ds._lowpass_angle(psi_v if use_v else psi_free, dt, 0.4)
    offs = formation_offsets(rng, s, n_birds)
    tracks = []
    g = 9.81
    v_fly = rng.uniform(*s.speed)
    hdg_rate = np.gradient(np.unwrap(hdg), dt)
    for b in range(n_birds):
        c, sn = np.cos(hdg), np.sin(hdg)
        o = offs[b] + np.stack([ds.smooth_noise(rng, t, 0.4 * s.span_m, 0.05, 0.3) for _ in range(3)], 1)
        wpos = center + np.stack([o[:, 0] * c - o[:, 1] * sn, o[:, 0] * sn + o[:, 1] * c, o[:, 2]], 1)
        wpos[:, 2] = np.maximum(wpos[:, 2], min_alt)
        yaw = hdg + ds.smooth_noise(rng, t, math.radians(8 if s.span_m < 0.5 else 4), 0.1, 0.6)
        vz = np.gradient(wpos[:, 2], dt)
        pitch = -np.clip(np.arctan2(vz, max(v_fly, 1.0)), -0.35, 0.35) + ds.smooth_noise(rng, t, 0.05, 0.1, 0.5)
        roll = -np.clip(np.arctan(v_fly * hdg_rate / g), -0.9, 0.9) + ds.smooth_noise(
            rng, t, math.radians(15 if s.span_m < 0.5 else 6), 0.2, 1.0)
        th_in, ph_in, th_out, ph_out = flap_schedule(rng, s, t)
        # vertical bobbing synchronized with wingbeat (body rises on downstroke)
        wpos[:, 2] += 0.04 * s.span_m * np.gradient(-th_in, dt) / max(2 * math.pi * s.flap_hz, 1.0)
        tracks.append(BirdTrack(slots[b], s.name, wpos, np.stack([roll, pitch, yaw], 1), th_in, ph_in, th_out, ph_out))
    return tracks


def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _R_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def part_poses(tr: BirdTrack, k: int) -> List[Tuple[str, np.ndarray, Tuple[float, float, float]]]:
    """World poses of the 5 models belonging to one bird at frame k."""
    s = SPECIES[tr.species]
    g = wing_geom(s)
    Rb = rpy_to_R(*tr.rpy[k])
    p = tr.pos[k]
    out = [(part_name(tr.slot, "body"), p, tuple(tr.rpy[k]))]
    for side, sg in (("L", 1.0), ("R", -1.0)):
        sh = p + Rb @ np.array([g.shoulder_x, sg * s.body_w * 0.8, g.shoulder_z])
        Ri = Rb @ _Rz(sg * tr.phi_in[k]) @ _Rx(sg * tr.theta_in[k])
        out.append((part_name(tr.slot, f"in{side}"), sh, _R_to_rpy(Ri)))
        el = sh + Ri @ np.array([0.0, sg * g.L_in, 0.0])
        Ro = Ri @ _Rz(sg * tr.phi_out[k]) @ _Rx(sg * tr.theta_out[k])
        out.append((part_name(tr.slot, f"out{side}"), el, _R_to_rpy(Ro)))
    return out


def park_poses(slot: int):
    p = slot_park(slot)
    return [(part_name(slot, q), p, (0.0, 0.0, 0.0)) for q in PARTS]


# ------------------------------------------------------------------ clip plan
@dataclass(frozen=True)
class BirdClipSpec:
    stem: str
    kind: str                       # "bird" | "mix" | "bg"
    view: str
    seed: int
    world: int
    aircraft: str = ""              # mix
    species: Tuple[str, ...] = ()   # allowed species (first flock uses species[0])
    duration_s: float = 8.0


@dataclass
class BirdClip:
    spec: BirdClipSpec
    t: np.ndarray
    cam_pos: np.ndarray
    cam_rpy: np.ndarray
    birds: List[BirdTrack]
    ac: Optional[ds.Clip] = None
    sun_dir: Tuple[float, float, float] = (-0.5, 0.2, -0.9)
    sun_diffuse: float = 0.9
    meta: Dict[str, float] = field(default_factory=dict)


def generate(spec: BirdClipSpec, w: WorldSpec) -> BirdClip:
    rng = np.random.default_rng(spec.seed)
    n = int(round(spec.duration_s * FPS))
    t = np.arange(n) / FPS
    ac = None
    near = None
    if spec.kind == "mix":
        ac = ds.generate_clip(ds.ClipSpec(spec.aircraft, spec.view, 1, spec.seed, spec.duration_s))
        cam_pos, cam_rpy = ac.cam_pos, ac.cam_rpy
        px_range = (6.0, 80.0)
        # direction toward drone in the smoothed camera frame (used to place birds near the drone in image space)
        yaw_s, pitch_s = _smooth_frame(cam_rpy, 1.0 / FPS)
        R = _rot_yaw_pitch(yaw_s, pitch_s)
        d = np.einsum("nji,nj->ni", R, ac.ac_pos - cam_pos)
        near = np.stack([np.arctan2(d[:, 1], d[:, 0]), np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))], 1)
        sun_dir, sun_diff = ac.sun_dir, ac.sun_diffuse
    else:
        pv = PATROL_VIEWS[spec.view]
        cam_pos, cam_rpy = patrol_camera(rng, pv, t)
        px_range = pv.bird_px
        sun_el = math.radians(rng.uniform(15, 75))
        sun_az = rng.uniform(-math.pi, math.pi)
        sun_dir = (-math.cos(sun_el) * math.cos(sun_az), -math.cos(sun_el) * math.sin(sun_az), -math.sin(sun_el))
        lo, hi = SKIES[w.sky][2]
        sun_diff = float(rng.uniform(lo, hi))
    birds: List[BirdTrack] = []
    if spec.kind in ("bird", "mix"):
        free = {sp: [j for s2, j in species_slots(w) if s2 == sp] for sp in w.species}
        n_groups = 1 + int(rng.random() < 0.35) + int(rng.random() < 0.12)
        budget = 16
        for gi in range(n_groups):
            sp = spec.species[0] if gi == 0 else spec.species[int(rng.integers(len(spec.species)))]
            s = SPECIES[sp]
            nb = int(rng.integers(s.flock[0], s.flock[1] + 1))
            if px_range[0] >= 40:                              # close-up: cap flock size so birds do not overflow frame
                nb = min(nb, 3)
            nb = min(nb, len(free[sp]), budget)
            if nb <= 0:
                continue
            nu = None
            if near is not None and rng.random() < 0.45:
                nu = near[n // 2]
            grp = make_group(rng, s, nb, free[sp][:nb], t, cam_pos, cam_rpy, px_range, near_uv=nu)
            if grp is None:
                continue
            free[sp] = free[sp][nb:]
            budget -= nb
            birds += grp
    return BirdClip(spec, t, cam_pos, cam_rpy, birds, ac, sun_dir, sun_diff,
                    {"n_birds": len(birds), "n_species": len({b.species for b in birds})})


def make_worlds(n_worlds: int, base_seed: int = 3100) -> List[WorldSpec]:
    names = list(SPECIES)
    skies = list(SKIES)
    out = []
    for i in range(n_worlds):
        rng = np.random.default_rng([base_seed, i])
        sp = tuple(names[(3 * i + j) % len(names)] for j in range(3))
        out.append(WorldSpec(i, base_seed * 100 + i, skies[i % len(skies)], sp, int(rng.integers(len(GROUNDS))),
                             int(rng.integers(6, 30)), int(rng.integers(0, 5))))
    return out


def make_plan(worlds: Sequence[WorldSpec], n_bird: int = 16, n_mix: int = 12, n_bg: int = 5,
              duration_s: float = 8.0, base_seed: int = 3100) -> List[BirdClipSpec]:
    """Per world: n_bird bird clips (rotating primary species across the world's 3 species), n_mix drone+bird clips,
    and n_bg background-only clips.
    Naming: bird<species>_<view>_NN, <aircraft>_birdmix<view>_NN, bgonly_<view>_NN (NN increments globally per (model, view))."""
    bird_views = ("sky", "sky", "level", "down", "far", "far", "near")
    aircraft = list(ds.AIRCRAFT)
    counter: Dict[Tuple[str, str], int] = {}
    plan = []

    def nxt(model, view):
        counter[(model, view)] = counter.get((model, view), 0) + 1
        return counter[(model, view)]

    for w in worlds:
        rng = np.random.default_rng([base_seed, w.index, 5])
        for j in range(n_bird):
            sp = w.species[j % len(w.species)]
            v = bird_views[int(rng.integers(len(bird_views)))]
            order = (sp,) + tuple(x for x in w.species if x != sp)
            m = f"bird{sp}"
            plan.append(BirdClipSpec(f"{m}_{v}_{nxt(m, v):02d}", "bird", v,
                                     int(rng.integers(2**31)), w.index, species=order, duration_s=duration_s))
        for j in range(n_mix):
            a = aircraft[(w.index * n_mix + j) % len(aircraft)]
            v = MIX_VIEWS[int(rng.integers(len(MIX_VIEWS)))]
            sp = w.species[int(rng.integers(len(w.species)))]
            order = (sp,) + tuple(x for x in w.species if x != sp)
            vv = "birdmix" + v
            plan.append(BirdClipSpec(f"{a}_{vv}_{nxt(a, vv):02d}", "mix", v, int(rng.integers(2**31)), w.index,
                                     aircraft=a, species=order, duration_s=duration_s))
        for j in range(n_bg):
            v = BG_VIEWS[int(rng.integers(len(BG_VIEWS)))]
            plan.append(BirdClipSpec(f"bgonly_{v}_{nxt('bgonly', v):02d}", "bg", v, int(rng.integers(2**31)), w.index,
                                     duration_s=duration_s))
    return plan


def is_val(stem: str, frac_mod: int = 6) -> bool:
    """Deterministic video-level train/val split by stem (~1/6 validation)."""
    return zlib.crc32(stem.encode()) % frac_mod == 0


def bird_box_px(tr: BirdTrack, k: int, cam_pos, cam_rpy) -> Tuple[float, float, float, float]:
    """Approximate bbox (projecting body + wing extremal points) for sanity checks/tests; true bbox comes from the bounding-box camera."""
    s = SPECIES[tr.species]
    pts = [p for _, p, _ in part_poses(tr, k)]
    g = wing_geom(s)
    for name, p, rpy in part_poses(tr, k)[1:]:
        R = rpy_to_R(*rpy)
        sg = 1.0 if name.endswith("L") else -1.0
        L = g.L_in if "_in" in name else g.L_out
        pts.append(p + R @ np.array([0.0, sg * L, 0.0]))
    Rb = rpy_to_R(*tr.rpy[k])
    pts += [tr.pos[k] + Rb @ np.array([0.5 * s.len_m, 0, 0]), tr.pos[k] + Rb @ np.array([-0.6 * s.len_m, 0, 0])]
    uv = ds.project(np.array(pts), cam_pos, cam_rpy)
    if np.isnan(uv).any():
        return (math.nan,) * 4
    return float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())
