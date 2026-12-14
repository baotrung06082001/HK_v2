"""sim/terrain_themes.py -- procedural terrain themes (TerrainSpec.theme) complementing sim/terrain_gen.py.

  rural      : countryside (default; terrain_gen unmodified, this module is a no-op)
  hills      : low forested hills; ground + treetop elevation <= 50 m
  urban      : low-rise city (buildings <= 24 m) on a street grid
  industrial : industrial park (warehouses, storage tanks, smokestacks, container yards)
  military   : military airbase (runways, hangars, barracks, control tower, radars, vehicles, fences)

All generated objects are visual-only (no collisions). BASE apron, scenario paths, and (for hills) roads stay flat at z = 0.
Dependencies: numpy / cv2 only. ENU coordinates [m].
"""
from __future__ import annotations

import math
import re

import numpy as np

SEED_THEMES = {1: "rural", 2: "hills", 3: "urban", 4: "industrial", 5: "military"}
THEMES = tuple(SEED_THEMES.values())

HILL_MAX_M = 34.0           # max ground peak; trees on hills <= HILL_TREE_MAX_M -> total <= 50 m
HILL_TREE_MAX_M = 16.0
HILL_MAX_TREES = 130_000     # cap tree count to keep Gazebo frame rate comparable to seed 1
URBAN_R_M = 1500.0
INDUSTRIAL_R_M = 1300.0
MILITARY_BOX = (-1100.0, -700.0, 1100.0, 900.0)     # x0, y0, x1, y1 (surrounding BASE apron)
RUNWAY = (-800.0, 480.0, 800.0, 530.0)
RUNWAY2 = (-800.0, 635.0, 800.0, 685.0)
# 5 workshop footprints around BASE in sim/gazebo/worlds/chase.sdf: (E, N, width_E, width_N, height); verified by tests
WORKSHOPS = ((35.0, 28.0, 14.0, 8.0, 7.5), (-42.0, 35.0, 12.0, 9.0, 9.0), (48.0, -32.0, 15.0, 10.0, 6.5),
             (-38.0, -40.0, 11.0, 7.0, 8.0), (18.0, -58.0, 13.0, 6.0, 5.5))
TOWER_DECK_M = 12.5         # control tower roof deck height at BASE (military); R=2.5 m radome reaches 15 m total
TOWER_HALF_M = 9.0          # half-width of square roof deck
TOWER_SPAWN_HALF_M = 8.5    # drones spawned with |E|, |N| <= this value are lifted onto the roof deck

MATERIALS = {       # additional OBJ materials (sRGB 0..1)
    "concrete": (0.62, 0.62, 0.60), "metal": (0.70, 0.72, 0.74), "rust": (0.55, 0.30, 0.18),
    "brick": (0.60, 0.32, 0.24), "glass": (0.30, 0.42, 0.55), "white": (0.90, 0.90, 0.88),
    "red": (0.75, 0.12, 0.10), "blue": (0.12, 0.30, 0.62), "green": (0.15, 0.45, 0.25),
    "yellow": (0.85, 0.65, 0.10), "olive": (0.30, 0.33, 0.18), "tan": (0.62, 0.55, 0.38),
    "dark": (0.13, 0.14, 0.13), "jet": (0.52, 0.55, 0.59), "jet2": (0.41, 0.44, 0.49), "jet_dark": (0.23, 0.25, 0.29),
    "canopy": (0.07, 0.12, 0.21), "tire": (0.06, 0.06, 0.06), "olive_dark": (0.18, 0.21, 0.11),
    "olive_light": (0.43, 0.47, 0.31), "sand": (0.68, 0.60, 0.42), "orange": (0.92, 0.42, 0.05),
    "wood": (0.47, 0.33, 0.19), "earth": (0.36, 0.34, 0.21),
}
C_CITY = (0.55, 0.54, 0.52)
C_LOT = (0.60, 0.58, 0.55)
C_PARK = (0.33, 0.48, 0.22)
C_BASE_GRASS = (0.44, 0.46, 0.28)
C_APRON = (0.64, 0.64, 0.62)
C_RUNWAY = (0.22, 0.22, 0.24)
C_MARK = (0.92, 0.92, 0.90)
C_YELLOW = (0.88, 0.70, 0.12)


def zone_mask(theme: str, x, y) -> np.ndarray:
    """Area claimed by the theme (excludes rivers/lakes, villages, and fields)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if theme == "urban":
        return np.hypot(x, y) < URBAN_R_M
    if theme == "industrial":
        return np.hypot(x, y) < INDUSTRIAL_R_M
    if theme == "military":
        x0, y0, x1, y1 = MILITARY_BOX
        return (x > x0) & (x < x1) & (y > y0) & (y < y1)
    return np.zeros(np.broadcast(x, y).shape, bool)


def _grid_lines(theme: str):
    """(x_step, y_step, street_width, avenue_width) for urban / industrial street grids."""
    return (96.0, 76.0, 9.0, 16.0) if theme == "urban" else (230.0, 180.0, 12.0, 18.0)


def draw_roads(theme: str, draw_poly, road: np.ndarray, spec, paths=()) -> None:
    """Overlay theme roads onto the road mask (draw_poly = terrain_gen._draw_poly)."""
    def line(a, b, w):
        t = np.linspace(0, 1, max(2, int(math.dist(a, b) / 20)))[:, None]
        draw_poly(road, spec, np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * t, w)

    if theme in ("urban", "industrial"):
        R = URBAN_R_M if theme == "urban" else INDUSTRIAL_R_M
        R = min(R, spec.half_m)
        sx, sy, w, wm = _grid_lines(theme)
        for step, vertical in ((sx, True), (sy, False)):
            for k in range(-int(R / step), int(R / step) + 1):
                c = (k + 0.5) * step
                if abs(c) >= R:
                    continue
                e = math.sqrt(R * R - c * c)
                a, b = ((c, -e), (c, e)) if vertical else ((-e, c), (e, c))
                line(a, b, wm if k % 4 == 0 else w)
    elif theme == "military":
        c = -spec.half_m + (np.arange(road.shape[0]) + 0.5) * spec.grid_m
        road[zone_mask(theme, *np.meshgrid(c, c[::-1]))] = 0      # remove rural/through roads crossing the airbase
        for p in paths:                                          # keep scenario vehicle paths
            draw_poly(road, spec, np.asarray(p, float)[:, :2], 9.0)
        x0, y0, x1, y1 = (v * 0.94 for v in MILITARY_BOX)
        for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)),
                     ((x0, -220.0), (x1, -220.0)), ((-300.0, y0), (-300.0, RUNWAY[1] - 60)),
                     ((300.0, y0), (300.0, RUNWAY[1] - 60))):
            line(a, b, 9.0)


# ------------------------------------------------------------------ hills
def hill_height(lay, fbm) -> np.ndarray:
    """Ground elevation [m] on the grid_m raster; 0 at BASE, roads, water, and villages; max HILL_MAX_M."""
    s = lay.spec
    X, Y = lay.grid_xy()

    def ramp(d, d0, width):
        t = np.clip((d - d0) / width, 0.0, 1.0)
        return t * t * (3 - 2 * t)

    x0, y0, x1, y1 = s.facility
    dfac = np.hypot(np.maximum(np.maximum(x0 - X, X - x1), 0), np.maximum(np.maximum(y0 - Y, Y - y1), 0))
    flat = ramp(dfac, 150.0, 220.0) * ramp(lay.path_d, 40.0, 150.0) * ramp(lay.road_sd, 12.0, 110.0) * \
        ramp(lay.water_sd, 10.0, 90.0) * (1 - np.clip(1.6 * lay.village, 0, 1))
    shape = np.clip((fbm(X, Y, 700.0, 4, s.seed + 201) - 0.28) / 0.40, 0.0, 1.0)
    return (HILL_MAX_M * shape * flat).astype(np.float32)


# ------------------------------------------------------------------ structures
def _rect(cx, cy, w, l, yaw=0.0) -> np.ndarray:
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    return np.array([[cx, cy] + a * w / 2 * u + b * l / 2 * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _circle(cx, cy, r, n=20) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


class _Builder:
    """Accumulates 3D props (lay.props) and ground paint polygons (lay.paint / lay.paint_top) in free areas."""

    def __init__(self, lay, free):
        self.lay, self.free = lay, free

    def ok(self, poly: np.ndarray, clear: float = 2.0) -> bool:
        P = np.asarray(poly, float)
        # sample along edges and interior so roads cannot slice through long structures
        t = np.linspace(0, 1, 9)
        a, b, c, d = (P[0], P[1], P[2], P[3]) if len(P) == 4 else (None,) * 4
        if a is not None:
            S = np.array([(a + (b - a) * i) * (1 - j) + (d + (c - d) * i) * j for i in t for j in t])
        else:
            S = np.vstack([P, P.mean(0)])
        return bool(np.all(np.abs(S) < self.lay.spec.half_m - 5) and np.all(self.free(S[:, 0], S[:, 1], clear)))

    def box(self, poly, h, roof, wall, z0=0.0):
        self.lay.props.append(("box", np.asarray(poly, float), float(z0), float(h), roof, wall))

    def cyl(self, x, y, r, h, mat, z0=0.0):
        self.lay.props.append(("cyl", _circle(x, y, r, 12), float(z0), float(h), mat, mat))

    def cone(self, x, y, r, h, mat, z0=0.0):
        self.lay.props.append(("cone", _circle(x, y, r, 12), float(z0), float(h), mat, mat))

    def arch(self, x, y, w, l, yaw, h, mat):
        self.lay.props.append(("arch", _rect(x, y, w, l, yaw), 0.0, float(h), mat, (x, y, w, l, yaw)))

    def paint(self, poly, color, top=False):
        (self.lay.paint_top if top else self.lay.paint).append((np.asarray(poly, float), color))


def _urban(b: _Builder, rng) -> None:
    sx, sy, w, wm = _grid_lines("urban")
    R = min(URBAN_R_M, b.lay.spec.half_m)
    walls = ("concrete", "brick", "white", "tan", "glass")
    roofs = ("roof3", "roof4", "concrete", "roof0", "roof2")
    for i in range(-int(R / sx), int(R / sx) + 1):
        for j in range(-int(R / sy), int(R / sy) + 1):
            cx, cy = i * sx, j * sy
            if math.hypot(cx, cy) > R - 60:
                continue
            bw, bl = sx - wm, sy - wm
            if rng.uniform() < 0.08:                         # park
                b.paint(_rect(cx, cy, bw, bl), C_PARK)
                continue
            b.paint(_rect(cx, cy, bw, bl), C_LOT)
            nx = int(rng.integers(2, 4))
            for a in range(nx):
                for c in (-1, 1):
                    fw = (bw - 4) / nx - rng.uniform(2, 6)
                    fl = bl / 2 - rng.uniform(4, 9)
                    x = cx - (bw - 4) / 2 + (a + 0.5) * (bw - 4) / nx
                    y = cy + c * bl / 4
                    h = rng.uniform(5, 12) if rng.uniform() < 0.8 else rng.uniform(14, 24)
                    P = _rect(x, y, fw, fl)
                    k = int(rng.integers(len(walls)))
                    if fw > 6 and fl > 6 and b.ok(P):
                        b.box(P, h, roofs[int(rng.integers(len(roofs)))], walls[k])
                        if rng.uniform() < 0.5:              # rooftop penthouse / HVAC unit
                            b.box(_rect(x + rng.uniform(-fw, fw) / 5, y, min(fw, 5.0), min(fl, 4.0)), 2.0,
                                  "metal", "concrete", z0=h)


def _industrial(b: _Builder, rng) -> None:
    sx, sy, w, wm = _grid_lines("industrial")
    R = min(INDUSTRIAL_R_M, b.lay.spec.half_m)
    box_cols = ("red", "blue", "green", "yellow", "rust", "white")
    for i in range(-int(R / sx), int(R / sx) + 1):
        for j in range(-int(R / sy), int(R / sy) + 1):
            cx, cy = i * sx, j * sy
            if math.hypot(cx, cy) > R - 100:
                continue
            bw, bl = sx - wm - 4, sy - wm - 4
            b.paint(_rect(cx, cy, bw, bl), C_LOT if rng.uniform() < 0.6 else C_APRON)
            kind = rng.choice(["warehouse", "tanks", "containers", "plant"], p=[0.45, 0.2, 0.2, 0.15])
            if kind == "warehouse":
                for c in (-1, 1):
                    P = _rect(cx, cy + c * bl / 4, bw - rng.uniform(20, 70), bl / 2 - rng.uniform(12, 25))
                    if b.ok(P):
                        b.box(P, rng.uniform(8, 14), ["metal", "roof1", "rust", "roof2"][int(rng.integers(4))],
                              "concrete")
            elif kind == "tanks":
                for dx in (-bw / 3, 0.0, bw / 3):
                    for dy in (-bl / 4, bl / 4):
                        r, h = rng.uniform(10, 22), rng.uniform(8, 16)
                        x, y = cx + dx, cy + dy
                        if b.ok(_rect(x, y, 2 * r, 2 * r)):
                            b.paint(_circle(x, y, r + 5), C_APRON)
                            b.cyl(x, y, r, h, "white" if rng.uniform() < 0.7 else "rust")
                            b.cone(x, y, r, 2.0, "metal", z0=h)
            elif kind == "containers":
                for row in np.arange(-bl / 2 + 8, bl / 2 - 8, 9.0):
                    for col in np.arange(-bw / 2 + 10, bw / 2 - 10, 14.0):
                        P = _rect(cx + col, cy + row, 12.2, 2.6)
                        n = int(rng.integers(0, 4))
                        if n and b.ok(P, 1.0):
                            for k in range(n):
                                c = box_cols[int(rng.integers(len(box_cols)))]
                                b.box(P, 2.6, c, c, z0=2.6 * k)
            else:                                            # factory + smokestacks
                P = _rect(cx - bw / 6, cy, bw / 2, bl / 2)
                if b.ok(P):
                    b.box(P, rng.uniform(12, 20), "metal", "brick")
                for k in range(int(rng.integers(1, 4))):
                    x, y, h = cx + bw / 4, cy - bl / 4 + k * bl / 4, rng.uniform(28, 45)
                    if b.ok(_rect(x, y, 6, 6)):
                        b.cyl(x, y, 2.4, h, "concrete")
                        b.cyl(x, y, 2.6, 3.0, "red", z0=h)


def populate(lay, fbm, free) -> None:
    """Apply theme content after terrain_gen rural layout and before tree placement. free = (x, y, clear) -> bool[]."""
    theme = lay.spec.theme
    if theme == "rural":
        return
    if theme == "hills":
        lay.height = hill_height(lay, fbm)
        lay.forest = (lay.forest + 0.16 * np.clip(lay.height / 15.0, 0, 1)).astype(np.float32)
        lay.greenhouses = [g for g in lay.greenhouses
                           if lay.sample(lay.height, np.array([g.x]), np.array([g.y]))[0] < 0.2]
        return
    lay.houses = [h for h in lay.houses if not zone_mask(theme, h.x, h.y)]
    lay.greenhouses = [g for g in lay.greenhouses if not zone_mask(theme, g.x, g.y)]
    X, Y = lay.grid_xy()
    inz = zone_mask(theme, X, Y)
    lay.forest = np.where(inz, -1.0, lay.forest).astype(np.float32)
    if theme == "military":
        from sim.military_base import build                  # late import: military_base imports constants from this module
    else:
        build = {"urban": _urban, "industrial": _industrial}[theme]
    build(_Builder(lay, free), np.random.default_rng([lay.spec.seed, 311]))


def clear_trees(lay) -> None:
    """Remove trees overlapping structures / painted surfaces (urban, industrial, military); cap tree height on hills."""
    t = lay.trees
    if lay.spec.theme == "hills":
        t[:, 2] = np.minimum(t[:, 2], HILL_TREE_MAX_M)
        if len(t) > HILL_MAX_TREES:
            k = np.random.default_rng([lay.spec.seed, 401]).choice(len(t), HILL_MAX_TREES, replace=False)
            lay.trees = t[np.sort(k)]
        return
    if lay.spec.theme == "military" and len(t):              # airbase: no trees inside perimeter fence (+10 m canopy margin)
        x0, y0, x1, y1 = MILITARY_BOX
        t = lay.trees = t[~((t[:, 0] > x0 - 10) & (t[:, 0] < x1 + 10) & (t[:, 1] > y0 - 10) & (t[:, 1] < y1 + 10))]
    polys = [p[1] for p in lay.props] + [p for p, c in lay.paint if c != C_PARK]
    if not len(t) or not polys:
        return
    keep = np.ones(len(t), bool)
    for P in polys:
        lo, hi = P.min(0) - 3.0, P.max(0) + 3.0
        keep &= ~((t[:, 0] > lo[0]) & (t[:, 0] < hi[0]) & (t[:, 1] > lo[1]) & (t[:, 1] < hi[1]))
    lay.trees = t[keep]


def ground_tint(theme: str, X, Y, img: np.ndarray) -> np.ndarray:
    """Tint rural fields inside the theme zone to urban / industrial / airbase grass tones."""
    base = {"urban": C_CITY, "industrial": C_CITY, "military": C_BASE_GRASS}.get(theme)
    if base is None:
        return img
    m = zone_mask(theme, X, Y)
    if m.any():
        shade = 0.9 + 0.2 * img.mean(2)                      # preserve subtle texture grain from base image
        img[m] = np.asarray(base) * shade[m][:, None]
    return img


# ------------------------------------------------------------------ mesh
def add_prop(w, prop) -> None:
    """Append one lay.props entry to ObjWriter w (materials: MATERIALS or roofN/wallN)."""
    kind, P, z0, h, roof, wall = prop
    if kind == "mesh":                                       # military_base.Mesh placed at (x, y, yaw)
        mesh, x, y, yaw = wall
        for mat, tri in mesh.transformed(x, y, yaw):
            w.tri(mat, *tri)
        return
    n = len(P)
    c = P.mean(0)
    if kind in ("box", "cyl"):
        for k in range(n):
            a, b = P[k], P[(k + 1) % n]
            w.quad(wall, (*a, z0), (*b, z0), (*b, z0 + h), (*a, z0 + h))
        for k in range(1, n - 1):                            # convex polygon triangle fan
            w.tri(roof, (*P[0], z0 + h), (*P[k], z0 + h), (*P[k + 1], z0 + h))
    elif kind == "cone":
        for k in range(n):
            w.tri(roof, (*P[k], z0), (*P[(k + 1) % n], z0), (*c, z0 + h))
    else:                                                    # arch: barrel vault along axis l
        x, y, wd, ln, yaw = wall
        u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        seg = 8
        prof = [(-wd / 2 * math.cos(math.pi * k / seg), h * math.sin(math.pi * k / seg)) for k in range(seg + 1)]
        e0, e1 = np.array([x, y]) - v * ln / 2, np.array([x, y]) + v * ln / 2
        for k in range(seg):
            (s0, h0), (s1, h1) = prof[k], prof[k + 1]
            w.quad(roof, (*(e0 + u * s0), h0), (*(e0 + u * s1), h1), (*(e1 + u * s1), h1), (*(e1 + u * s0), h0))
        for k in range(1, seg):
            for e, flip in ((e0, False), (e1, True)):
                a = (*(e + u * prof[0][0]), 0.0)
                p, q = (*(e + u * prof[k][0]), prof[k][1]), (*(e + u * prof[k + 1][0]), prof[k + 1][1])
                w.tri("dark", a, *((q, p) if flip else (p, q)))


# ------------------------------------------------------------------ control tower at BASE (patched into world at load)
def drone_on_tower(e: float, n: float) -> bool:
    return max(abs(e), abs(n)) <= TOWER_SPAWN_HALF_M


def _vis(name, pose, geom, rgb, collide=False, rpy=(0, 0, 0)) -> str:
    c = " ".join(f"{v:g}" for v in rgb)
    head = f"<pose>{' '.join(f'{v:.4g}' for v in (*pose, *rpy))}</pose><geometry>{geom}</geometry>"
    out = (f'        <visual name="{name}">{head}<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse>'
           "</material></visual>\n")
    if collide:
        out += f'        <collision name="{name}_col">{head}</collision>\n'
    return out


def tower_model_sdf() -> str:
    """Model "BASE": control tower at Origin; flat collision deck at TOWER_DECK_M with drone helipad at (5, 5)."""
    box = lambda x, y, z: f"<box><size>{x:g} {y:g} {z:g}</size></box>"  # noqa: E731
    cyl = lambda r, h: f"<cylinder><radius>{r:g}</radius><length>{h:g}</length></cylinder>"  # noqa: E731
    conc, white, glass, dark = (0.66, 0.66, 0.63), (0.93, 0.93, 0.92), (0.16, 0.30, 0.42), (0.17, 0.18, 0.19)
    yellow, red = (0.90, 0.72, 0.10), (0.80, 0.10, 0.08)
    D, H = TOWER_DECK_M, TOWER_HALF_M
    p = [_vis("plinth", (0, 0, 1.2), box(10, 10, 2.4), conc, True),
         _vis("shaft", (0, 0, 5.2), cyl(3.2, 5.6), conc, True),
         _vis("gallery", (0, 0, 8.2), box(13, 13, 0.4), white, True),
         _vis("cab", (0, 0, 10.2), box(11.6, 11.6, 3.6), glass, True),
         _vis("deck", (0, 0, D - 0.25), box(2 * H, 2 * H, 0.5), dark, True),
         _vis("radome", (-5.5, -5.5, D), "<sphere><radius>2.5</radius></sphere>", white),
         _vis("mast", (-7.8, 7.8, D + 2.5), cyl(0.12, 5.0), white),
         _vis("beacon", (-7.8, 7.8, D + 5.15), "<sphere><radius>0.3</radius></sphere>", red),
         _vis("pad", (5, 5, D + 0.005), cyl(2.4, 0.01), yellow),
         _vis("pad_in", (5, 5, D + 0.012), cyl(2.1, 0.01), dark),
         _vis("h_l", (4.35, 5, D + 0.02), box(0.28, 2.2, 0.01), white),
         _vis("h_r", (5.65, 5, D + 0.02), box(0.28, 2.2, 0.01), white),
         _vis("h_m", (5, 5, D + 0.02), box(1.3, 0.28, 0.01), white)]
    for i, (dx, dy) in enumerate((a, b) for a in (-5.85, 0.0, 5.85) for b in (-5.85, 0.0, 5.85) if a or b):
        p.append(_vis(f"mullion{i}", (dx, dy, 10.2), box(0.3, 0.3, 3.6), white))
    for i, (x, y, w, l) in enumerate(((0, H - 0.05, 2 * H, 0.08), (0, -H + 0.05, 2 * H, 0.08),
                                      (H - 0.05, 0, 0.08, 2 * H), (-H + 0.05, 0, 0.08, 2 * H))):
        p.append(_vis(f"rail{i}", (x, y, D + 1.1), box(w, l, 0.08), yellow))
        for k in range(7):
            t = -H + 0.05 + k * (2 * H - 0.1) / 6
            p.append(_vis(f"post{i}_{k}", (t if w > l else x, y if w > l else t, D + 0.55), box(0.08, 0.08, 1.1), yellow))
    # spiral stairs, entrance door, red-white warning bands, antennas, satellite dish, floodlights
    for k in range(22):
        a = math.radians(-60 + 15 * k)
        p.append(_vis(f"step{k}", (3.75 * math.cos(a), 3.75 * math.sin(a), 2.45 + 0.255 * k), box(1.1, 0.8, 0.1), dark,
                      rpy=(0, 0, a)))
        if k % 2 == 0:
            p.append(_vis(f"baluster{k}", (4.28 * math.cos(a), 4.28 * math.sin(a), 2.95 + 0.255 * k), box(0.07, 0.07, 1.0),
                          yellow))
    p.append(_vis("door", (0, -5.02, 1.0), box(1.6, 0.06, 2.0), dark))
    p.append(_vis("door_cap", (0, -5.5, 2.15), box(2.6, 1.0, 0.12), red))
    for i, x in enumerate((-3.2, 3.2)):
        p.append(_vis(f"win{i}", (x, -5.02, 1.4), box(1.8, 0.06, 0.9), glass))
    for i, z in enumerate((6.3, 7.4)):
        p.append(_vis(f"band{i}", (0, 0, z), cyl(3.23, 0.45), red))
    for i, (x, y, h) in enumerate(((7.9, -7.9, 3.4), (7.2, -8.2, 2.2), (8.2, -7.2, 2.6))):
        p.append(_vis(f"antenna{i}", (x, y, D + h / 2), cyl(0.05, h), dark))
    p.append(_vis("sat_post", (-7.5, 2.0, D + 0.5), cyl(0.1, 1.0), white))
    p.append(_vis("sat_dish", (-7.5, 2.0, D + 1.25), cyl(0.9, 0.08), white, rpy=(0.0, -0.9, 0)))
    for i, (x, y) in enumerate(((H - 0.4, H - 0.4), (H - 0.4, -H + 0.4), (-H + 0.4, -H + 0.4))):
        p.append(_vis(f"lamp{i}", (x, y, D + 1.3), box(0.5, 0.5, 0.3), (1.0, 0.95, 0.7)))
    for i, (x, y, w, l) in enumerate(((0, 6.45, 13, 0.08), (0, -6.45, 13, 0.08), (6.45, 0, 0.08, 13), (-6.45, 0, 0.08, 13))):
        p.append(_vis(f"gallery_rail{i}", (x, y, 9.4), box(w, l, 0.08), white))
    return ('<model name="BASE">\n      <static>true</static>\n      <link name="link">\n' + "".join(p) +
            "      </link>\n    </model>")


def tower_world(world_sdf: str) -> str:
    """Patch chase world: replace BASE with control tower and lift drones within deck footprint onto the roof. No-op if no BASE."""
    s, k = re.subn(r'<model name="BASE">.*?</model>', lambda _: tower_model_sdf(), world_sdf, count=1, flags=re.S)
    if k != 1:
        return world_sdf

    # concrete apron and 5 workshops: strip visuals (keep collisions) since military_base supplies marked apron + detailed buildings
    for name in ("facility_ground",) + tuple(f"workshop_{i}" for i in range(1, len(WORKSHOPS) + 1)):
        s = re.sub(rf'(<model name="{name}">(?:(?!</model>).)*?)\s*<visual name="[^"]*">.*?</visual>', r"\1", s,
                   count=1, flags=re.S)

    def lift(m):
        v = m.group(2).split()
        if drone_on_tower(float(v[0]), float(v[1])):
            v[2] = f"{float(v[2]) + TOWER_DECK_M:.3f}"
        return m.group(1) + " ".join(v) + m.group(3)

    return re.sub(r'(<uri>model://(?:iris|ksisr)_fixed_cam</uri>.*?<pose degrees="true">)([^<]*)(</pose>)', lift, s,
                  count=1, flags=re.S)
