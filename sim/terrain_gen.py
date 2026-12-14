"""sim/terrain_gen.py -- procedural satellite-style terrain around BASE for the chase world.

Square map of size 2 * half_m (default 8 km, covering 4 km radius around BASE = Origin), split into tile_m (1 km) tiles:
  * Per-tile JPEG texture: subdivided fields (paddies / crops / fallow, bunds, dirt tracks), forest canopies,
    grassland, meandering river, lakes, ponds, paved roads (including scenario ground paths), villages (yards + roofs),
    and greenhouses. Inner tiles |x|, |y| <= inner_half_m use res_inner (0.5 m/px); outer tiles use res_outer (1.0 m/px).
  * 3D visual-only objects (no collisions) within r3d_m: trees (conifer cones / broadleaf bipyramids + trunks),
    gable-roof houses, and arched greenhouses -- merged into one OBJ mesh per tile for fast Gazebo rendering.
Ground remains a flat collision plane at z = 0 (unchanged for ArduPilot).
BASE facility pad (+ margin), roads, and water bodies are kept clear of 3D objects.

Pure Python (numpy / cv2 / scipy, no Gazebo) for unit testing; CLI generator: scripts/sim_setup/gen_terrain.py.
Coordinates: world ENU (x = East, y = North, m). Tile images: row 0 = North edge, col 0 = West edge.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from sim import terrain_themes as th_


@dataclass
class TerrainSpec:
    seed: int = 1
    theme: str = "rural"                     # sim/terrain_themes.THEMES
    half_m: float = 4000.0
    tile_m: float = 1000.0
    inner_half_m: float = 2000.0
    res_inner: float = 0.5
    res_outer: float = 1.0
    grid_m: float = 2.0                      # global raster grid spacing (water, roads, forest, villages)
    r3d_m: float = 2500.0
    facility: Tuple[float, float, float, float] = (-150.0, -100.0, 150.0, 100.0)   # chase.sdf facility_ground
    facility_margin_m: float = 60.0
    path_clear_m: float = 25.0               # keep 3D objects clear of scenario paths by this radius
    tree_spacing_m: float = 7.0
    forest_thr: float = 0.56
    sparse_tree_p: float = 0.012             # isolated tree probability outside forest (per tree_spacing_m cell)

    @property
    def n_tiles(self) -> int:
        return int(round(2 * self.half_m / self.tile_m))

    def tile_res(self, i: int, j: int) -> float:
        x0, y0, x1, y1 = self.tile_bounds(i, j)
        inner = max(abs(x0), abs(x1), abs(y0), abs(y1)) <= self.inner_half_m + 1e-6
        return self.res_inner if inner else self.res_outer

    def tile_bounds(self, i: int, j: int) -> Tuple[float, float, float, float]:
        """Tile (i col along East, j row along North) -> (x0, y0, x1, y1)."""
        x0 = -self.half_m + i * self.tile_m
        y0 = -self.half_m + j * self.tile_m
        return x0, y0, x0 + self.tile_m, y0 + self.tile_m


# ------------------------------------------------------------------ noise (seamless across tile seams via integer hashing)
def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    h = (np.asarray(ix, np.int64) * 374761393 + np.asarray(iy, np.int64) * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h.astype(np.float64) / 4294967296.0


def value_noise(x, y, scale: float, seed: int) -> np.ndarray:
    u = np.asarray(x, np.float64) / scale
    v = np.asarray(y, np.float64) / scale
    iu, iv = np.floor(u), np.floor(v)
    fu, fv = u - iu, v - iv
    iu, iv = iu.astype(np.int64), iv.astype(np.int64)
    su, sv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    a, b = _hash2(iu, iv, seed), _hash2(iu + 1, iv, seed)
    c, d = _hash2(iu, iv + 1, seed), _hash2(iu + 1, iv + 1, seed)
    lo = a + (b - a) * su
    return lo + (c + (d - c) * su - lo) * sv


def fbm(x, y, scale: float, octaves: int, seed: int, gain: float = 0.5) -> np.ndarray:
    tot, amp, norm = 0.0, 1.0, 0.0
    for k in range(octaves):
        tot = tot + amp * value_noise(x, y, scale / 2 ** k, seed + 101 * k)
        norm += amp
        amp *= gain
    return tot / norm


# ------------------------------------------------------------------ palette (sRGB 0..1, summer temperate countryside)
CROPS = {   # name: (color, weight, has_furrows)
    "paddy": ((0.30, 0.44, 0.17), 5.0, True),
    "paddy_young": ((0.40, 0.50, 0.24), 2.0, True),
    "paddy_flooded": ((0.30, 0.36, 0.30), 1.0, False),
    "dry_field": ((0.50, 0.42, 0.30), 1.5, True),
    "harvested": ((0.62, 0.56, 0.40), 1.0, True),
    "vegetable": ((0.36, 0.48, 0.26), 1.5, True),
    "fallow": ((0.45, 0.50, 0.30), 1.0, False),
}
C_FOREST = ((0.12, 0.22, 0.09), (0.20, 0.30, 0.13))
C_GRASS = (0.42, 0.50, 0.27)
C_WATER = (0.10, 0.18, 0.21)
C_SHORE = (0.40, 0.38, 0.30)
C_ASPHALT = (0.31, 0.31, 0.33)
C_DIRT = (0.58, 0.51, 0.40)
C_YARD = (0.52, 0.50, 0.46)
C_CONCRETE = (0.58, 0.59, 0.57)
C_GREENHOUSE = (0.86, 0.88, 0.89)
ROOFS = ((0.62, 0.20, 0.16), (0.20, 0.36, 0.58), (0.24, 0.46, 0.34), (0.45, 0.45, 0.47), (0.70, 0.66, 0.60))
WALLS = ((0.86, 0.84, 0.80), (0.75, 0.72, 0.66), (0.66, 0.66, 0.68))
TREES = ((0.11, 0.24, 0.09), (0.15, 0.30, 0.11), (0.20, 0.33, 0.13), (0.09, 0.19, 0.10), (0.24, 0.36, 0.15))
TRUNK = (0.30, 0.22, 0.15)


# ------------------------------------------------------------------ global layout
@dataclass
class House:
    x: float
    y: float
    w: float            # along yaw
    l: float
    h: float            # wall height
    yaw: float
    roof: int
    wall: int


@dataclass
class Greenhouse:
    x: float
    y: float
    w: float
    l: float
    yaw: float


@dataclass
class Layout:
    spec: TerrainSpec
    water_sd: np.ndarray        # signed distance to water [m] (negative = water), grid_m raster, row 0 = North
    road_sd: np.ndarray         # signed distance to paved roads
    path_d: np.ndarray          # unsigned distance to scenario paths
    forest: np.ndarray          # forest field (> forest_thr = forest)
    village: np.ndarray         # village influence in [0, 1]
    sites: np.ndarray           # (K, 2) Voronoi field-region centers
    site_par: np.ndarray        # (K, 4) theta, plot length, plot width, furrow spacing
    houses: List[House] = field(default_factory=list)
    greenhouses: List[Greenhouse] = field(default_factory=list)
    trees: np.ndarray = field(default_factory=lambda: np.zeros((0, 6)))   # x y h r kind(0 cone, 1 round) color_idx
    villages: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # x y R
    buildings: List[Tuple[np.ndarray, float]] = field(default_factory=list)  # (ENU polygon (N,2), height m) from OSM
    height: np.ndarray | None = None        # ground elevation [m] on grid_m raster (hills theme only)
    props: list = field(default_factory=list)       # theme-specific 3D structures (terrain_themes)
    paint: list = field(default_factory=list)       # (polygon, color) painted underneath roads
    paint_top: list = field(default_factory=list)   # (polygon, color) painted on top (markings)

    # -- raster sampling
    def grid_xy(self) -> Tuple[np.ndarray, np.ndarray]:
        s = self.spec
        n = self.water_sd.shape[0]
        c = -s.half_m + (np.arange(n) + 0.5) * s.grid_m
        return np.meshgrid(c, c[::-1])            # X increases with col, Y decreases with row (row 0 = North)

    def sample(self, arr: np.ndarray, x, y) -> np.ndarray:
        """Bilinearly sample a global raster at arbitrary (x, y) (edge-clamped outside bounds)."""
        from scipy.ndimage import map_coordinates
        s = self.spec
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        col = (x + s.half_m) / s.grid_m - 0.5
        row = (s.half_m - y) / s.grid_m - 0.5
        out = map_coordinates(arr, [row.ravel(), col.ravel()], order=1, mode="nearest")
        return out.reshape(x.shape)

    def in_facility(self, x, y, margin: float = 0.0):
        x0, y0, x1, y1 = self.spec.facility
        return (np.asarray(x) > x0 - margin) & (np.asarray(x) < x1 + margin) & (np.asarray(y) > y0 - margin) & \
               (np.asarray(y) < y1 + margin)


def _to_px(spec: TerrainSpec, pts: np.ndarray) -> np.ndarray:
    return np.stack([(pts[:, 0] + spec.half_m) / spec.grid_m, (spec.half_m - pts[:, 1]) / spec.grid_m], 1)


def _draw_poly(mask: np.ndarray, spec: TerrainSpec, pts: np.ndarray, width_m: np.ndarray | float) -> None:
    import cv2
    px = _to_px(spec, pts)
    w = np.broadcast_to(np.asarray(width_m, float), (len(pts),))
    for k in range(len(px) - 1):
        t = max(1, int(round(w[k] / spec.grid_m)))
        cv2.line(mask, tuple(int(round(v * 16)) for v in px[k]), tuple(int(round(v * 16)) for v in px[k + 1]), 255,
                 t, cv2.LINE_AA, 4)


def _sd(mask: np.ndarray, grid: float) -> np.ndarray:
    import cv2
    m = (mask > 127).astype(np.uint8)
    out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    inn = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return ((out - inn) * grid).astype(np.float32)


def meander(rng, p0: np.ndarray, heading: float, length: float, step: float, amp_deg: float, scale: float,
            seed: int) -> np.ndarray:
    n = int(length / step)
    s = np.arange(n) * step
    hd = heading + math.radians(amp_deg) * (2 * fbm(s, np.full(n, 7.0), scale, 3, seed) - 1)
    d = np.stack([np.cos(hd), np.sin(hd)], 1) * step
    return p0 + np.vstack([[0, 0], np.cumsum(d, 0)])[:n]


def curved_road(rng, a: np.ndarray, b: np.ndarray, step: float = 20.0) -> np.ndarray:
    L = float(np.linalg.norm(b - a))
    n = max(2, int(L / step))
    t = np.linspace(0, 1, n)[:, None]
    p = a + (b - a) * t
    nrm = np.array([-(b - a)[1], (b - a)[0]]) / max(L, 1e-6)
    off = sum(rng.uniform(-0.08, 0.08) * L * np.sin(math.pi * k * t[:, 0]) for k in (1, 2, 3))
    return p + nrm * off[:, None]


def _mst(pts: np.ndarray) -> List[Tuple[int, int]]:
    n = len(pts)
    inside, edges = {0}, []
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    while len(inside) < n:
        best = min(((d[i, j], i, j) for i in inside for j in range(n) if j not in inside))
        edges.append((best[1], best[2]))
        inside.add(best[2])
    return edges


def build_layout(spec: TerrainSpec, paths: Sequence[np.ndarray] = ()) -> Layout:
    """paths: scenario ground paths ((N, 2) ENU arrays [m]) rendered as 9 m paved roads clear of 3D objects."""
    import cv2
    rng = np.random.default_rng([spec.seed, 77])
    n = int(round(2 * spec.half_m / spec.grid_m))
    lay = Layout(spec, *(np.zeros((n, n), np.float32) for _ in range(5)), np.zeros((0, 2)), np.zeros((0, 4)))
    X, Y = lay.grid_xy()
    H = spec.half_m
    # --- water: 1 river >= 600 m from BASE, 2-3 lakes, and ponds
    water = np.zeros((n, n), np.uint8)
    for _ in range(50):
        phi = rng.uniform(-math.pi, math.pi)
        off = rng.uniform(-0.7, 0.7) * H
        u, nv = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
        river = meander(rng, -1.25 * H * u + off * nv, phi, 2.6 * H, 10.0, 55.0, 900.0, spec.seed + 5)
        if np.min(np.linalg.norm(river, axis=1)) > 600:
            break
    wid = 28 + 30 * fbm(np.arange(len(river)) * 10.0, np.zeros(len(river)), 1500.0, 2, spec.seed + 6)
    _draw_poly(water, spec, river, wid)
    lakes = []
    for _ in range(int(rng.integers(2, 4))):
        for _ in range(100):
            r = rng.uniform(900, 3600)
            a = rng.uniform(-math.pi, math.pi)
            c = np.array([r * math.cos(a), r * math.sin(a)])
            R = rng.uniform(90, 320)
            if np.max(np.abs(c)) + R < H and np.min(np.linalg.norm(river - c, axis=1)) > R + 80:
                break
        lakes.append((c, R))
    for _ in range(int(rng.integers(10, 18))):
        for _ in range(100):
            c = rng.uniform(-H * 0.95, H * 0.95, 2)
            if np.linalg.norm(c) > 500:
                break
        lakes.append((c, rng.uniform(14, 40)))
    for c, R in lakes:
        k = int(1.5 * R / spec.grid_m) + 2
        ci, ri = int((c[0] + H) / spec.grid_m), int((H - c[1]) / spec.grid_m)
        sl = (slice(max(ri - k, 0), min(ri + k, n)), slice(max(ci - k, 0), min(ci + k, n)))
        xs, ys = X[sl], Y[sl]
        d = np.hypot(xs - c[0], ys - c[1]) / R + 0.45 * (fbm(xs, ys, R * 0.9, 3, spec.seed + 9) - 0.5)
        water[sl][d < 1.0] = 255
    water[lay.in_facility(X, Y, 200)] = 0
    water[th_.zone_mask(spec.theme, X, Y)] = 0
    lay.water_sd = _sd(water, spec.grid_m)
    # --- villages
    vil = []
    for _ in range(int(rng.integers(10, 15))):
        for _ in range(200):
            r = rng.uniform(700, H * 0.97)
            a = rng.uniform(-math.pi, math.pi)
            c = np.array([r * math.cos(a), r * math.sin(a)])
            if np.max(np.abs(c)) < H - 150 and all(np.linalg.norm(c - v[:2]) > 650 for v in vil) and \
                    lay.sample(lay.water_sd, c[0:1], c[1:2])[0] > 150:
                vil.append(np.r_[c, rng.uniform(90, 230)])
                break
    vil = [v for v in vil if not th_.zone_mask(spec.theme, v[0], v[1])]
    lay.villages = np.array(vil).reshape(-1, 3)
    vinf = np.zeros((n, n), np.float32)
    for x, y, R in vil:
        vinf = np.maximum(vinf, np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * (0.7 * R) ** 2)).astype(np.float32))
    lay.village = vinf
    # --- roads: scenario paths + MST linking BASE and villages + 2 arterial roads + village lanes
    road = np.zeros((n, n), np.uint8)
    pmask = np.zeros((n, n), np.uint8)
    for p in paths:
        _draw_poly(road, spec, np.asarray(p, float)[:, :2], 9.0)
        _draw_poly(pmask, spec, np.asarray(p, float)[:, :2], 2.0)
    nodes = np.vstack([[0.0, 0.0], lay.villages[:, :2]]) if len(vil) else np.zeros((1, 2))
    for i, j in _mst(nodes):
        _draw_poly(road, spec, curved_road(rng, nodes[i], nodes[j]), 7.0)
    for _ in range(2):
        phi = rng.uniform(-math.pi, math.pi)
        u, nv = np.array([math.cos(phi), math.sin(phi)]), np.array([-math.sin(phi), math.cos(phi)])
        off = rng.uniform(-0.6, 0.6) * H
        a, b = -1.3 * H * u + off * nv, 1.3 * H * u + off * nv + rng.uniform(-0.3, 0.3) * H * nv
        _draw_poly(road, spec, curved_road(rng, a, b, 40.0), 11.0)
    for x, y, R in vil:
        for k in range(int(rng.integers(3, 6))):
            a = rng.uniform(-math.pi, math.pi)
            _draw_poly(road, spec, curved_road(rng, np.array([x, y]), np.array([x, y]) + R * np.array(
                [math.cos(a), math.sin(a)]), 10.0), 5.0)
    th_.draw_roads(spec.theme, _draw_poly, road, spec, paths)
    lay.road_sd = _sd(road, spec.grid_m)
    lay.path_d = np.maximum(_sd(pmask, spec.grid_m), 0) if paths else np.full((n, n), 1e6, np.float32)
    # --- forest (hills), suppressed inside villages / water / BASE apron
    F = fbm(X, Y, 1100.0, 5, spec.seed + 21) + 0.22 * (fbm(X, Y, 260.0, 3, spec.seed + 22) - 0.5)
    F = F - 0.35 * vinf - 0.4 * lay.in_facility(X, Y, 250)
    lay.forest = F.astype(np.float32)
    # --- Voronoi agricultural regions
    K = int((2 * H / 550) ** 2)
    lay.sites = rng.uniform(-H, H, (K, 2))
    lay.site_par = np.stack([rng.uniform(0, math.pi, K), rng.uniform(70, 200, K), rng.uniform(30, 75, K),
                             rng.uniform(3.0, 6.0, K)], 1)
    # --- houses
    def free(x, y, clear):
        return free_mask(lay, x, y, clear)
    pts = []
    for x, y, R in vil:
        base_yaw = rng.uniform(0, math.pi)
        m = int(math.pi * R * R / 1300)
        cand = np.array([x, y]) + R * np.sqrt(rng.uniform(0, 1, (m * 3, 1))) * np.c_[
            np.cos(a := rng.uniform(-math.pi, math.pi, m * 3)), np.sin(a)]
        pts += [(c, base_yaw) for c in cand]
    far = rng.uniform(-H, H, (900, 2))                       # scattered roadside houses
    far = far[lay.sample(lay.road_sd, far[:, 0], far[:, 1]) < 40]
    pts += [(c, rng.uniform(0, math.pi)) for c in far]
    placed = []
    for c, yaw in pts:
        w, l = rng.uniform(8, 16), rng.uniform(6, 11)
        if not free(c[0:1], c[1:2], 0.5 * math.hypot(w, l) + 2)[0]:
            continue
        if placed and np.min(np.linalg.norm(np.array([[p.x, p.y] for p in placed]) - c, axis=1)) < 14:
            continue
        placed.append(House(float(c[0]), float(c[1]), w, l, rng.uniform(2.8, 7.5),
                            yaw + rng.choice([0, math.pi / 2]) + rng.uniform(-0.15, 0.15),
                            int(rng.integers(len(ROOFS))), int(rng.integers(len(WALLS)))))
    lay.houses = placed
    # --- greenhouses (parallel rows)
    ghs = []
    for _ in range(int(rng.integers(8, 15))):
        for _ in range(100):
            c = rng.uniform(-H * 0.9, H * 0.9, 2)
            if np.linalg.norm(c) > 450 and lay.sample(lay.forest, c[0:1], c[1:2])[0] < spec.forest_thr - 0.05:
                break
        yaw, L = rng.uniform(0, math.pi), rng.uniform(40, 90)
        u, nv = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        for k in range(int(rng.integers(5, 18))):
            p = c + nv * k * rng.uniform(9.5, 11.0)
            if free(p[0:1], p[1:2], 0.5 * L + 2)[0] and lay.sample(lay.forest, p[0:1], p[1:2])[0] < spec.forest_thr:
                ghs.append(Greenhouse(float(p[0]), float(p[1]), rng.uniform(7, 8.5), L, yaw))
    lay.greenhouses = ghs
    th_.populate(lay, fbm, free)
    place_trees(lay, rng)
    th_.clear_trees(lay)
    return lay


def free_mask(lay: "Layout", x, y, clear: float) -> np.ndarray:
    """True where clear of roads, water, BASE facility, and scenario paths within radius clear."""
    s = lay.spec
    return (lay.sample(lay.road_sd, x, y) > clear) & (lay.sample(lay.water_sd, x, y) > clear + 3) & \
        ~lay.in_facility(x, y, s.facility_margin_m) & (lay.sample(lay.path_d, x, y) > s.path_clear_m)


def place_trees(lay: "Layout", rng) -> None:
    """Place 3D trees within r3d_m on a jittered tree_spacing_m grid: dense in forest (> forest_thr), sparse outside (denser in villages)."""
    spec = lay.spec
    g = spec.tree_spacing_m
    ax = np.arange(-spec.r3d_m, spec.r3d_m, g)
    TX, TY = np.meshgrid(ax, ax)
    TX = TX + rng.uniform(-0.4, 0.4, TX.shape) * g
    TY = TY + rng.uniform(-0.4, 0.4, TY.shape) * g
    TX, TY = TX.ravel(), TY.ravel()
    keep = np.hypot(TX, TY) < spec.r3d_m
    TX, TY = TX[keep], TY[keep]
    fr = lay.sample(lay.forest, TX, TY) + 0.06 * (fbm(TX, TY, 30.0, 2, spec.seed + 23) - 0.5)
    isf = fr > spec.forest_thr
    sparse = (~isf) & (rng.uniform(0, 1, len(TX)) < spec.sparse_tree_p + 0.05 * lay.sample(lay.village, TX, TY))
    sel = (isf | sparse) & free_mask(lay, TX, TY, 3.0)
    from scipy.spatial import cKDTree
    pts = [np.array([[p.x, p.y] for p in lay.houses])] if lay.houses else []
    pts += [b[0] for b in lay.buildings]
    if pts:
        d, _ = cKDTree(np.vstack(pts)).query(np.c_[TX, TY])
        sel &= d > 12
    if lay.greenhouses:
        d, _ = cKDTree(np.array([[p.x, p.y] for p in lay.greenhouses])).query(np.c_[TX, TY])
        sel &= d > 50
    TX, TY = TX[sel], TY[sel]
    m = len(TX)
    lay.trees = np.stack([TX, TY, rng.uniform(8, 18, m), rng.uniform(2.0, 3.8, m),
                          (rng.uniform(0, 1, m) < 0.55).astype(float), rng.integers(0, len(TREES), m)], 1)


# ------------------------------------------------------------------ single-tile texture
def tile_xy(spec: TerrainSpec, i: int, j: int) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = spec.tile_bounds(i, j)
    r = spec.tile_res(i, j)
    n = int(round(spec.tile_m / r))
    c = (np.arange(n) + 0.5) * r
    return np.meshgrid(x0 + c, y1 - c)


def _rot_poly(cx, cy, w, l, yaw) -> np.ndarray:
    u, v = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
    return np.array([[cx, cy] + sx * w / 2 * u + sy * l / 2 * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def render_tile(lay: Layout, i: int, j: int) -> np.ndarray:
    """Render uint8 RGB image (row 0 = North) for tile (i, j)."""
    import cv2
    from scipy.spatial import cKDTree
    s, sd = lay.spec, lay.spec.seed
    X, Y = tile_xy(s, i, j)
    r = s.tile_res(i, j)
    # Voronoi agricultural plots
    wx = X + 60 * (fbm(X, Y, 300.0, 2, sd + 31) - 0.5)
    wy = Y + 60 * (fbm(X, Y, 300.0, 2, sd + 32) - 0.5)
    _, reg = cKDTree(lay.sites).query(np.c_[wx.ravel(), wy.ravel()])
    reg = reg.reshape(X.shape)
    th, Lp, Wp, rowsp = (lay.site_par[reg, k] for k in range(4))
    u = X * np.cos(th) + Y * np.sin(th)
    v = -X * np.sin(th) + Y * np.cos(th)
    pu, pv = np.floor(u / Lp), np.floor(v / Wp)
    hp = _hash2(pu.astype(np.int64) + 7919 * reg, pv.astype(np.int64), sd + 41)
    names = list(CROPS)
    wts = np.array([CROPS[k][1] for k in names])
    cum = np.cumsum(wts) / wts.sum()
    crop = np.searchsorted(cum, hp)
    pal = np.array([CROPS[k][0] for k in names])
    has_rows = np.array([CROPS[k][2] for k in names])
    col = pal[crop] * (0.9 + 0.2 * _hash2(pu.astype(np.int64), pv.astype(np.int64) + 31 * reg, sd + 42))[..., None]
    rows = np.where(has_rows[crop], 0.05 * np.sin(2 * math.pi * u / rowsp), 0.0)
    col = col * (1 + rows[..., None] + 0.08 * (fbm(X, Y, 6.0, 2, sd + 43) - 0.5)[..., None])
    du = np.minimum(u - pu * Lp, (pu + 1) * Lp - u)
    dv = np.minimum(v - pv * Wp, (pv + 1) * Wp - v)
    bund = np.minimum(du, dv) < max(0.7, r)
    col[bund] = np.array(C_GRASS) * 1.05
    track = (dv < max(1.6, r)) & (np.mod(pv, 3) == 0)
    col[track] = C_DIRT
    # grassland / meadows
    gr = fbm(X, Y, 420.0, 3, sd + 51) > 0.66
    gcol = np.array(C_GRASS) * (0.9 + 0.25 * fbm(X, Y, 12.0, 3, sd + 52))[..., None]
    col[gr] = gcol[gr]
    # village yards
    vin = lay.sample(lay.village, X, Y)
    yard = vin + 0.25 * (fbm(X, Y, 25.0, 2, sd + 61) - 0.5) > 0.45
    ycol = np.array(C_YARD) * (0.85 + 0.3 * fbm(X, Y, 8.0, 2, sd + 62))[..., None]
    col[yard] = ycol[yard]
    # forest canopy
    F = lay.sample(lay.forest, X, Y) + 0.06 * (fbm(X, Y, 30.0, 2, sd + 23) - 0.5)
    fm = F > s.forest_thr
    t = fbm(X, Y, 700.0, 2, sd + 71)[..., None]
    fcol = np.array(C_FOREST[0]) * (1 - t) + np.array(C_FOREST[1]) * t
    crown = fbm(X, Y, 3.2, 2, sd + 72)
    fcol = fcol * (0.62 + 0.6 * crown)[..., None]
    col[fm] = fcol[fm]
    # greenhouses, house roofs, and BASE apron (polygons)
    img = th_.ground_tint(s.theme, X, Y, np.ascontiguousarray(np.clip(col, 0, 1)))
    x0, y0, x1, y1 = s.tile_bounds(i, j)

    def poly_px(P):
        return np.round(np.stack([(P[:, 0] - x0) / r, (y1 - P[:, 1]) / r], 1) * 16).astype(np.int32)

    for g in lay.greenhouses:
        if x0 - 60 < g.x < x1 + 60 and y0 - 60 < g.y < y1 + 60:
            cv2.fillPoly(img, [poly_px(_rot_poly(g.x, g.y, g.w, g.l, g.yaw))], C_GREENHOUSE, cv2.LINE_AA, 4)
    for h in lay.houses:
        if x0 - 20 < h.x < x1 + 20 and y0 - 20 < h.y < y1 + 20:
            cv2.fillPoly(img, [poly_px(_rot_poly(h.x, h.y, h.w, h.l, h.yaw))], ROOFS[h.roof], cv2.LINE_AA, 4)
    def paint(items):
        for P, c in items:
            if P[:, 0].max() > x0 and P[:, 0].min() < x1 and P[:, 1].max() > y0 and P[:, 1].min() < y1:
                cv2.fillPoly(img, [poly_px(P)], c, cv2.LINE_AA, 4)

    paint(lay.paint)
    paint([(p[1], MATERIAL_RGB[p[4]]) for p in lay.props if p[0] != "mesh"])   # top-down roofs (for overview map)
    # paved roads (soft edges)
    rs = lay.sample(lay.road_sd, X, Y)
    a = np.clip(0.5 - rs / max(r, 0.5), 0, 1)[..., None]
    rcol = np.array(C_ASPHALT) * (0.92 + 0.16 * fbm(X, Y, 5.0, 2, sd + 81))[..., None]
    img = img * (1 - a) + rcol * a
    # water: shoreline + depth gradient
    ws = lay.sample(lay.water_sd, X, Y) + 3.0 * (fbm(X, Y, 15.0, 2, sd + 91) - 0.5)
    shore = (ws >= 0) & (ws < 3.5)
    img[shore] = np.array(C_SHORE) * (0.9 + 0.2 * fbm(X, Y, 4.0, 1, sd + 92))[shore][..., None]
    wm = ws < 0
    deep = np.clip(-ws / 25.0, 0, 1)[..., None]
    wcol = np.array(C_WATER) * (1.25 - 0.35 * deep) * (0.96 + 0.08 * fbm(X, Y, 40.0, 2, sd + 93))[..., None]
    img[wm] = wcol[wm]
    if lay.height is not None:                                      # hill shading (NW illumination)
        hx = lay.sample(lay.height, X + 5, Y) - lay.sample(lay.height, X - 5, Y)
        hy = lay.sample(lay.height, X, Y + 5) - lay.sample(lay.height, X, Y - 5)
        img = img * np.clip(1 + 0.6 * (hx - hy) / 10.0, 0.7, 1.3)[..., None]
    img = img * (0.95 + 0.1 * fbm(X, Y, 650.0, 2, sd + 99))[..., None]
    fx0, fy0, fx1, fy1 = s.facility                      # draw BASE apron last so connecting roads terminate cleanly
    img = np.ascontiguousarray(img)
    cv2.fillPoly(img, [poly_px(np.array([[fx0, fy0], [fx1, fy0], [fx1, fy1], [fx0, fy1]]))], C_CONCRETE, cv2.LINE_AA, 4)
    paint(lay.paint_top)                                 # theme markings / aprons on top (including over BASE)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ OBJ mesh
class ObjWriter:
    """Flat-shaded triangles grouped by material (usemtl)."""

    def __init__(self):
        self.v: List[Tuple[float, float, float]] = []
        self.vn: List[Tuple[float, float, float]] = []
        self.faces: Dict[str, List[Tuple[int, int, int, int]]] = {}
        self.z0 = 0.0                       # vertical offset added to all vertices (for hill placement)

    def tri(self, mat: str, a, b, c) -> None:
        a, b, c = (np.asarray(p, float) for p in (a, b, c))
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-12:
            return
        nrm = nrm / ln
        base = len(self.v)
        up = np.array([0.0, 0.0, self.z0])
        self.v += [tuple(a + up), tuple(b + up), tuple(c + up)]
        self.vn.append(tuple(nrm))
        self.faces.setdefault(mat, []).append((base + 1, base + 2, base + 3, len(self.vn)))

    def quad(self, mat: str, a, b, c, d) -> None:
        self.tri(mat, a, b, c)
        self.tri(mat, a, c, d)

    @property
    def n_tris(self) -> int:
        return sum(len(f) for f in self.faces.values())

    def write(self, path: Path, mtllib: str) -> None:
        with open(path, "w") as f:
            f.write(f"mtllib {mtllib}\n")
            f.write("".join(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in self.v))
            f.write("".join(f"vn {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in self.vn))
            for mat, fs in self.faces.items():
                f.write(f"usemtl {mat}\n")
                f.write("".join(f"f {a}//{n} {b}//{n} {c}//{n}\n" for a, b, c, n in fs))


MATERIAL_RGB = {**th_.MATERIALS, **{f"roof{k}": c for k, c in enumerate(ROOFS)}}


def mtl_text() -> str:
    out = []
    groups = {"roof": ROOFS, "wall": WALLS, "tree": TREES}
    for g, cols in groups.items():
        for k, c in enumerate(cols):
            out.append(f"newmtl {g}{k}\nKa {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\nKd {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n"
                       f"Ks 0.05 0.05 0.05\nNs 10\nd 1\nillum 2\n")
    for name, c in (("trunk", TRUNK), ("greenhouse", C_GREENHOUSE)):
        out.append(f"newmtl {name}\nKa {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\nKd {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n"
                   f"Ks 0.2 0.2 0.2\nNs 30\nd 1\nillum 2\n")
    for name, c in th_.MATERIALS.items():
        out.append(f"newmtl {name}\nKa {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\nKd {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n"
                   f"Ks 0.1 0.1 0.1\nNs 20\nd 1\nillum 2\n")
    return "\n".join(out)


def add_tree(w: ObjWriter, x, y, h, r, kind, colr, sides: int = 6) -> None:
    ang = [2 * math.pi * k / sides for k in range(sides)]
    tw = 0.25
    zb = 0.18 * h if kind == 0 else 0.32 * h
    tri = [(x + tw * math.cos(a), y + tw * math.sin(a)) for a in (0, 2.1, 4.2)]
    for k in range(3):
        (ax, ay), (bx, by) = tri[k], tri[(k + 1) % 3]
        w.quad("trunk", (ax, ay, 0), (bx, by, 0), (bx, by, zb + 0.5), (ax, ay, zb + 0.5))
    mat = f"tree{int(colr)}"
    ring = [(x + r * math.cos(a), y + r * math.sin(a)) for a in ang]
    top = (x, y, h)
    if kind == 0:                                       # cone (conifer)
        for k in range(sides):
            (ax, ay), (bx, by) = ring[k], ring[(k + 1) % sides]
            w.tri(mat, (ax, ay, zb), (bx, by, zb), top)
    else:                                               # bipyramid (broadleaf)
        zm = zb + 0.55 * (h - zb)
        bot = (x, y, zb)
        for k in range(sides):
            (ax, ay), (bx, by) = ring[k], ring[(k + 1) % sides]
            w.tri(mat, (ax, ay, zm), (bx, by, zm), top)
            w.tri(mat, (bx, by, zm), (ax, ay, zm), bot)


def add_house(w: ObjWriter, hs: House) -> None:
    P = _rot_poly(hs.x, hs.y, hs.w, hs.l, hs.yaw)
    z, zr = hs.h, hs.h + 0.35 * min(hs.w, hs.l)
    wall, roof = f"wall{hs.wall}", f"roof{hs.roof}"
    for k in range(4):
        a, b = P[k], P[(k + 1) % 4]
        w.quad(wall, (*a, 0), (*b, 0), (*b, z), (*a, z))
    # ridge along the longer side (w along yaw)
    m03, m12 = (P[0] + P[3]) / 2, (P[1] + P[2]) / 2       # midpoints of the two l-edges
    if hs.w >= hs.l:                                      # ridge parallel to w: connect midpoints (0-3) and (1-2)
        r0, r1 = m03, m12
        w.quad(roof, (*P[0], z), (*P[1], z), (*r1, zr), (*r0, zr))
        w.quad(roof, (*P[2], z), (*P[3], z), (*r0, zr), (*r1, zr))
        w.tri(wall, (*P[3], z), (*P[0], z), (*r0, zr))
        w.tri(wall, (*P[1], z), (*P[2], z), (*r1, zr))
    else:
        r0, r1 = (P[0] + P[1]) / 2, (P[3] + P[2]) / 2
        w.quad(roof, (*P[1], z), (*P[2], z), (*r1, zr), (*r0, zr))
        w.quad(roof, (*P[3], z), (*P[0], z), (*r0, zr), (*r1, zr))
        w.tri(wall, (*P[0], z), (*P[1], z), (*r0, zr))
        w.tri(wall, (*P[2], z), (*P[3], z), (*r1, zr))


def triangulate(poly: np.ndarray) -> List[Tuple[int, int, int]]:
    """Ear-clipping triangulation of a simple hole-free polygon (N, 2). Returns CCW triangle index triples."""
    P = np.asarray(poly, float)
    n = len(P)
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    idx = list(range(n)) if area > 0 else list(range(n))[::-1]
    tris: List[Tuple[int, int, int]] = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for q in idx:
                if q in (i0, i1, i2):
                    continue
                p = P[q]
                if cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0:
                    inside = True
                    break
            if not inside:
                tris.append((i0, i1, i2))
                idx.pop(k)
                break
        else:                                            # degenerate fallback: fan remaining vertices
            break
    for k in range(1, len(idx) - 1):
        tris.append((idx[0], idx[k], idx[k + 1]))
    return tris


def add_building(w: ObjWriter, poly: np.ndarray, h: float, roof: int = 3, wall: int = 0) -> None:
    P = np.asarray(poly, float)
    if len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    if len(P) < 3:
        return
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    if area < 0:
        P = P[::-1]
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]
        w.quad(f"wall{wall}", (*a, 0), (*b, 0), (*b, h), (*a, h))
    for i0, i1, i2 in triangulate(P):
        w.tri(f"roof{roof}", (*P[i0], h), (*P[i1], h), (*P[i2], h))


def add_greenhouse(w: ObjWriter, g: Greenhouse, seg: int = 6, h: float = 3.2) -> None:
    u = np.array([math.cos(g.yaw), math.sin(g.yaw)])
    v = np.array([-math.sin(g.yaw), math.cos(g.yaw)])
    c = np.array([g.x, g.y])
    prof = [(-g.w / 2 * math.cos(math.pi * k / seg), h * math.sin(math.pi * k / seg)) for k in range(seg + 1)]
    e0, e1 = c - v * g.l / 2, c + v * g.l / 2
    for k in range(seg):
        (s0, z0), (s1, z1) = prof[k], prof[k + 1]
        w.quad("greenhouse", (*(e0 + u * s0), z0), (*(e0 + u * s1), z1), (*(e1 + u * s1), z1), (*(e1 + u * s0), z0))
    for k in range(1, seg):
        for e, sgn in ((e0, 1), (e1, -1)):
            a = (*(e + u * prof[0][0]), 0.0)
            b, d = (*(e + u * prof[k][0]), prof[k][1]), (*(e + u * prof[k + 1][0]), prof[k + 1][1])
            w.tri("greenhouse", a, *((b, d) if sgn > 0 else (d, b)))


def tile_objects(lay: Layout, i: int, j: int, img: np.ndarray | None = None) -> ObjWriter:
    """Collect 3D objects centered in tile (i, j) within r3d_m. When img (RGB tile) is provided, OSM roof colors match nearest palette entry."""
    s = lay.spec
    x0, y0, x1, y1 = s.tile_bounds(i, j)
    w = ObjWriter()
    inr = lambda x, y: x0 <= x < x1 and y0 <= y < y1 and math.hypot(x, y) < s.r3d_m  # noqa: E731
    t = lay.trees
    m = (t[:, 0] >= x0) & (t[:, 0] < x1) & (t[:, 1] >= y0) & (t[:, 1] < y1)
    def ground_z(x, y):
        return 0.0 if lay.height is None else float(lay.sample(lay.height, np.array([x]), np.array([y]))[0])

    tz = np.zeros(int(m.sum())) if lay.height is None or not m.any() else lay.sample(lay.height, t[m, 0], t[m, 1])
    for (x, y, h, r, kind, colr), z in zip(t[m], tz):
        w.z0 = float(z)
        add_tree(w, x, y, h, r, int(kind), int(colr))
    for hs in lay.houses:
        if inr(hs.x, hs.y):
            w.z0 = ground_z(hs.x, hs.y)
            add_house(w, hs)
    w.z0 = 0.0
    for g in lay.greenhouses:
        if inr(g.x, g.y):
            add_greenhouse(w, g)
    for p in lay.props:
        c = p[1].mean(0)
        if inr(c[0], c[1]):
            th_.add_prop(w, p)
    pal = np.array(ROOFS)
    r = s.tile_res(i, j)
    for poly, h in lay.buildings:
        c = poly.mean(0)
        if not inr(c[0], c[1]):
            continue
        roof = 3
        if img is not None:
            px = np.stack([(poly[:, 0] - x0) / r, (y1 - poly[:, 1]) / r], 1)
            px = np.clip(px, 0, img.shape[1] - 1).astype(np.int32)
            x_lo, y_lo = px.min(0)
            x_hi, y_hi = px.max(0) + 1
            if x_hi > x_lo and y_hi > y_lo:
                roof = int(np.argmin(np.linalg.norm(pal - img[y_lo:y_hi, x_lo:x_hi].reshape(-1, 3).mean(0) / 255, axis=1)))
        add_building(w, poly, h, roof, int(abs(hash(round(c[0], 1))) % len(WALLS)))
    return w


def height_obj(lay: Layout, i: int, j: int, step: float = 20.0) -> str:
    """Tile (i, j) terrain mesh from lay.height: grid spacing step, smooth normals, UVs matching ground_obj."""
    x0, y0, x1, y1 = lay.spec.tile_bounds(i, j)
    n = int(round((x1 - x0) / step))
    X, Y = np.meshgrid(np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1))
    Z = lay.sample(lay.height, X, Y)
    e = step / 2
    gx = (lay.sample(lay.height, X + e, Y) - lay.sample(lay.height, X - e, Y)) / (2 * e)
    gy = (lay.sample(lay.height, X, Y + e) - lay.sample(lay.height, X, Y - e)) / (2 * e)
    N = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    out = [f"mtllib ground_{i}_{j}.mtl\n"]
    out += [f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in zip(X.ravel(), Y.ravel(), Z.ravel())]
    out += [f"vt {(x - x0) / (x1 - x0):.5f} {(y - y0) / (y1 - y0):.5f}\n" for x, y in zip(X.ravel(), Y.ravel())]
    out += [f"vn {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in N.reshape(-1, 3)]
    out.append("usemtl ground\n")
    for r in range(n):
        for c in range(n):
            a = r * (n + 1) + c + 1
            b, d, f = a + 1, a + n + 2, a + n + 1
            out.append(f"f {a}/{a}/{a} {b}/{b}/{b} {d}/{d}/{d}\nf {a}/{a}/{a} {d}/{d}/{d} {f}/{f}/{f}\n")
    return "".join(out)


def ground_obj(spec: TerrainSpec, i: int, j: int, texture: str) -> Tuple[str, str]:
    """Return (obj, mtl) for a single quad covering tile (i, j), UV (0,0) = SW, (1,1) = NE (image row 0 = North)."""
    x0, y0, x1, y1 = spec.tile_bounds(i, j)
    obj = (f"mtllib ground_{i}_{j}.mtl\n"
           f"v {x0:.3f} {y0:.3f} 0\nv {x1:.3f} {y0:.3f} 0\nv {x1:.3f} {y1:.3f} 0\nv {x0:.3f} {y1:.3f} 0\n"
           "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nusemtl ground\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n")
    mtl = f"newmtl ground\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nNs 1\nd 1\nillum 1\nmap_Kd {texture}\n"
    return obj, mtl


def model_sdf(spec: TerrainSpec, tiles: Sequence[Tuple[int, int]], obj_tiles: Sequence[Tuple[int, int]],
              mesh_dir: Path, name: str = "terrain") -> str:
    vis = []
    for i, j in tiles:
        vis.append(f'      <visual name="ground_{i}_{j}"><cast_shadows>false</cast_shadows><geometry><mesh>'
                   f"<uri>{mesh_dir / f'ground_{i}_{j}.obj'}</uri></mesh></geometry></visual>")
    for i, j in obj_tiles:
        vis.append(f'      <visual name="obj_{i}_{j}"><geometry><mesh>'
                   f"<uri>{mesh_dir / f'obj_{i}_{j}.obj'}</uri></mesh></geometry></visual>")
    big = 6 * spec.half_m
    c = np.array(C_GRASS) * 0.95
    vis.append(f'      <visual name="outer"><pose>0 0 -0.05 0 0 0</pose><cast_shadows>false</cast_shadows><geometry><plane>'
               f"<normal>0 0 1</normal><size>{big:g} {big:g}</size></plane></geometry><material>"
               f"<ambient>{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1</ambient><diffuse>{c[0]:.3f} {c[1]:.3f} {c[2]:.3f} 1</diffuse>"
               "</material></visual>")
    body = "\n".join(vis)
    return (f'<?xml version="1.0" ?>\n<sdf version="1.9">\n  <model name="{name}">\n    <static>true</static>\n'
            f'    <link name="link">\n{body}\n    </link>\n  </model>\n</sdf>\n')


def terrain_world(world_sdf: str, terrain_model_dir: Path) -> str:
    """Patch chase world with procedural terrain: strip visual of 'ground' (keeping collision plane) and include terrain."""
    import re
    s, k = re.subn(r'(<model name="ground">.*?)<visual name="visual">.*?</visual>\s*', r"\1", world_sdf, count=1,
                   flags=re.S)
    if k != 1:
        raise ValueError("ground model visual element not found in world SDF")
    inc = (f"\n    <include>\n      <uri>file://{Path(terrain_model_dir).resolve()}</uri>\n      <name>terrain</name>\n"
           f"      <pose>0 0 0 0 0 0</pose>\n    </include>\n")
    s, k = re.subn(r'(\n\s*<model name="ground">)', inc.rstrip("\n") + r"\1", s, count=1)
    if k != 1:
        raise ValueError("failed to insert terrain include into world SDF")
    meta = Path(terrain_model_dir) / "terrain.json"
    if meta.is_file() and json.loads(meta.read_text()).get("spec", {}).get("theme") == "military":
        s = th_.tower_world(s)                           # BASE = control tower; drone spawns on roof deck
    return s
