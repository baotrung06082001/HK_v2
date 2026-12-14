"""sim/military_base.py -- custom airbase layout for the "military" terrain theme (seed 5).

Includes a low-poly mesh builder (Mesh), asset library (fighters, transports, UCAVs, helicopters, tanks, vehicles,
hardened aircraft shelters, hangars, barracks, radars, watchtowers, fences, etc.), ground markings (runways,
taxiways, emblem), and base placement logic.
All objects are visual-only (no collisions). Model coordinates: x right, y nose (North at yaw = 0), z up; ENU world [m].
NumPy-only; invoked from sim/terrain_themes.populate.
"""
from __future__ import annotations

import math

import numpy as np

from sim.terrain_themes import (C_APRON, C_BASE_GRASS, C_LOT, C_MARK, C_RUNWAY, C_YELLOW, MILITARY_BOX, RUNWAY,
                                RUNWAY2, WORKSHOPS)

C_SHOULDER = (0.50, 0.49, 0.45)
C_JOINT = (0.55, 0.55, 0.53)
C_RUBBER = (0.15, 0.15, 0.16)
C_STAIN = (0.42, 0.41, 0.40)
C_BLACK = (0.08, 0.08, 0.08)
C_NAVY = (0.09, 0.16, 0.34)
C_SAND = (0.66, 0.58, 0.42)
C_INFIELD = (0.40, 0.43, 0.25)
C_ROAD = (0.30, 0.30, 0.32)


# ------------------------------------------------------------------ mesh
class Mesh:
    """List of (material, 3x3 triangle) entries. Sub-volumes are convex so normals are oriented outward from centroids."""

    def __init__(self, name: str = ""):
        self.name = name
        self.t: list = []

    def face(self, mat, pts, hint) -> None:
        """Planar convex polygon with outward normal aligned to hint."""
        P = [np.asarray(p, float) for p in pts]
        for k in range(1, len(P) - 1):
            a, b, c = P[0], P[k], P[k + 1]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-9:
                continue
            if np.dot(n, hint) < 0:
                b, c = c, b
            self.t.append((mat, np.array([a, b, c])))

    def hull(self, mat, r0, r1, cap0=True, cap1=True, top=None) -> None:
        """Lofted solid between two matching vertex rings."""
        r0, r1 = np.asarray(r0, float), np.asarray(r1, float)
        n = len(r0)
        c = (r0.mean(0) + r1.mean(0)) / 2
        for k in range(n):
            q = [r0[k], r0[(k + 1) % n], r1[(k + 1) % n], r1[k]]
            self.face(mat, q, np.mean(q, axis=0) - c)
        if cap0:
            self.face(mat, r0, r0.mean(0) - c)
        if cap1:
            self.face(top or mat, r1, r1.mean(0) - c)

    def prism(self, mat, poly, z0, z1, top_poly=None, top=None) -> None:
        q = poly if top_poly is None else top_poly
        self.hull(mat, [(x, y, z0) for x, y in poly], [(x, y, z1) for x, y in q], top=top)

    def box(self, mat, x, y, z0, wx, wy, h, yaw=0.0, top=None) -> None:
        c, s = math.cos(yaw), math.sin(yaw)
        P = [(x + c * dx - s * dy, y + s * dx + c * dy)
             for dx, dy in ((-wx / 2, -wy / 2), (wx / 2, -wy / 2), (wx / 2, wy / 2), (-wx / 2, wy / 2))]
        self.prism(mat, P, z0, z0 + h, top=top)

    def side(self, mat, profile_yz, x0, x1) -> None:
        """Convex y-z profile extruded along x."""
        self.hull(mat, [(x0, y, z) for y, z in profile_yz], [(x1, y, z) for y, z in profile_yz])

    def loft(self, mat, stations, n=10, x=0.0) -> None:
        """Body of revolution along y: stations = [(y, rx, rz, zc)]."""
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        rings = [[(x + rx * math.cos(a), y, zc + rz * math.sin(a)) for a in ang] for y, rx, rz, zc in stations]
        for i in range(len(rings) - 1):
            self.hull(mat, rings[i], rings[i + 1], cap0=i == 0, cap1=i == len(rings) - 2)

    def tube(self, mat, p0, p1, r, n=8, r1=None) -> None:
        """Cylinder / frustum between two arbitrary 3D points."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        d = p1 - p0
        d /= np.linalg.norm(d)
        u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        v = np.cross(d, u)
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        ring = lambda p, rr: [p + rr * (math.cos(a) * u + math.sin(a) * v) for a in ang]  # noqa: E731
        self.hull(mat, ring(p0, r), ring(p1, r if r1 is None else r1))

    def ball(self, mat, c, r, n=14, m=8, hemi=False) -> None:
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        lat = np.linspace(0 if hemi else -math.pi / 2, math.pi / 2, m + 1)
        rings = [[(c[0] + r * math.cos(t) * math.cos(a), c[1] + r * math.cos(t) * math.sin(a), c[2] + r * math.sin(t))
                  for a in ang] for t in lat]
        for i in range(m):
            self.hull(mat, rings[i], rings[i + 1], cap0=hemi and i == 0, cap1=False)

    def dish(self, mat, back, c, R, depth, el_deg, n=14, m=3) -> None:
        """Double-sided parabolic dish facing +y, elevated by el_deg."""
        el = math.radians(el_deg)
        a = np.array([0.0, math.cos(el), math.sin(el)])
        u = np.array([1.0, 0.0, 0.0])
        v = np.cross(a, u)
        ang = np.linspace(0, 2 * math.pi, n + 1)
        P = lambda s, t: np.asarray(c, float) + a * depth * s * s + R * s * (math.cos(t) * u + math.sin(t) * v)  # noqa
        for i in range(m):
            s0, s1 = i / m, (i + 1) / m
            for k in range(n):
                q = [P(s0, ang[k]), P(s1, ang[k]), P(s1, ang[k + 1]), P(s0, ang[k + 1])]
                self.face(mat, q, a)
                self.face(back, q, -a)

    def add(self, other: "Mesh", x=0.0, y=0.0, z=0.0, yaw=0.0) -> None:
        for mat, tri in other.transformed(x, y, yaw):
            self.t.append((mat, tri + (0, 0, z)))

    def transformed(self, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        for mat, tri in self.t:
            yield mat, tri @ R.T + (x, y, 0)

    def bounds(self):
        V = np.concatenate([tri for _, tri in self.t])
        return V.min(0), V.max(0)

    def footprint(self, x, y, yaw) -> np.ndarray:
        lo, hi = self.bounds()
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([(x + c * dx - s * dy, y + s * dx + c * dy)
                         for dx, dy in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))])


# ------------------------------------------------------------------ aircraft
def _wheel(m: Mesh, x, y, r, w=0.3) -> None:
    m.tube("tire", (x - w / 2, y, r), (x + w / 2, y, r), r, n=10)
    m.tube("metal", (x - w / 2 - 0.02, y, r), (x + w / 2 + 0.02, y, r), r * 0.45, n=8)


def _gear(m: Mesh, x, y, top_z, r, top_x=None) -> None:
    m.tube("metal", (x if top_x is None else top_x, y, top_z), (x, y, r), 0.1, n=6)
    _wheel(m, x, y, r)


def _missile(m: Mesh, x, y, z, length=3.2, r=0.13) -> None:
    m.tube("white", (x, y, z), (x, y + length, z), r)
    m.tube("red", (x, y + length, z), (x, y + length + 0.5, z), r, r1=0.01)
    m.box("jet_dark", x, y + 0.25, z - 0.02, 0.7, 0.4, 0.04)
    m.box("jet_dark", x, y + 0.25, z - 0.35, 0.04, 0.4, 0.7)


def fighter() -> Mesh:
    """Twin-engine fighter with canted twin vertical tails; ~20 m long, ~13 m wingspan."""
    m = Mesh("fighter")
    m.loft("jet", [(-8.6, 0.9, 0.55, 2.3), (-6, 1.45, 0.75, 2.3), (-1, 1.55, 0.85, 2.35), (3, 1.05, 0.85, 2.4),
                   (6.5, 0.75, 0.7, 2.4), (9, 0.42, 0.4, 2.38)])
    m.loft("jet_dark", [(9, 0.42, 0.4, 2.38), (10.9, 0.02, 0.02, 2.35)])
    m.loft("canopy", [(2.6, 0.1, 0.1, 3.1), (4.0, 0.55, 0.65, 3.15), (5.6, 0.5, 0.55, 3.1), (7.2, 0.08, 0.08, 2.9)], n=8)
    for s in (-1, 1):
        m.side("jet2", [(-3.5, 1.55), (2.6, 1.55), (3.8, 2.5), (-3.5, 2.5)], s * 1.15, s * 1.85)     # intakes
        m.box("jet_dark", s * 1.5, 3.2, 1.75, 0.5, 0.2, 0.55)
        m.prism("jet", [(s * 1.3, 2.4), (s * 6.6, -3.0), (s * 6.6, -4.6), (s * 1.3, -4.8)], 2.15, 2.33)  # wings
        m.box("red", s * 6.6, -3.8, 2.18, 0.25, 1.4, 0.15)
        m.prism("jet2", [(s * 1.2, -6.0), (s * 4.3, -8.6), (s * 4.3, -9.7), (s * 1.2, -9.0)], 2.2, 2.34)
        fin = [(-4.6, 2.9), (-7.4, 5.8), (-8.9, 5.8), (-8.5, 2.9)]
        m.hull("jet2", [(s * (1.1 + 0.28 * (z - 2.9)), y, z) for y, z in fin],
               [(s * (1.25 + 0.28 * (z - 2.9)), y, z) for y, z in fin])
        m.tube("dark", (s * 0.66, -8.4, 2.3), (s * 0.66, -9.7, 2.3), 0.58, n=10, r1=0.46)
        m.tube("orange", (s * 0.66, -9.68, 2.3), (s * 0.66, -9.72, 2.3), 0.32, n=10)
        for x in (3.3, 5.0):
            _missile(m, s * x, -4.0, 1.88)
        _gear(m, s * 1.9, -2.2, 1.8, 0.45, top_x=s * 1.4)
    _gear(m, 0.0, 5.2, 1.8, 0.35)
    return m


def delta_fighter() -> Mesh:
    """Single-engine delta-wing fighter with canards; ~17 m long."""
    m = Mesh("delta")
    m.loft("jet2", [(-7.4, 0.75, 0.7, 2.2), (-3, 1.0, 0.85, 2.2), (2, 0.85, 0.9, 2.25), (5.5, 0.6, 0.65, 2.25),
                    (8, 0.3, 0.3, 2.2)])
    m.loft("jet_dark", [(8, 0.3, 0.3, 2.2), (9.6, 0.02, 0.02, 2.18)])
    m.loft("canopy", [(2.2, 0.1, 0.1, 2.95), (3.4, 0.46, 0.55, 3.0), (5.0, 0.4, 0.45, 2.95), (6.4, 0.06, 0.06, 2.7)], n=8)
    m.loft("jet_dark", [(0.0, 0.4, 0.3, 1.35), (3.6, 0.6, 0.42, 1.45)], n=8)                        # ventral intake
    for s in (-1, 1):
        m.prism("jet", [(s * 0.8, 2.6), (s * 5.4, -4.4), (s * 5.4, -5.5), (s * 0.8, -5.8)], 1.95, 2.11)
        m.prism("jet", [(s * 0.7, 5.4), (s * 2.7, 3.6), (s * 2.7, 3.0), (s * 0.7, 3.4)], 2.55, 2.65)
        _missile(m, s * 5.4, -5.6, 2.0, 2.6, 0.1)
        _missile(m, s * 2.9, -4.2, 1.65, 3.0, 0.14)
        _gear(m, s * 1.5, -2.0, 1.7, 0.42, top_x=s * 0.8)
    m.side("jet", [(-3.0, 2.9), (-6.2, 5.6), (-7.5, 5.6), (-7.2, 2.9)], -0.08, 0.08)
    m.box("red", 0.0, -6.85, 5.1, 0.2, 1.2, 0.3)
    m.tube("dark", (0, -7.2, 2.2), (0, -8.4, 2.2), 0.7, n=10, r1=0.55)
    _gear(m, 0.0, 4.4, 1.6, 0.33)
    return m


def ucav() -> Mesh:
    """Long-wing reconnaissance/strike UAV with V-tail and pusher propeller."""
    m = Mesh("ucav")
    m.loft("concrete", [(-5.4, 0.3, 0.3, 1.7), (-3, 0.55, 0.55, 1.7), (2, 0.55, 0.62, 1.75), (3.8, 0.55, 0.8, 1.9),
                        (5.0, 0.3, 0.4, 1.8), (5.4, 0.05, 0.05, 1.75)], n=8)
    for s in (-1, 1):
        m.prism("concrete", [(0.0, 0.8), (s * 9.5, 0.1), (s * 9.5, -0.45), (0.0, -0.8)], 1.78, 1.9)
        fin = [(-3.9, 1.9), (-5.0, 3.3), (-5.8, 3.3), (-5.3, 1.9)]
        m.hull("jet", [(s * (0.2 + 0.8 * (z - 1.9)), y, z) for y, z in fin],
               [(s * (0.32 + 0.8 * (z - 1.9)), y, z) for y, z in fin])
        _missile(m, s * 2.6, -0.9, 1.45, 1.6, 0.09)
        _gear(m, s * 1.5, -0.8, 1.55, 0.3, top_x=s * 0.35)
    m.ball("canopy", (0, 3.7, 1.0), 0.38, n=10, m=6)
    m.tube("metal", (0, -5.4, 1.7), (0, -5.9, 1.7), 0.16, r1=0.05)
    m.box("dark", 0, -5.6, 0.8, 0.16, 0.06, 1.8)
    m.box("dark", 0, -5.6, 1.62, 1.8, 0.06, 0.16)
    _gear(m, 0.0, 3.6, 1.3, 0.28)
    return m


def transport(awacs: bool = False) -> Mesh:
    """Four-engine high-wing turboprop transport; awacs=True adds dorsal rotodome."""
    m = Mesh("awacs" if awacs else "transport")
    body = "concrete" if awacs else "olive_light"
    m.loft(body, [(-17.5, 0.5, 0.6, 6.2), (-11, 1.9, 1.9, 5.0), (-5, 2.5, 2.6, 4.4), (9, 2.5, 2.6, 4.4),
                  (13, 2.25, 2.3, 4.3), (16, 1.3, 1.35, 3.9), (17.4, 0.15, 0.15, 3.7)], n=14)
    m.loft("canopy", [(12.6, 0.3, 0.2, 6.4), (13.8, 1.55, 0.55, 5.9), (15.3, 1.1, 0.4, 5.0)], n=10)
    for s in (-1, 1):
        m.prism(body, [(0.0, 4.8), (s * 20.5, 2.9), (s * 20.5, 0.7), (0.0, -0.2)], 6.8, 7.25)
        for x in (5.8, 11.6):
            m.loft("jet_dark", [(1.0, 0.45, 0.45, 6.55), (3.0, 0.8, 0.8, 6.5), (6.0, 0.7, 0.7, 6.5),
                                (6.9, 0.2, 0.2, 6.5)], n=10, x=s * x)
            m.box("dark", s * x, 6.95, 4.4, 0.3, 0.1, 4.2)
            m.box("dark", s * x, 6.95, 6.35, 4.2, 0.1, 0.3)
        m.side("olive_dark" if not awacs else "jet", [(-5.5, 1.4), (4.5, 1.4), (5.5, 3.0), (-6.0, 3.0)], s * 2.0, s * 3.2)
        for y in (-2.2, 0.4):
            _wheel(m, s * 2.9, y, 0.85, 0.5)
        m.prism(body, [(0.0, -14.6), (s * 8.0, -16.8), (s * 8.0, -18.1), (0.0, -18.0)], 12.45, 12.75)
    m.side("jet2", [(-9.5, 6.3), (-14.8, 12.6), (-18.0, 12.6), (-17.0, 6.4)], -0.22, 0.22)
    m.box("red" if not awacs else "blue", 0, -16.2, 11.2, 0.5, 2.6, 0.7)
    _gear(m, 0.0, 12.5, 2.2, 0.6)
    if awacs:
        for s in (-1, 1):
            m.tube("jet_dark", (s * 1.4, -5.0, 6.6), (s * 0.9, -5.0, 9.6), 0.25)
        m.tube("white", (0, -5, 9.6), (0, -5, 10.05), 3.0, n=20, r1=5.0)
        m.tube("jet_dark", (0, -5, 10.05), (0, -5, 10.45), 5.0, n=20)
        m.tube("white", (0, -5, 10.45), (0, -5, 10.9), 5.0, n=20, r1=3.0)
    return m


def _rotor(m: Mesh, x, y, z, radius, blades, phase) -> None:
    m.tube("dark", (x, y, z - 0.7), (x, y, z + 0.15), 0.18)
    for k in range(blades):
        a = phase + 2 * math.pi * k / blades
        m.box("dark", x + radius / 2 * math.cos(a), y + radius / 2 * math.sin(a), z, radius, 0.42, 0.07, yaw=a)


def attack_helicopter() -> Mesh:
    m = Mesh("attack_heli")
    m.loft("olive_dark", [(-2.4, 0.45, 0.7, 2.1), (0, 0.8, 1.05, 1.95), (2.4, 0.75, 0.9, 1.85), (4.6, 0.42, 0.5, 1.65),
                          (5.4, 0.05, 0.05, 1.55)], n=10)
    m.loft("canopy", [(0.4, 0.1, 0.1, 3.0), (1.3, 0.5, 0.6, 2.85), (2.4, 0.42, 0.45, 2.7), (3.0, 0.48, 0.55, 2.4),
                      (4.4, 0.1, 0.1, 1.95)], n=8)
    m.loft("olive", [(-9.4, 0.16, 0.22, 2.45), (-2.4, 0.45, 0.6, 2.2)], n=8)
    m.side("olive", [(-8.0, 2.5), (-9.3, 4.3), (-10.1, 4.3), (-9.6, 2.4)], -0.1, 0.1)
    for s in (-1, 1):
        m.loft("olive", [(-1.8, 0.3, 0.3, 2.7), (-0.6, 0.52, 0.52, 2.75), (1.0, 0.45, 0.45, 2.75),
                         (1.4, 0.2, 0.2, 2.75)], n=8, x=s * 0.9)
        m.prism("olive", [(s * 0.6, 0.6), (s * 2.9, 0.2), (s * 2.9, -0.7), (s * 0.6, -0.9)], 1.7, 1.85)
        m.tube("dark", (s * 2.0, -0.9, 1.4), (s * 2.0, 0.9, 1.4), 0.3)
        _missile(m, s * 2.9, -0.9, 1.45, 1.4, 0.09)
        m.prism("olive", [(s * 0.1, -7.6), (s * 1.8, -8.0), (s * 1.8, -8.6), (s * 0.1, -8.7)], 2.4, 2.5)
        _gear(m, s * 1.3, 1.2, 1.3, 0.35, top_x=s * 0.6)
    _gear(m, 0.0, -6.0, 1.9, 0.22)
    m.ball("dark", (0, 4.3, 0.95), 0.32, n=8, m=5)
    m.tube("dark", (0, 4.4, 0.9), (0, 5.9, 0.9), 0.07, n=6)
    _rotor(m, 0.0, -0.2, 3.85, 7.2, 4, 0.5)
    m.box("dark", 0.28, -9.6, 2.35, 0.08, 0.28, 2.6)
    m.box("dark", 0.28, -9.6, 3.5, 0.08, 2.6, 0.28)
    return m


def utility_helicopter() -> Mesh:
    m = Mesh("utility_heli")
    m.loft("olive", [(-3.0, 0.85, 0.9, 2.2), (-1.4, 1.4, 1.3, 2.0), (2.8, 1.4, 1.3, 2.0), (4.4, 1.05, 1.0, 1.85),
                     (5.3, 0.2, 0.3, 1.6)], n=12)
    m.loft("canopy", [(3.0, 0.4, 0.2, 3.2), (4.2, 1.0, 0.6, 2.4), (5.1, 0.3, 0.3, 1.9)], n=10)
    m.loft("olive", [(-9.6, 0.18, 0.25, 2.7), (-3.0, 0.6, 0.65, 2.45)], n=8)
    m.side("olive_dark", [(-8.4, 2.8), (-9.6, 4.8), (-10.4, 4.8), (-9.9, 2.7)], -0.1, 0.1)
    for s in (-1, 1):
        m.box("canopy", s * 1.41, 0.8, 1.7, 0.04, 2.2, 1.0)
        m.tube("dark", (s * 1.5, -2.0, 0.12), (s * 1.5, 3.4, 0.12), 0.11, n=6)
        for y in (-0.8, 2.2):
            m.tube("dark", (s * 1.5, y, 0.12), (s * 0.9, y, 1.0), 0.08, n=6)
        m.prism("olive", [(s * 0.1, -7.8), (s * 2.0, -8.2), (s * 2.0, -8.9), (s * 0.1, -9.0)], 2.65, 2.77)
    m.box("olive_dark", 0, 0.2, 3.1, 1.8, 3.6, 0.7)
    _rotor(m, 0.0, 0.3, 4.45, 8.2, 4, 0.2)
    m.box("dark", 0.3, -9.9, 2.8, 0.08, 0.28, 2.6)
    m.box("dark", 0.3, -9.9, 3.95, 0.08, 2.6, 0.28)
    return m


# ------------------------------------------------------------------ vehicles
def tank() -> Mesh:
    m = Mesh("tank")
    for s in (-1, 1):
        m.side("tire", [(-3.5, 0.35), (-3.0, 0.0), (3.0, 0.0), (3.6, 0.55), (3.3, 1.0), (-3.4, 1.0)], s * 1.15, s * 1.75)
        for y in (-2.6, -1.3, 0.0, 1.3, 2.6):
            m.tube("olive_dark", (s * 1.74, y, 0.45), (s * 1.8, y, 0.45), 0.38, n=10)
        m.box("olive", s * 1.55, 0.0, 0.92, 0.62, 6.9, 0.22)
    m.side("olive", [(-3.4, 0.7), (2.8, 0.7), (3.6, 1.1), (2.4, 1.6), (-3.4, 1.65)], -1.2, 1.2)
    hexa = [(-1.3, -2.0), (1.3, -2.0), (1.6, -0.2), (0.85, 1.5), (-0.85, 1.5), (-1.6, -0.2)]
    m.prism("olive_dark", hexa, 1.62, 2.5, top_poly=[(x * 0.76, y * 0.84) for x, y in hexa], top="olive")
    m.box("olive_dark", 0, -2.2, 1.75, 2.1, 0.7, 0.55)
    m.box("olive_dark", 0, 1.45, 1.8, 0.9, 0.6, 0.5)
    m.tube("dark", (0, 1.6, 2.05), (0, 6.0, 2.05), 0.12)
    m.tube("dark", (0, 3.7, 2.05), (0, 4.3, 2.05), 0.18)
    m.tube("dark", (0, 5.9, 2.05), (0, 6.35, 2.05), 0.17)
    for x, y in ((-0.55, -0.5), (0.6, -0.2)):
        m.tube("olive", (x, y, 2.45), (x, y, 2.68), 0.4, n=10)
    m.tube("dark", (0.6, 0.0, 2.7), (0.6, 1.2, 2.8), 0.05, n=6)
    m.tube("dark", (-0.9, -1.6, 2.4), (-0.9, -1.8, 4.6), 0.025, n=4)
    return m


def _cab(m: Mesh, mat, y0, z0=1.0, w=2.5) -> None:
    m.side(mat, [(y0, z0), (y0 + 2.3, z0), (y0 + 2.3, z0 + 1.2), (y0 + 1.7, z0 + 2.1), (y0, z0 + 2.1)], -w / 2, w / 2)
    m.hull("canopy", [(-w / 2 + 0.15, y0 + 2.28, z0 + 1.28), (w / 2 - 0.15, y0 + 2.28, z0 + 1.28),
                      (w / 2 - 0.15, y0 + 1.78, z0 + 2.03), (-w / 2 + 0.15, y0 + 1.78, z0 + 2.03)],
           [(-w / 2 + 0.15, y0 + 2.33, z0 + 1.31), (w / 2 - 0.15, y0 + 2.33, z0 + 1.31),
            (w / 2 - 0.15, y0 + 1.83, z0 + 2.06), (-w / 2 + 0.15, y0 + 1.83, z0 + 2.06)])
    for s in (-1, 1):
        m.box("canopy", s * w / 2, y0 + 1.1, z0 + 1.25, 0.05, 1.2, 0.65)
        m.box("white", s * 0.85, y0 + 2.33, z0 + 0.35, 0.3, 0.06, 0.25)


def truck(kind: str = "cargo") -> Mesh:
    """cargo (canvas top) | fuel (tanker) | fire (fire engine)."""
    m = Mesh(f"truck_{kind}")
    body = "red" if kind == "fire" else "olive"
    for s in (-1, 1):
        for y in (-2.7, -1.35, 2.7):
            _wheel(m, s * 1.15, y, 0.62, 0.42)
    m.box("dark", 0, -0.2, 0.75, 1.9, 7.4, 0.35)
    _cab(m, body, 1.6)
    if kind == "fuel":
        m.tube("olive_light", (0, -3.8, 2.25), (0, 1.3, 2.25), 1.2, n=14)
        for y in (-2.9, -1.2, 0.5):
            m.tube("dark", (0, y, 2.25), (0, y + 0.18, 2.25), 1.24, n=14)
    elif kind == "fire":
        m.box("red", 0, -1.25, 1.1, 2.5, 5.1, 1.7, top="metal")
        for s in (-1, 1):
            m.box("white", s * 1.26, -1.25, 1.9, 0.03, 4.8, 0.25)
            m.tube("metal", (s * 0.5, -3.9, 3.0), (s * 0.5, 1.4, 3.35), 0.07, n=6)
        for k in range(9):
            m.box("metal", 0, -3.6 + 0.6 * k, 3.02 + 0.04 * k, 1.0, 0.08, 0.05)
        m.box("blue", 0, 2.5, 3.12, 1.4, 0.35, 0.22)
    else:
        m.box("olive_dark", 0, -1.2, 1.1, 2.5, 5.2, 0.55)
        m.loft("sand", [(-3.75, 1.22, 1.15, 1.9), (1.3, 1.22, 1.15, 1.9)], n=12)
    return m


def jeep() -> Mesh:
    m = Mesh("jeep")
    for s in (-1, 1):
        for y in (-1.3, 1.35):
            _wheel(m, s * 0.95, y, 0.45, 0.32)
    m.side("olive", [(-2.1, 0.55), (2.1, 0.55), (2.1, 1.15), (0.8, 1.3), (-2.1, 1.3)], -0.9, 0.9)
    m.box("canopy", 0, 0.75, 1.3, 1.65, 0.1, 0.6)
    for s in (-1, 1):
        m.tube("dark", (s * 0.8, -0.8, 1.3), (s * 0.8, -0.8, 2.15), 0.06, n=6)
        m.box("olive_dark", s * 0.42, -0.1, 1.3, 0.55, 0.55, 0.4)
        m.box("white", s * 0.6, 2.12, 0.85, 0.28, 0.05, 0.2)
    m.tube("dark", (-0.8, -0.8, 2.15), (0.8, -0.8, 2.15), 0.06, n=6)
    m.tube("tire", (0, -2.15, 1.0), (0, -2.45, 1.0), 0.42, n=10)
    return m


def sam_launcher() -> Mesh:
    """Mobile SAM launcher: 4 missile canisters elevated at ~35 deg."""
    m = Mesh("sam")
    for s in (-1, 1):
        for y in (-3.4, -1.9, 1.5, 3.0):
            _wheel(m, s * 1.3, y, 0.6, 0.45)
    m.box("olive_dark", 0, -0.4, 0.8, 2.4, 8.6, 0.6)
    _cab(m, "olive", 3.2, 1.0, 2.8)
    m.tube("dark", (0, -1.6, 1.4), (0, -1.6, 1.95), 1.1, n=12)
    d = np.array([0.0, math.cos(math.radians(35)), math.sin(math.radians(35))])
    for x in (-0.85, 0.85):
        for dz in (0.0, 1.0):
            p0 = np.array([x, -3.6, 2.3 + dz])
            m.tube("olive_light", p0, p0 + 5.6 * d, 0.45, n=10)
            m.tube("red", p0 + 5.55 * d, p0 + 5.7 * d, 0.34, n=10)
        m.tube("metal", (x * 0.6, 0.2, 1.5), (x, -1.0, 4.0), 0.12, n=6)
    return m


# ------------------------------------------------------------------ structures
def _lattice(m: Mesh, half0, half1, z0, z1, mat="metal", r=0.14, levels=3) -> None:
    corner = lambda h, z, sx, sy: np.array([sx * h, sy * h, z])  # noqa: E731
    sq = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    z0 = max(z0, 0.5 * r)                                    # keep sloped leg ends above ground
    for sx, sy in sq:
        m.tube(mat, corner(half0, z0, sx, sy), corner(half1, z1, sx, sy), r, n=6)
    for k in range(levels):
        za, zb = z0 + (z1 - z0) * k / levels, z0 + (z1 - z0) * (k + 1) / levels
        ha, hb = (half0 + (half1 - half0) * (z - z0) / (z1 - z0) for z in (za, zb))
        for i in range(4):
            a, b = sq[i], sq[(i + 1) % 4]
            m.tube(mat, corner(ha, za, *a), corner(hb, zb, *b), r * 0.5, n=4)
            m.tube(mat, corner(ha, za, *b), corner(hb, zb, *a), r * 0.5, n=4)
            m.tube(mat, corner(hb, zb, *a), corner(hb, zb, *b), r * 0.5, n=4)


def watchtower() -> Mesh:
    m = Mesh("watchtower")
    _lattice(m, 2.1, 1.5, 0.0, 8.0, "olive_dark", 0.14, 3)
    m.box("wood", 0, 0, 8.0, 4.2, 4.2, 0.2)
    for sx, sy, wx, wy in ((0, 1, 4.0, 0.15), (0, -1, 4.0, 0.15), (1, 0, 0.15, 4.0), (-1, 0, 0.15, 4.0)):
        m.box("tan", sx * 1.95, sy * 1.95, 8.2, wx, wy, 1.1)
    for sx in (-1.9, 1.9):
        for sy in (-1.9, 1.9):
            m.box("olive_dark", sx, sy, 9.3, 0.18, 0.18, 1.4)
    m.prism("olive", [(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)], 10.7, 11.9,
            top_poly=[(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)])
    for x in (-0.35, 0.35):
        m.tube("metal", (x, -2.6, 0.06), (x, -2.0, 8.2), 0.05, n=4)
    for k in range(1, 16):
        m.box("metal", 0, -2.6 + 0.6 * k / 16, 8.2 * k / 16, 0.7, 0.05, 0.05)
    m.tube("white", (1.6, 2.0, 9.6), (1.6, 2.6, 9.5), 0.22, r1=0.34)
    return m


def floodlight() -> Mesh:
    m = Mesh("floodlight")
    m.tube("metal", (0, 0, 0), (0, 0, 16.0), 0.22, r1=0.12)
    m.box("dark", 0, 0, 16.0, 2.6, 0.2, 0.15)
    for x in (-1.1, -0.38, 0.38, 1.1):
        m.box("white", x, 0.18, 15.95, 0.52, 0.28, 0.45)
    return m


def flagpole(color: str = "blue") -> Mesh:
    m = Mesh("flag")
    m.box("concrete", 0, 0, 0, 1.2, 1.2, 0.4)
    m.tube("metal", (0, 0, 0.4), (0, 0, 12.6), 0.09, r1=0.06)
    m.ball("yellow", (0, 0, 12.75), 0.18, n=8, m=5)
    m.box(color, 1.8, 0, 10.2, 3.5, 0.05, 2.2)
    m.box("white", 1.8, 0, 11.1, 3.5, 0.09, 0.4)
    return m


def windsock() -> Mesh:
    m = Mesh("windsock")
    m.tube("metal", (0, 0, 0), (0, 0, 6.5), 0.1)
    for k in range(4):
        m.tube("orange" if k % 2 == 0 else "white", (k * 0.9, 0, 6.4 - 0.12 * k), ((k + 1) * 0.9, 0, 6.28 - 0.12 * k),
               0.6 - 0.1 * k, n=10, r1=0.5 - 0.1 * k)
    return m


def sandbags() -> Mesh:
    """Curved two-layer sandbag emplacement."""
    m = Mesh("sandbags")
    for layer, n, off in ((0, 11, 0.0), (1, 10, 0.5)):
        for k in range(n):
            a = math.radians(20 + 14 * (k + off))
            x, y = 3.2 * math.cos(a), 3.2 * math.sin(a)
            m.box("sand", x, y, 0.35 * layer, 0.75, 0.45, 0.34, yaw=a + math.pi / 2)
    m.tube("dark", (0, 1.8, 1.0), (0, 3.9, 1.15), 0.07, n=6)
    m.tube("olive_dark", (0, 1.8, 0.0), (0, 1.8, 1.0), 0.12, n=6)
    return m


def barrier() -> Mesh:
    m = Mesh("barrier")
    m.side("concrete", [(-0.35, 0.0), (0.35, 0.0), (0.14, 0.9), (-0.14, 0.9)], -1.4, 1.4)
    for x in (-0.9, 0.3):
        m.box("orange", x, 0, 0.62, 0.5, 0.36, 0.12)
    return m


def crates() -> Mesh:
    m = Mesh("crates")
    for x, y, z, c in ((0, 0, 0, "wood"), (1.4, 0.1, 0, "olive_dark"), (0.1, 1.4, 0, "wood"), (0.6, 0.2, 1.2, "tan")):
        m.box(c, x, y, z, 1.2, 1.2, 1.2)
        m.box("dark", x, y, z + 0.55, 1.24, 1.24, 0.08)
    return m


def tent() -> Mesh:
    m = Mesh("tent")
    prof = [(-3.0, 0.0), (3.0, 0.0), (3.0, 1.5), (0.0, 3.1), (-3.0, 1.5)]
    m.hull("olive", [(x, -4.0, z) for x, z in prof], [(x, 4.0, z) for x, z in prof])
    m.box("dark", 0, 4.02, 0, 1.4, 0.05, 2.1)
    return m


def container(color: str) -> Mesh:
    m = Mesh("container")
    m.box(color, 0, 0, 0, 12.2, 2.5, 2.6)
    for x in np.linspace(-5.6, 5.6, 9):
        m.box(color, x, 0, 0.1, 0.18, 2.62, 2.4)
    m.box("dark", 6.12, 0, 0.1, 0.05, 0.1, 2.4)
    return m


def building(w, l, h, wall="tan", trim="olive_dark", roof="metal") -> Mesh:
    """Flat-roof building w (x) x l (y) x h with per-floor windows, south entrance, parapet, and rooftop HVAC."""
    m = Mesh("building")
    m.box(wall, 0, 0, 0, w, l, h, top=roof)
    floors = max(1, int(h // 3.2))
    for f in range(floors):
        z = 1.1 + f * (h - 0.6) / floors
        for x in np.arange(-w / 2 + 1.5, w / 2 - 1.0, 2.4):
            for s in (-1, 1):
                if not (f == 0 and s < 0 and abs(x) < 1.8):
                    m.box("canopy", x, s * (l / 2 + 0.02), z, 1.3, 0.06, 1.2)
        for y in np.arange(-l / 2 + 1.5, l / 2 - 1.0, 2.4):
            for s in (-1, 1):
                m.box("canopy", s * (w / 2 + 0.02), y, z, 0.06, 1.3, 1.2)
    m.box("dark", 0, -l / 2 - 0.03, 0, 2.4, 0.08, 2.6)
    m.box(trim, 0, -l / 2 - 0.8, 2.75, 4.0, 1.6, 0.18)
    for s in (-1, 1):
        m.box(trim, 0, s * (l / 2 - 0.1), h, w, 0.2, 0.55)
        m.box(trim, s * (w / 2 - 0.1), 0, h, 0.2, l, 0.55)
    m.box("metal", -w / 4, 0, h, 2.2, 1.8, 0.9, top="dark")
    m.box("concrete", w / 4, l / 6, h, 1.6, 1.6, 1.4)
    m.tube("metal", (w / 3, -l / 5, h), (w / 3, -l / 5, h + 3.2), 0.07, n=6)
    return m


def barracks() -> Mesh:
    """Gable-roof barracks 34 (x) x 11 (y)."""
    m = Mesh("barracks")
    m.box("tan", 0, 0, 0, 34, 11, 3.4)
    prof = [(-6.0, 3.4), (6.0, 3.4), (0.0, 5.8)]
    m.side("olive_dark", prof, -17.4, 17.4)
    for x in np.arange(-15.0, 15.5, 3.0):
        for s in (-1, 1):
            m.box("canopy", x, s * 5.52, 1.1, 1.3, 0.06, 1.2)
            m.box("white", x, s * 5.56, 1.02, 1.5, 0.05, 0.1)
    for s in (-1, 1):
        m.box("dark", s * 17.02, 0, 0, 0.06, 1.8, 2.4)
    for x in (-10.0, 0.0, 10.0):
        m.tube("metal", (x, 1.4, 4.6), (x, 1.4, 5.9), 0.25)
    return m


def shelter() -> Mesh:
    """Arched concrete hardened aircraft shelter opening toward +y."""
    m = Mesh("shelter")
    W, D, H, t, n = 24.0, 26.0, 9.0, 0.9, 12
    ang = np.linspace(0, math.pi, n + 1)
    out = [(-W / 2 * math.cos(a), H * math.sin(a)) for a in ang]
    inn = [(-(W / 2 - t) * math.cos(a), (H - t) * math.sin(a)) for a in ang]
    y0, y1 = -D / 2, D / 2
    for k in range(n):
        mid = np.array([(out[k][0] + out[k + 1][0]) / 2, 0.0, (out[k][1] + out[k + 1][1]) / 2])
        quad = lambda p, k=k: [(p[k][0], y0, p[k][1]), (p[k + 1][0], y0, p[k + 1][1]),  # noqa: E731
                               (p[k + 1][0], y1, p[k + 1][1]), (p[k][0], y1, p[k][1])]
        m.face("concrete" if k % 3 else "olive_light", quad(out), mid)
        m.face("jet_dark", quad(inn), -mid)
        rim = [(out[k][0], y1, out[k][1]), (out[k + 1][0], y1, out[k + 1][1]),
               (inn[k + 1][0], y1, inn[k + 1][1]), (inn[k][0], y1, inn[k][1])]
        m.face("yellow" if k in (0, n - 1) else "concrete", rim, (0, 1, 0))
    back = [(x, y0, z) for x, z in out]
    m.face("concrete", back, (0, -1, 0))
    m.face("jet_dark", back, (0, 1, 0))
    for s in (-1, 1):
        m.box("concrete", s * (W / 2 + 0.5), y1 - 1.0, 0, 1.0, 5.0, 3.0)
    return m


def hangar() -> Mesh:
    """Large 56 x 44 curved-roof hangar with sliding doors opening toward +y."""
    m = Mesh("hangar")
    W, D, he, hc, n = 56.0, 44.0, 9.0, 16.0, 12
    xs = np.linspace(-W / 2, W / 2, n + 1)
    z = he + (hc - he) * (1 - (2 * xs / W) ** 2)
    for k in range(n):
        ring = lambda y, k=k: [(xs[k], y, z[k]), (xs[k + 1], y, z[k + 1]),  # noqa: E731
                               (xs[k + 1], y, z[k + 1] + 0.4), (xs[k], y, z[k] + 0.4)]
        m.hull("metal" if k % 2 else "concrete", ring(-D / 2 - 0.6), ring(D / 2 + 0.6))
    gable = [(x, zz) for x, zz in zip(xs, z)]
    back = [(-W / 2, 0.0), (W / 2, 0.0)] + gable[::-1]
    m.hull("olive_light", [(x, -D / 2, zz) for x, zz in back], [(x, -D / 2 + 0.6, zz) for x, zz in back])
    m.hull("olive", [(x, D / 2 - 0.4, zz) for x, zz in gable[::-1]], [(x, D / 2, zz) for x, zz in gable[::-1]])
    for s in (-1, 1):
        m.box("olive_light", s * (W / 2 - 0.4), 0, 0, 0.8, D, he)
        for y in np.arange(-D / 2 + 4, D / 2 - 3, 7.0):
            m.box("canopy", s * (W / 2 + 0.02), y, 5.0, 0.06, 3.5, 1.8)
        m.box("olive_dark", s * (W / 2 - 5.0), D / 2 + 0.3, 0, 10.0, 0.4, he)
        m.box("yellow", s * (W / 2 - 10.2), D / 2 + 0.55, 0, 0.35, 0.15, he)
    m.box("dark", 0, D / 2 + 0.3, he, W, 0.5, 0.35)
    m.box("white", 0, D / 2 + 0.05, he + 2.0, 9.0, 0.08, 2.4)
    m.box("red", 0, D / 2 + 0.1, he + 2.9, 7.0, 0.08, 0.6)
    return m


def radar_dish() -> Mesh:
    m = Mesh("radar_dish")
    _lattice(m, 3.2, 1.4, 0.0, 10.0)
    m.box("concrete", 0, 0, 10.0, 3.6, 3.6, 0.4)
    m.tube("jet_dark", (0, 0, 10.4), (0, 0, 12.0), 0.6)
    m.dish("white", "metal", (0, 0.9, 13.0), 4.6, 1.4, 22.0)
    for dx in (-3.2, 0.0, 3.2):
        m.tube("metal", (dx, 2.0, 13.4 if dx else 9.9 + 0.9), (0, 4.6, 14.4), 0.07, n=4)
    m.ball("dark", (0, 4.6, 14.4), 0.35, n=8, m=5)
    return m


def radome() -> Mesh:
    m = Mesh("radome")
    m.box("concrete", 0, 0, 0, 15, 15, 5.0, top="metal")
    m.box("dark", 0, -7.55, 0, 2.2, 0.1, 2.6)
    _lattice(m, 4.0, 3.2, 5.0, 11.0, "metal", 0.22, 2)
    m.box("metal", 0, 0, 11.0, 8.0, 8.0, 0.4)
    m.ball("white", (0, 0, 15.8), 6.2, n=18, m=12)
    m.tube("red", (0, 0, 21.9), (0, 0, 23.4), 0.1)
    return m


def fuel_tank() -> Mesh:
    m = Mesh("fuel_tank")
    m.tube("white", (0, 0, 0), (0, 0, 9.0), 12.0, n=20)
    m.tube("metal", (0, 0, 9.0), (0, 0, 10.8), 12.0, n=20, r1=0.6)
    m.tube("red", (0, 0, 7.0), (0, 0, 7.6), 12.06, n=20)
    for k in range(18):
        a = math.radians(-60 + 5.5 * k)
        m.box("dark", 12.45 * math.cos(a), 12.45 * math.sin(a), 0.5 * k, 0.9, 1.1, 0.12, yaw=a)
    m.tube("metal", (-12.0, 0, 0.8), (-15.5, 0, 0.8), 0.35)
    m.tube("red", (-14.0, 0, 0.8), (-14.0, 0, 1.7), 0.15)
    return m


def fence() -> Mesh:
    """8 m perimeter fence segment along x."""
    m = Mesh("fence")
    for x in (-4.0, 0.0):
        m.box("jet_dark", x, 0, 0, 0.14, 0.14, 2.5)
        m.tube("jet_dark", (x, 0, 2.5), (x, -0.45, 2.95), 0.05, n=4)
    for z in (0.35, 1.2, 2.05, 2.42):
        m.box("metal", 0, 0, z, 8.0, 0.05, 0.07)
    m.box("dark", 0, -0.35, 2.82, 8.0, 0.05, 0.05)
    return m


def light(color: str) -> Mesh:
    m = Mesh("rwy_light")
    m.box("dark", 0, 0, 0, 0.35, 0.35, 0.35)
    m.box(color, 0, 0, 0.35, 0.55, 0.55, 0.3)
    return m


def approach_bar() -> Mesh:
    m = Mesh("approach_bar")
    for y in (-3.0, 0.0, 3.0):
        m.tube("metal", (0, y, 0), (0, y, 1.4), 0.08, n=4)
    m.box("orange", 0, 0, 1.4, 0.15, 7.0, 0.12)
    for y in np.linspace(-3.2, 3.2, 5):
        m.box("white", 0, y, 1.52, 0.35, 0.35, 0.3)
    return m


# ------------------------------------------------------------------ placement
class _Placer:
    def __init__(self, b):
        self.b, self.lay = b, b.lay
        self.used: list = []
        self.cache: dict = {}

    def model(self, fn, *args) -> Mesh:
        k = (fn.__name__, args)
        if k not in self.cache:
            self.cache[k] = fn(*args)
        return self.cache[k]

    def _overlap(self, P) -> bool:
        lo, hi = P.min(0) + 0.3, P.max(0) - 0.3
        return any(lo[0] < h[0] and hi[0] > l[0] and lo[1] < h[1] and hi[1] > l[1] for l, h in self.used)

    def ok_near(self, P) -> bool:
        """BASE apron and inner ring: avoid control tower, the 5 world workshops, and scenario vehicle paths (>= 12 m)."""
        t = np.linspace(0, 1, 7)
        S = np.array([(P[0] + (P[1] - P[0]) * i) * (1 - j) + (P[3] + (P[2] - P[3]) * i) * j for i in t for j in t])
        lo, hi = P.min(0), P.max(0)
        if lo[0] < 13 and hi[0] > -13 and lo[1] < 13 and hi[1] > -13:
            return False
        for e, n, we, wn, _ in WORKSHOPS:
            if lo[0] < e + we / 2 + 2 and hi[0] > e - we / 2 - 2 and lo[1] < n + wn / 2 + 2 and hi[1] > n - wn / 2 - 2:
                return False
        if not np.all(self.lay.sample(self.lay.path_d, S[:, 0], S[:, 1]) > 12.0):
            return False
        out = ~self.lay.in_facility(S[:, 0], S[:, 1])
        return bool(np.all(self.lay.sample(self.lay.road_sd, S[out, 0], S[out, 1]) > 1.0)) if out.any() else True

    def force(self, mesh: Mesh, x, y, yaw=0.0) -> None:
        P = mesh.footprint(x, y, yaw)
        self.used.append((P.min(0), P.max(0)))
        self.lay.props.append(("mesh", P, 0.0, float(mesh.bounds()[1][2]), "dark", (mesh, float(x), float(y), yaw)))

    def near(self, mesh: Mesh, x, y, yaw=0.0, reach=32.0, step=8.0) -> bool:
        """Place at the nearest free spot around (x, y) inside the BASE apron / inner ring (|dx|, |dy| <= reach)."""
        off = np.arange(-reach, reach + 1, step)
        for dx, dy in sorted(((a, b) for a in off for b in off), key=lambda v: math.hypot(*v)):
            if self.put(mesh, x + dx, y + dy, yaw, near=True):
                return True
        return False

    def put(self, mesh: Mesh, x, y, yaw=0.0, near=False, clear=2.0, overlap=False) -> bool:
        P = mesh.footprint(x, y, yaw)
        if not overlap and self._overlap(P):
            return False
        if not (self.ok_near(P) if near else self.b.ok(P, clear)):
            return False
        self.force(mesh, x, y, yaw)
        return True


# ------------------------------------------------------------------ ground markings
def _r(x, y, w, h) -> np.ndarray:
    return np.array([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2), (x - w / 2, y + h / 2)])


def _disk(x, y, r, n=28) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.c_[x + r * np.cos(a), y + r * np.sin(a)]


def _stroke(b, pts, width, color) -> None:
    for p, q in zip(pts[:-1], pts[1:]):
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = q - p
        nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9) * width / 2
        b.paint(np.array([p + nrm, q + nrm, q - nrm, p - nrm]), color, top=True)


def _glyph(ch: str, w=8.0, h=18.0, t=2.2) -> list:
    """Seven-segment style digit / L, R glyphs as a list of polygons (u right, v up)."""
    rect = lambda u0, v0, u1, v1: [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]  # noqa: E731
    seg = {"A": rect(0, h - t, w, h), "B": rect(w - t, h / 2, w, h), "C": rect(w - t, 0, w, h / 2),
           "D": rect(0, 0, w, t), "E": rect(0, 0, t, h / 2), "F": rect(0, h / 2, t, h),
           "G": rect(0, h / 2 - t / 2, w, h / 2 + t / 2)}
    code = {"0": "ABCDEF", "2": "ABGED", "7": "ABC", "9": "ABCDFG", "L": "DEF", "R": "ABGEF"}[ch]
    out = [seg[c] for c in code]
    if ch == "R":
        out.append([(w * 0.3, h / 2), (w * 0.3 + t, h / 2), (w, 0), (w - t, 0)])
    return out


def _runway(b, rw, west_tag: str, east_tag: str, rng) -> None:
    x0, y0, x1, y1 = rw
    ym, w = (y0 + y1) / 2, y1 - y0
    p = lambda poly, c: b.paint(poly, c, top=True)  # noqa: E731
    p(_r(0, ym, x1 - x0 + 90, w + 16), C_SHOULDER)
    p(_r(0, ym, x1 - x0, w), C_RUNWAY)
    for sgn, xe in ((1, x0), (-1, x1)):                      # sgn: inward along runway
        for k in range(26):                                  # touchdown rubber skid marks
            xs = xe + sgn * rng.uniform(130, 330)
            yy = ym + rng.choice([-4.5, 4.5]) + rng.uniform(-2.5, 2.5)
            p(_r(xs, yy, rng.uniform(25, 90), rng.uniform(0.6, 1.4)), C_RUBBER)
        for dy in (-19, -15, -11, -7, 7, 11, 15, 19):        # threshold piano keys
            p(_r(xe + sgn * 21, ym + dy, 30, 2.4), C_MARK)
        for dist in (150, 450):                              # touchdown zone markings
            for dy in (-12, -9, 9, 12):
                p(_r(xe + sgn * dist, ym + dy, 22.5, 1.6), C_MARK)
        for dy in (-12, 12):                                 # aiming point markers
            p(_r(xe + sgn * 305, ym + dy, 45, 7), C_MARK)
        for k in range(4):                                   # pre-threshold yellow chevrons
            xa = xe - sgn * (8 + 10 * k)
            _stroke(b, [(xa - sgn * 6, ym - 14), (xa, ym), (xa - sgn * 6, ym + 14)], 1.6, C_YELLOW)
    for tag, xs, sgn in ((west_tag, x0 + 44, 1), (east_tag, x1 - 44, -1)):
        for text, v0 in ((tag[2:], 0.0), (tag[:2], 23.0)):
            tw = len(text) * 8.0 + (len(text) - 1) * 3.0
            for i, ch in enumerate(text):
                for poly in _glyph(ch):
                    p(np.array([(xs + sgn * (v0 + v), ym - sgn * (u + i * 11.0 - tw / 2)) for u, v in poly]), C_MARK)
    for x in np.arange(x0 + 110, x1 - 110, 50.0):
        p(_r(x + 15, ym, 30, 1.4), C_MARK)
    for s in (-1, 1):
        p(_r(0, ym + s * (w / 2 - 1.5), x1 - x0 - 6, 1.1), C_MARK)


def _emblem(b, x, y, r) -> None:
    """Project emblem: quadcopter inside a circular crest."""
    p = lambda poly, c: b.paint(poly, c, top=True)  # noqa: E731
    p(_disk(x, y, r), C_YELLOW)
    p(_disk(x, y, r - 1.2), C_NAVY)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _stroke(b, [(x, y), (x + sx * r * 0.42, y + sy * r * 0.42)], r * 0.12, C_MARK)
            p(_disk(x + sx * r * 0.42, y + sy * r * 0.42, r * 0.25), C_MARK)
            p(_disk(x + sx * r * 0.42, y + sy * r * 0.42, r * 0.16), C_NAVY)
    p(_disk(x, y, r * 0.2), C_YELLOW)


def _helipad(b, x, y, r=15.0) -> None:
    p = lambda poly, c: b.paint(poly, c, top=True)  # noqa: E731
    p(_disk(x, y, r + 3), C_RUNWAY)
    p(_disk(x, y, r), C_YELLOW)
    p(_disk(x, y, r - 1.4), C_RUNWAY)
    k = r / 15.0
    for dx in (-4.0, 4.0):
        p(_r(x + dx * k, y, 1.8 * k, 14 * k), C_MARK)
    p(_r(x, y, 8 * k, 1.8 * k), C_MARK)


def _slabs(b, x, y, w, h, step=18.0) -> None:
    p = lambda poly, c: b.paint(poly, c, top=True)  # noqa: E731
    for xx in np.arange(x - w / 2 + step, x + w / 2 - 1, step):
        p(_r(xx, y, 0.7, h), C_JOINT)
    for yy in np.arange(y - h / 2 + step, y + h / 2 - 1, step):
        p(_r(x, yy, w, 0.7), C_JOINT)


def _concrete(b, x, y, w, h) -> None:
    b.paint(_r(x, y, w, h), C_APRON, top=True)
    _slabs(b, x, y, w, h)


def paint_ground(b, rng) -> None:
    p = lambda poly, c: b.paint(poly, c, top=True)  # noqa: E731
    # mowed grass stripes between runways
    for k in range(14):
        p(_r(0, 405 + 21 * k, 1700, 10.5), C_INFIELD if k % 2 else C_BASE_GRASS)
    # runways, parallel taxiway, and connecting taxiways
    _runway(b, RUNWAY, "09R", "27L", rng)
    _runway(b, RUNWAY2, "09L", "27R", rng)
    ty = RUNWAY[1] - 48.0                                    # parallel taxiway
    p(_r(0, ty, 1620, 24), C_RUNWAY)
    _stroke(b, [(-800, ty), (800, ty)], 0.9, C_YELLOW)
    for x in (-780.0, -390.0, 0.0, 390.0, 780.0):
        for ya, yb in ((ty, RUNWAY[1]), (RUNWAY[3], RUNWAY2[1])):
            p(_r(x, (ya + yb) / 2, 24, yb - ya), C_RUNWAY)
            _stroke(b, [(x, ya), (x, yb)], 0.9, C_YELLOW)
            for yy in (yb - 12.0, yb - 15.0):
                _stroke(b, [(x - 12, yy), (x + 12, yy)], 1.0, C_YELLOW)
        p(_r(x, ty - 28, 24, 34), C_RUNWAY)
    # fighter parking apron
    _concrete(b, 0, 330, 1300, 110)
    _stroke(b, [(-640, 368), (640, 368)], 1.0, C_YELLOW)
    for x in np.arange(-585, 586, 30.0):
        _stroke(b, [(x, 368), (x, 335)], 0.8, C_YELLOW)
        _stroke(b, [(x - 5, 346), (x + 5, 346)], 0.8, C_YELLOW)
        p(_disk(x + rng.uniform(-3, 3), 330 + rng.uniform(-6, 6), rng.uniform(1.2, 2.8), 10), C_STAIN)
    # hardened shelter apron north of BASE
    _concrete(b, 0, 131, 520, 40)
    _stroke(b, [(-255, 125), (255, 125)], 1.0, C_YELLOW)
    # transport ramp, fuel depot, motor pool, east tank park, west drill ground
    _concrete(b, -640, 90, 430, 120)
    p(_r(-640, -110, 330, 120), C_LOT)
    _concrete(b, 0, -450, 440, 240)
    for x in np.arange(-209, 210, 19.0):
        _stroke(b, [(x, -560), (x, -520)], 0.8, C_MARK)
        _stroke(b, [(x, -440), (x, -345)], 0.8, C_MARK)
    _concrete(b, 228, -95, 140, 170)
    p(_r(-266, 5, 52, 200), C_SAND)
    # perimeter roads around BASE apron
    for a, c in (((-292, -208), (292, -208)), ((-292, 112), (292, 112))):
        _stroke(b, [a, c], 8.0, C_ROAD)
    # ---- BASE apron (overlaid on facility concrete)
    _slabs(b, 0, 0, 300, 200, 20.0)
    a = np.linspace(0, 2 * math.pi, 73)
    _stroke(b, np.c_[22 * np.cos(a), 22 * np.sin(a)], 6.0, C_ROAD)
    _stroke(b, np.c_[22 * np.cos(a), 22 * np.sin(a)], 0.8, C_YELLOW)
    for u, v in (((25, 0), (150, 0)), ((-25, 0), (-150, 0)), ((0, 25), (0, 100))):
        _stroke(b, [u, v], 8.0, C_ROAD)
        _stroke(b, [u, v], 0.8, C_YELLOW)
    for k in range(24):                                      # hazard ring around control tower
        a0, a1 = 2 * math.pi * k / 24, 2 * math.pi * (k + 1) / 24
        p(np.array([(r * math.cos(t), r * math.sin(t)) for r, t in ((10, a0), (13, a0), (13, a1), (10, a1))]),
          C_YELLOW if k % 2 == 0 else C_BLACK)
    _emblem(b, 0.0, -36.0, 11.0)
    for x in np.arange(61, 120, 6.0):
        _stroke(b, [(x, 18), (x, 31)], 0.8, C_MARK)


# ------------------------------------------------------------------ base layout
def build(b, rng) -> None:
    pl = _Placer(b)
    m = pl.model
    south, east, west = math.pi, -math.pi / 2, math.pi / 2
    paint_ground(b, rng)
    # 5 world workshops (collisions preserved; visuals replaced by detailed buildings)
    styles = (("tan", "olive_dark", "metal"), ("concrete", "jet_dark", "roof3"), ("olive_light", "dark", "metal"),
              ("concrete", "olive_dark", "roof2"), ("sand", "brick", "roof3"))
    for (e, n, we, wn, h), (wall, trim, roof) in zip(WORKSHOPS, styles):
        pl.force(building(we, wn, h, wall, trim, roof), e, n)
    # ---- BASE apron (large props use near() to avoid scenario vehicle paths crossing the apron)
    for k in range(16):                                      # concrete barrier ring around tower (4 openings)
        a = 2 * math.pi * (k + 0.5) / 16
        pl.put(m(barrier), 17.0 * math.cos(a), 17.0 * math.sin(a), a + math.pi / 2, near=True, overlap=True)
    for x, y in ((-140, 90), (140, 90), (-140, -90), (140, -90)):
        pl.near(m(floodlight), x, y, reach=16.0)
    for x, color in ((-24.0, "blue"), (-17.0, "olive_dark"), (-10.0, "red")):
        pl.near(m(flagpole, color), x, -55.0, reach=16.0, step=4.0)
    pl.near(m(windsock), -126.0, 78.0)
    if pl.near(m(utility_helicopter), -70.0, -75.0, east):
        P = b.lay.props[-1][5]
        _helipad(b, P[1], P[2], 11.0)
    for x, y in ((-112, 60), (-88, 60), (96, 66), (118, 66), (-112, -20), (100, -20)):
        pl.near(m(ucav), x, y)
    for x in np.arange(64.0, 118.0, 6.0):
        pl.put(m(jeep), x, 24.0, south, near=True)
    for k, (x, y) in enumerate(((-100, -30), (-114, -30), (-100, -48), (-114, -48), (78, 48), (92, 48), (-70, 80),
                                (60, 80))):
        pl.near(m(truck, "cargo" if k % 3 else "fuel"), x, y)
    for x, y, yaw in ((-132, -70, west), (132, -68, east), (-130, 70, west), (132, 72, east)):
        pl.near(m(sandbags), x, y, yaw, reach=16.0)
    for x, y in ((72, -62), (80, -70), (-62, 20), (112, -52), (-60, -20), (40, 62)):
        pl.near(m(crates), x, y, reach=16.0, step=4.0)
    for k, x in enumerate((92.0, 108.0, 124.0)):
        pl.near(m(container, ("olive", "sand", "rust")[k]), x, -78.0)
    for x, y in ((-112, -66), (-112, -84), (-90, -84)):
        pl.near(m(tent), x, y, west)
    # ---- inner ring: fighter shelters (north), armor/motor pool (east), barracks (west), helipads (south)
    for x in np.arange(-240.0, 241.0, 30.0):
        for y in (168.0, 196.0):
            if pl.put(m(shelter), x, y, south, near=True):
                pl.force(m(fighter), x, y - 1.0, south)
                break
        else:
            pl.put(m(delta_fighter), x, 133.0, south, near=True)
    for y in (-30.0, -44.0, -58.0, -72.0, -86.0):
        for x in np.arange(172.0, 285.0, 13.0):
            pl.put(m(tank), x, y, east, near=True)
    for y in (-110.0, -132.0, -156.0):
        for x in np.arange(168.0, 288.0, 8.0):
            pl.put(m(truck, "cargo"), x, y, near=True)
    for x in np.arange(172.0, 285.0, 8.0):
        pl.put(m(jeep), x, 30.0, south, near=True)
    for x, y in ((205, 62), (250, 62), (228, 92), (275, 90)):
        if pl.put(m(attack_helicopter), x, y, south, near=True):
            _helipad(b, x, y, 9.0)
    for y in np.arange(-84.0, 100.0, 20.0):
        pl.put(m(barracks), -272.0, y, near=True)
    for y in np.arange(-80.0, 90.0, 24.0):
        pl.put(m(tent), -230.0, y, east, near=True)
    for x in np.arange(-240.0, 250.0, 34.0):
        for y in (-150.0, -182.0, -122.0):
            if pl.put(m(attack_helicopter if int(x) % 68 else utility_helicopter), x, y, 0.0, near=True):
                _helipad(b, x, y, 9.5)
                break
    # ---- main apron, hangars, and transport ramp
    for x in np.arange(-560.0, 561.0, 140.0):
        if pl.put(m(hangar), x, 240.0):
            for dx in (-12.0, 12.0):
                pl.force(m(fighter if rng.uniform() < 0.6 else delta_fighter), x + dx, 240.0)
    for x in np.arange(-585.0, 586.0, 30.0):
        r = rng.uniform()
        if r < 0.45:
            pl.put(m(fighter), x, 335.0)
        elif r < 0.7:
            pl.put(m(delta_fighter), x, 335.0)
        elif r < 0.85:
            pl.put(m(ucav), x, 337.0)
    for x in np.arange(-600.0, 601.0, 75.0):
        pl.put(m(truck, "fuel" if rng.uniform() < 0.5 else "cargo"), x, 290.0, east)
        pl.put(m(floodlight), x + 37.0, 279.0)
    for x, kind in ((-780.0, False), (-715.0, False), (-645.0, True), (-575.0, False), (-500.0, False)):
        pl.put(m(transport, kind), x, 90.0)
    # ---- fuel depot and headquarters
    for x in np.arange(-760.0, -499.0, 65.0):
        for y in (-140.0, -80.0):
            pl.put(m(fuel_tank), x, y)
    for x in (-760.0, -700.0, -640.0):
        pl.put(m(truck, "fuel"), x, -185.0, east)
    pl.put(m(building, 44.0, 22.0, 13.0, "concrete", "jet_dark", "roof3"), -400.0, -110.0)
    for x in (-425.0, -400.0, -375.0):
        pl.put(m(flagpole, "blue"), x, -140.0)
    for x in np.arange(-420.0, -375.0, 8.0):
        pl.put(m(jeep), x, -158.0)
    # ---- apron-end helipads and fire station
    for x in (-760.0, -700.0, 700.0, 760.0):
        if pl.put(m(attack_helicopter), x, 320.0, south):
            _helipad(b, x, 320.0)
    if pl.put(m(building, 44.0, 22.0, 7.0, "red", "white", "roof3"), 720.0, 220.0):
        for dx in (-12.0, 0.0, 12.0):
            pl.put(m(truck, "fire"), 720.0 + dx, 196.0, south)
        pl.put(m(building, 7.0, 7.0, 14.0, "brick", "white", "metal"), 752.0, 220.0)
    # ---- radar sites
    for x in (-900.0, 900.0):
        pl.put(m(radome), x, 760.0)
    pl.put(m(radar_dish), -900.0, 360.0, east)
    pl.put(m(radar_dish), 900.0, -300.0, math.pi * 0.75)
    pl.put(m(radar_dish), -140.0, 790.0, south)
    # ---- southwest barracks
    for x in np.arange(-940.0, -380.0, 52.0):
        for y in np.arange(-560.0, -270.0, 30.0):
            pl.put(m(barracks), x, y)
    # ---- south motor pool
    for x in np.arange(-190.0, 191.0, 19.0):
        for k, y in enumerate((-540.0, -500.0, -420.0, -370.0)):
            if rng.uniform() > 0.8:
                continue
            v = m(tank) if k < 2 else m(truck, "cargo" if rng.uniform() < 0.7 else "fuel") if k == 2 else m(jeep)
            pl.put(v, x + (9.5 if k < 2 else 5.0), y)
    # ---- southeast SAM battery
    for x in (520.0, 640.0, 760.0, 880.0):
        for y in (-520.0, -380.0):
            if pl.put(m(sam_launcher), x, y, rng.uniform(-math.pi, math.pi)):
                b.paint(_disk(x, y, 17), C_LOT, top=True)
                for k in range(3):
                    a = 2 * math.pi * k / 3 + 0.4
                    pl.put(m(sandbags), x + 15 * math.cos(a), y + 15 * math.sin(a), a - math.pi / 2, overlap=True)
        pl.put(m(radar_dish), x - 60.0, -450.0, rng.uniform(-math.pi, math.pi))
    # ---- ammunition bunkers (earth-covered igloos) and container yard
    for x in np.arange(500.0, 981.0, 80.0):
        for y in (-80.0, 40.0):
            if b.ok(_r(x, y, 26, 34)):
                b.arch(x, y, 22, 30, 0.0, 6.0, "earth")
                pl.put(m(building, 6.0, 1.5, 3.4, "concrete", "yellow", "concrete"), x, y - 16.0, overlap=True)
    for x in np.arange(830.0, 990.0, 15.0):
        for y in np.arange(120.0, 185.0, 5.0):
            if rng.uniform() < 0.6:
                c = ("olive", "sand", "rust", "blue", "olive_dark")[int(rng.integers(5))]
                pl.put(m(container, c), x, y)
    # ---- runway edge lights and approach lighting bars
    for x0, y0, x1, y1 in (RUNWAY, RUNWAY2):
        for x in np.arange(x0, x1 + 1, 40.0):
            color = "green" if x == x0 else "red" if x == x1 else "yellow" if abs(x) > 500 else "white"
            for y in (y0 - 4.0, y1 + 4.0):
                pl.put(m(light, color), x, y, clear=0.5, overlap=True)
        for k in range(1, 9):
            for xe, sgn in ((x0, -1), (x1, 1)):
                pl.put(m(approach_bar), xe + sgn * (45 + 25 * k), (y0 + y1) / 2, clear=1.0, overlap=True)
    # ---- main gates, perimeter fence, and watchtowers
    bx0, by0, bx1, by1 = MILITARY_BOX
    for gx in (-300.0, 300.0):
        for dx in (-34.0, 34.0):
            pl.put(m(building, 8.0, 6.0, 3.4, "tan", "dark", "roof3"), gx + dx, -672.0)
            pl.put(m(barrier), gx + dx * 0.35, -690.0, overlap=True)
            pl.put(m(sandbags), gx + dx * 0.75, -655.0, math.pi, overlap=True)
    corners = [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1), (bx0, by0)]
    for (ax, ay), (cx, cy) in zip(corners[:-1], corners[1:]):
        L = math.hypot(cx - ax, cy - ay)
        yaw = math.atan2(cy - ay, cx - ax)
        ux, uy = (cx - ax) / L, (cy - ay) / L
        for k in range(int(L / 8)):
            d = (k + 0.5) * 8
            pl.put(m(fence), ax + ux * d, ay + uy * d, yaw, clear=1.0, overlap=True)
        for d in np.arange(0, L - 100, 250.0):               # watchtower set inside perimeter fence
            pl.put(m(watchtower), ax + ux * (d + 8) - uy * 8, ay + uy * (d + 8) + ux * 8, yaw)
