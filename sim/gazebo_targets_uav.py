from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "sim" / "gazebo" / "models"


# ------------------------------------------------------------------ geometry & binary STL primitives
def _tri_signed_volume(tris: np.ndarray) -> float:
    """Signed volume of a closed triangle mesh (N, 3, 3): > 0 means outward normals."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def ensure_outward(tris: np.ndarray) -> np.ndarray:
    """Flip triangle winding if signed volume is negative so every closed mesh has outward normals."""
    tris = np.asarray(tris, dtype=np.float64)
    if tris.size == 0:
        return tris.reshape(0, 3, 3)
    if _tri_signed_volume(tris) < 0.0:
        tris = tris[:, [0, 2, 1], :].copy()
    return tris


def concat_meshes(parts: Sequence[np.ndarray]) -> np.ndarray:
    valid = [np.asarray(p, dtype=np.float64).reshape(-1, 3, 3) for p in parts if np.asarray(p).size > 0]
    return np.concatenate(valid, axis=0) if valid else np.zeros((0, 3, 3), dtype=np.float64)


def mirror_y(tris: np.ndarray) -> np.ndarray:
    """Mirror a mesh across the XZ plane (y -> -y) and reverse winding to preserve outward normals."""
    out = np.asarray(tris, dtype=np.float64).copy()
    out[:, :, 1] = -out[:, :, 1]
    return out[:, [0, 2, 1], :]


def write_binary_stl(path: Path, tris: np.ndarray) -> None:
    """Write a binary STL with unit facet normals; rejects non-finite coordinates."""
    tris = np.asarray(tris, dtype=np.float64).reshape(-1, 3, 3)
    if not np.all(np.isfinite(tris)):
        raise ValueError(f"Non-finite vertex in STL {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(v1 - v0, v2 - v0)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-12, normals / np.maximum(lens, 1e-12), 0.0)
    with open(path, "wb") as f:
        hdr = f"drone_chase procedural UAV mesh ({len(tris)} tris)".encode("ascii")[:80]
        f.write(hdr.ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for n, tri in zip(normals, tris):
            f.write(struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(tri[0, 0]), float(tri[0, 1]), float(tri[0, 2]),
                float(tri[1, 0]), float(tri[1, 1]), float(tri[1, 2]),
                float(tri[2, 0]), float(tri[2, 1]), float(tri[2, 2]),
                0,
            ))


def loft_rings(rings: Sequence[np.ndarray], cap_start: bool = True, cap_end: bool = True) -> np.ndarray:
    """Loft a sequence of closed 3D rings (each shape (M, 3)) into a watertight outward-normal mesh."""
    tris: List[List[np.ndarray]] = []
    n_rings = len(rings)
    m = len(rings[0])
    for i in range(n_rings - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(m):
            jn = (j + 1) % m
            p00, p01, p10, p11 = r0[j], r0[jn], r1[j], r1[jn]
            tris.append([p00, p01, p11])
            tris.append([p00, p11, p10])
    if cap_start:
        c0 = np.mean(rings[0], axis=0)
        for j in range(m):
            jn = (j + 1) % m
            tris.append([c0, rings[0][jn], rings[0][j]])
    if cap_end:
        c1 = np.mean(rings[-1], axis=0)
        for j in range(m):
            jn = (j + 1) % m
            tris.append([c1, rings[-1][j], rings[-1][jn]])
    return ensure_outward(np.asarray(tris, dtype=np.float64))


def fuselage_loft(
    stations: Sequence[Tuple[float, float, float, float]],
    n_theta: int = 24,
    power: float = 2.0,
) -> np.ndarray:
    """Loft a smooth fuselage from stations (x, ry_half_width, rz_top, rz_bot) in FLU.

    Uses super-ellipse parameter `power` (2.0 = ellipse, >2 = flatter sides/belly).
    """
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    s_ct = np.sign(ct) * (np.abs(ct) ** (2.0 / power))
    s_st = np.sign(st) * (np.abs(st) ** (2.0 / power))
    rings = []
    for x, ry, z_top, z_bot in stations:
        ry_eff = max(float(ry), 1e-4)
        z_mid = 0.5 * (z_top + z_bot)
        rz_eff = max(0.5 * (z_top - z_bot), 1e-4)
        pts = np.column_stack([
            np.full(n_theta, float(x)),
            ry_eff * s_ct,
            z_mid + rz_eff * s_st,
        ])
        rings.append(pts)
    return loft_rings(rings, cap_start=True, cap_end=True)


def naca_profile(t_ratio: float, camber: float = 0.0, n_half: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Closed NACA 4-digit airfoil loop (u in [0, 1] from LE=0 to TE=1, v thickness) with cosine spacing."""
    beta = np.linspace(0.0, math.pi, n_half)
    xc = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * t_ratio * (
        0.2969 * np.sqrt(np.maximum(xc, 0.0))
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )
    p = 0.4
    yc = np.zeros_like(xc)
    if abs(camber) > 1e-6:
        m1 = xc < p
        yc[m1] = camber / (p * p) * (2.0 * p * xc[m1] - xc[m1] ** 2)
        yc[~m1] = camber / ((1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * xc[~m1] - xc[~m1] ** 2)
    # Upper surface LE -> TE, then lower surface TE -> LE (skip duplicate endpoints)
    u = np.concatenate([xc, xc[-2:0:-1]])
    v = np.concatenate([yc + yt, (yc - yt)[-2:0:-1]])
    return u, v


def airfoil_section_3d(
    le_xyz: Sequence[float],
    chord: float,
    t_ratio: float,
    normal_vec: Sequence[float] = (0.0, 0.0, 1.0),
    camber: float = 0.0,
    n_half: int = 12,
) -> np.ndarray:
    """Create one 3D closed airfoil ring starting at leading edge `le_xyz`, chord along -x, thickness along `normal_vec`."""
    u, v = naca_profile(t_ratio, camber=camber, n_half=n_half)
    le = np.asarray(le_xyz, dtype=np.float64)
    nv = np.asarray(normal_vec, dtype=np.float64)
    nv = nv / max(float(np.linalg.norm(nv)), 1e-12)
    chord_dir = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    # Ensure normal is orthogonal to chord direction
    nv = nv - np.dot(nv, chord_dir) * chord_dir
    nv = nv / max(float(np.linalg.norm(nv)), 1e-12)
    return le[None, :] + (u[:, None] * float(chord)) * chord_dir[None, :] + (v[:, None] * float(chord)) * nv[None, :]


def loft_wing_sections(
    sections: Sequence[Tuple[Sequence[float], float, float]],
    normal_vec: Sequence[float] = (0.0, 0.0, 1.0),
    camber: float = 0.0,
    n_half: int = 12,
) -> np.ndarray:
    """Loft a wing/fin/stabilizer from stations [(le_xyz, chord, thickness_ratio), ...]."""
    rings = [airfoil_section_3d(le, c, tr, normal_vec=normal_vec, camber=camber, n_half=n_half) for le, c, tr in sections]
    return loft_rings(rings, cap_start=True, cap_end=True)


def cylinder_mesh(p0: Sequence[float], p1: Sequence[float], r0: float, r1: float, n_seg: int = 18) -> np.ndarray:
    """Watertight frustum/cylinder from p0 (radius r0) to p1 (radius r1)."""
    a, b = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    axis = b - a
    L = float(np.linalg.norm(axis))
    if L < 1e-9:
        return np.zeros((0, 3, 3), dtype=np.float64)
    ez = axis / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(ez[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    ex = np.cross(ref, ez)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    th = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    ring0 = a[None, :] + r0 * (ct[:, None] * ex[None, :] + st[:, None] * ey[None, :])
    ring1 = b[None, :] + r1 * (ct[:, None] * ex[None, :] + st[:, None] * ey[None, :])
    return loft_rings([ring0, ring1], cap_start=True, cap_end=True)


def sphere_mesh(center: Sequence[float], rx: float, ry: float, rz: float, n_lat: int = 10, n_lon: int = 18) -> np.ndarray:
    """Watertight ellipsoid centered at `center`."""
    c = np.asarray(center, dtype=np.float64)
    phis = np.linspace(-0.48 * math.pi, 0.48 * math.pi, n_lat)
    ths = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    rings = []
    for phi in phis:
        cp, sp = math.cos(phi), math.sin(phi)
        pts = np.column_stack([
            c[0] + rx * cp * np.cos(ths),
            c[1] + ry * cp * np.sin(ths),
            np.full(n_lon, c[2] + rz * sp),
        ])
        rings.append(pts)
    return loft_rings(rings, cap_start=True, cap_end=True)


def box_mesh(center: Sequence[float], size: Sequence[float]) -> np.ndarray:
    """Watertight axis-aligned box."""
    cx, cy, cz = (float(v) for v in center)
    hx, hy, hz = (0.5 * float(v) for v in size)
    r0 = np.array([[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
                   [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz]], dtype=np.float64)
    r1 = r0.copy()
    r1[:, 2] = cz + hz
    return loft_rings([r0, r1], cap_start=True, cap_end=True)


def propeller_mesh(hub_xyz: Sequence[float], radius: float, n_blades: int = 2, hub_r: float = 0.045) -> np.ndarray:
    """Pusher propeller: conical spinner + pitched airfoil blades in YZ plane at hub_xyz."""
    hx, hy, hz = (float(v) for v in hub_xyz)
    parts: List[np.ndarray] = [
        cylinder_mesh((hx + 0.8 * hub_r, hy, hz), (hx - 1.4 * hub_r, hy, hz), hub_r, 0.15 * hub_r, n_seg=14)
    ]
    for k in range(n_blades):
        ang = 2.0 * math.pi * k / n_blades + 0.35
        ca, sa = math.cos(ang), math.sin(ang)
        # Radial unit vector in YZ plane & tangential unit vector
        er = np.array([0.0, ca, sa])
        et = np.array([0.0, -sa, ca])
        ex = np.array([1.0, 0.0, 0.0])
        rings = []
        for frac, ch, pitch in ((0.14, 0.11 * radius, 0.45), (0.55, 0.15 * radius, 0.32), (0.98, 0.07 * radius, 0.22)):
            center = np.array([hx, hy, hz]) + (frac * radius) * er
            u, v = naca_profile(0.14, n_half=6)
            u_c = (u - 0.35) * ch
            v_c = v * ch
            # Rotate blade section by pitch angle in (ex, et) plane
            cp, sp = math.cos(pitch), math.sin(pitch)
            pts = (
                center[None, :]
                + (u_c * cp - v_c * sp)[:, None] * et[None, :]
                + (u_c * sp + v_c * cp)[:, None] * ex[None, :]
            )
            rings.append(pts)
        parts.append(loft_rings(rings, cap_start=True, cap_end=True))
    return concat_meshes(parts)


# ------------------------------------------------------------------ material & model specs
@dataclass(frozen=True)
class PartVisual:
    name: str
    tris: np.ndarray
    rgb: Tuple[float, float, float]
    metalness: float = 0.15
    roughness: float = 0.55
    pose: Optional[Tuple[float, float, float]] = None
    spin_omega: Optional[float] = None
    spin_axis: Tuple[float, float, float] = (1.0, 0.0, 0.0)


@dataclass(frozen=True)
class UavTargetModel:
    model_dir: str
    key: str
    gui_label: str
    description: str
    length_m: float
    wingspan_m: float
    height_m: float
    mass_kg: float
    inertia_iso: float
    visuals: Tuple[PartVisual, ...]
    collision_tris: np.ndarray


# ------------------------------------------------------------------ 6 UAV model builders
def build_shahed129() -> UavTargetModel:
    """Shahed-129 MALE UAV: 8.0 m L x 16.0 m W, raised SATCOM nose hump, upright V-tail, EO turret, 2 wing pods."""
    # Fuselage: x from -3.80 (tail) to +4.20 (nose tip)
    fuse_st = [
        (-3.80, 0.04, 0.12, 0.02),
        (-3.40, 0.11, 0.20, -0.02),
        (-2.20, 0.17, 0.26, -0.08),
        (-0.80, 0.23, 0.32, -0.14),
        (0.60, 0.28, 0.38, -0.20),
        (1.50, 0.30, 0.46, -0.22),
        (2.40, 0.31, 0.62, -0.22),   # iconic raised SATCOM hump
        (3.25, 0.27, 0.56, -0.18),
        (3.85, 0.16, 0.34, -0.08),
        (4.20, 0.02, 0.10, 0.02),
    ]
    fuselage = fuselage_loft(fuse_st, n_theta=24, power=2.2)

    belly = fuselage_loft([
        (-2.50, 0.08, -0.02, -0.16),
        (-1.20, 0.20, -0.06, -0.26),
        (0.40, 0.22, -0.10, -0.28),
        (1.60, 0.16, -0.14, -0.26),
    ], n_theta=16, power=2.4)

    # High-aspect main wing: 16.0 m full span (y = -8..+8)
    wing_l = loft_wing_sections([
        ((0.60, 0.18, 0.20), 0.96, 0.13),
        ((0.46, 2.50, 0.30), 0.78, 0.12),
        ((0.28, 5.50, 0.42), 0.54, 0.11),
        ((0.12, 8.00, 0.52), 0.34, 0.10),
    ], camber=0.025, n_half=12)
    wings = concat_meshes([wing_l, mirror_y(wing_l)])

    # Upright V-tail (~42 deg dihedral, swept back)
    vfin_l = loft_wing_sections([
        ((-2.85, 0.08, 0.16), 0.64, 0.11),
        ((-3.25, 1.48, 1.42), 0.30, 0.10),
    ], normal_vec=(0.0, -0.67, 0.74), camber=0.0, n_half=10)
    vtail = concat_meshes([vfin_l, mirror_y(vfin_l)])

    # Under-nose EO/IR sensor turret
    turret = concat_meshes([
        cylinder_mesh((2.65, 0.0, -0.18), (2.65, 0.0, -0.34), 0.13, 0.12, n_seg=14),
        sphere_mesh((2.65, 0.0, -0.38), 0.19, 0.19, 0.18, n_lat=10, n_lon=16),
    ])

    # Under-wing pylons + twin Sadid-345 pods
    pylon_l = loft_wing_sections([
        ((0.40, 2.05, 0.26), 0.55, 0.12),
        ((0.36, 2.05, -0.08), 0.48, 0.12),
    ], normal_vec=(0.0, 1.0, 0.0), n_half=6)
    pod_l = concat_meshes([
        pylon_l,
        fuselage_loft([
            (-0.62, 0.03, -0.14, -0.20),
            (-0.45, 0.075, -0.10, -0.24),
            (0.45, 0.075, -0.10, -0.24),
            (0.75, 0.015, -0.155, -0.185),
        ], n_theta=12) + np.array([0.0, 2.05, 0.0]),
    ])
    ordnance = concat_meshes([pod_l, mirror_y(pod_l)])

    prop = propeller_mesh((0.0, 0.0, 0.0), radius=0.82, n_blades=3, hub_r=0.08)

    # Low-poly exact collision hull (fuselage + wings + V-tail)
    col_fuse = fuselage_loft(fuse_st[::2] + [fuse_st[-1]], n_theta=10, power=2.0)
    col_wl = loft_wing_sections([((0.60, 0.15, 0.20), 0.96, 0.14), ((0.12, 8.00, 0.52), 0.34, 0.12)], n_half=5)
    col_vl = loft_wing_sections([((-2.85, 0.08, 0.16), 0.64, 0.12), ((-3.25, 1.48, 1.42), 0.30, 0.12)],
                                normal_vec=(0.0, -0.67, 0.74), n_half=4)
    col = concat_meshes([col_fuse, col_wl, mirror_y(col_wl), col_vl, mirror_y(col_vl)])

    return UavTargetModel(
        model_dir="target_shahed129",
        key="shahed129",
        gui_label="Shahed-129 (MALE UAV, 16 m)",
        description="Shahed-129 MALE reconnaissance UAV (8.0 m L x 16.0 m W), procedural multi-part STL + PBR.",
        length_m=8.00, wingspan_m=16.00, height_m=2.00,
        mass_kg=3.5, inertia_iso=0.35,
        visuals=(
            PartVisual("fuselage", fuselage, (0.78, 0.75, 0.67), metalness=0.10, roughness=0.55),
            PartVisual("belly", belly, (0.42, 0.44, 0.46), metalness=0.15, roughness=0.60),
            PartVisual("wings", wings, (0.76, 0.74, 0.68), metalness=0.10, roughness=0.52),
            PartVisual("vtail", vtail, (0.76, 0.74, 0.68), metalness=0.10, roughness=0.52),
            PartVisual("turret", turret, (0.14, 0.15, 0.17), metalness=0.35, roughness=0.35),
            PartVisual("ordnance", ordnance, (0.30, 0.32, 0.30), metalness=0.25, roughness=0.50),
            PartVisual("prop", prop, (0.12, 0.13, 0.14), metalness=0.20, roughness=0.45,
                       pose=(-3.86, 0.0, 0.07), spin_omega=24.0),
        ),
        collision_tris=col,
    )


def build_mohajer2() -> UavTargetModel:
    """Mohajer-2 twin-boom tactical UAV: 2.91 m L x 3.80 m W, straight high wing, twin booms + H-tail, dome, prop."""
    fuse_st = [
        (-0.46, 0.05, 0.10, -0.06),
        (-0.34, 0.13, 0.15, -0.11),
        (0.20, 0.15, 0.16, -0.12),
        (0.95, 0.145, 0.15, -0.12),
        (1.36, 0.11, 0.11, -0.09),
        (1.52, 0.05, 0.06, -0.05),
        (1.56, 0.015, 0.02, -0.02),
    ]
    fuselage = fuselage_loft(fuse_st, n_theta=22, power=2.1)

    # Straight high rectangular wing: 3.80 m span
    wing_l = loft_wing_sections([
        ((0.26, 0.08, 0.14), 0.44, 0.13),
        ((0.25, 1.82, 0.16), 0.42, 0.12),
        ((0.20, 1.90, 0.16), 0.30, 0.10),
    ], camber=0.025, n_half=12)
    wings = concat_meshes([wing_l, mirror_y(wing_l)])

    # Twin tail booms from wing back to x = -1.35 m (total L = 1.56 - (-1.35) = 2.91 m)
    boom_l = cylinder_mesh((0.05, 0.52, 0.13), (-1.34, 0.52, 0.15), 0.024, 0.018, n_seg=12)
    booms = concat_meshes([boom_l, mirror_y(boom_l)])

    # Upright twin vertical fins + high horizontal bridge (inverted goalpost H-tail)
    vfin_l = loft_wing_sections([
        ((-1.02, 0.52, 0.14), 0.33, 0.11),
        ((-1.08, 0.52, 0.65), 0.27, 0.10),
    ], normal_vec=(0.0, 1.0, 0.0), n_half=8)
    htail = loft_wing_sections([
        ((-1.08, -0.54, 0.63), 0.26, 0.10),
        ((-1.08, 0.54, 0.63), 0.26, 0.10),
    ], normal_vec=(0.0, 0.0, 1.0), n_half=8)
    tail = concat_meshes([vfin_l, mirror_y(vfin_l), htail])

    turret = concat_meshes([
        sphere_mesh((0.88, 0.0, -0.14), 0.10, 0.085, 0.09, n_lat=8, n_lon=14),
    ])
    prop = propeller_mesh((0.0, 0.0, 0.0), radius=0.30, n_blades=2, hub_r=0.04)

    col_fuse = fuselage_loft(fuse_st[::2] + [fuse_st[-1]], n_theta=10)
    col_wl = loft_wing_sections([((0.26, 0.05, 0.14), 0.44, 0.14), ((0.24, 1.90, 0.16), 0.40, 0.12)], n_half=5)
    col_bl = cylinder_mesh((0.05, 0.52, 0.13), (-1.34, 0.52, 0.15), 0.03, 0.025, n_seg=6)
    col_vl = loft_wing_sections([((-1.02, 0.52, 0.14), 0.33, 0.12), ((-1.08, 0.52, 0.65), 0.27, 0.12)],
                                normal_vec=(0.0, 1.0, 0.0), n_half=4)
    col_ht = loft_wing_sections([((-1.08, -0.54, 0.63), 0.26, 0.12), ((-1.08, 0.54, 0.63), 0.26, 0.12)], n_half=4)
    col = concat_meshes([col_fuse, col_wl, mirror_y(col_wl), col_bl, mirror_y(col_bl), col_vl, mirror_y(col_vl), col_ht])

    return UavTargetModel(
        model_dir="target_mohajer2",
        key="mohajer2",
        gui_label="Mohajer-2 (Twin-boom, 3.8 m)",
        description="Mohajer-2 twin-boom tactical UAV (2.91 m L x 3.80 m W), procedural multi-part STL + PBR.",
        length_m=2.91, wingspan_m=3.80, height_m=0.85,
        mass_kg=2.2, inertia_iso=0.16,
        visuals=(
            PartVisual("fuselage", fuselage, (0.82, 0.84, 0.86), metalness=0.10, roughness=0.48),
            PartVisual("wings", wings, (0.80, 0.82, 0.84), metalness=0.10, roughness=0.48),
            PartVisual("booms", booms, (0.74, 0.76, 0.79), metalness=0.20, roughness=0.45),
            PartVisual("tail", tail, (0.80, 0.82, 0.84), metalness=0.10, roughness=0.48),
            PartVisual("turret", turret, (0.14, 0.16, 0.18), metalness=0.35, roughness=0.35),
            PartVisual("prop", prop, (0.14, 0.15, 0.16), metalness=0.20, roughness=0.45,
                       pose=(-0.51, 0.0, 0.02), spin_omega=33.0),
        ),
        collision_tris=col,
    )


def build_ababil1() -> UavTargetModel:
    """Ababil-1 canard pusher UAV: 2.88 m L x 3.25 m W, dark nose, swept canards, swept rear wing + twin fins."""
    body_st = [
        (-1.42, 0.04, 0.06, -0.04),
        (-1.10, 0.10, 0.11, -0.09),
        (-0.35, 0.13, 0.13, -0.11),
        (0.58, 0.13, 0.13, -0.11),
    ]
    fuselage = fuselage_loft(body_st, n_theta=20, power=2.2)

    nose_st = [
        (0.56, 0.132, 0.132, -0.112),
        (0.95, 0.12, 0.115, -0.10),
        (1.28, 0.075, 0.072, -0.065),
        (1.46, 0.012, 0.015, -0.012),
    ]
    nose = fuselage_loft(nose_st, n_theta=20, power=2.1)

    # Front swept canards
    can_l = loft_wing_sections([
        ((0.86, 0.10, 0.02), 0.25, 0.11),
        ((0.58, 0.60, 0.03), 0.12, 0.10),
    ], camber=0.01, n_half=10)
    canards = concat_meshes([can_l, mirror_y(can_l)])

    # Rear swept high-aspect main wing: 3.25 m span
    wing_l = loft_wing_sections([
        ((-0.34, 0.10, 0.05), 0.48, 0.12),
        ((-0.66, 0.80, 0.06), 0.36, 0.11),
        ((-1.06, 1.625, 0.08), 0.19, 0.10),
    ], camber=0.02, n_half=12)
    wings = concat_meshes([wing_l, mirror_y(wing_l)])

    # Twin vertical tail fins mounted mid-wing (slightly canted outward)
    fin_l = loft_wing_sections([
        ((-0.56, 0.56, 0.06), 0.36, 0.10),
        ((-0.96, 0.65, 0.78), 0.15, 0.09),
    ], normal_vec=(0.0, 0.99, -0.12), n_half=8)
    fins = concat_meshes([fin_l, mirror_y(fin_l)])

    prop = propeller_mesh((0.0, 0.0, 0.0), radius=0.31, n_blades=2, hub_r=0.04)

    col_fuse = fuselage_loft(body_st + nose_st[1:], n_theta=10)
    col_cl = loft_wing_sections([((0.86, 0.08, 0.02), 0.25, 0.12), ((0.58, 0.60, 0.03), 0.12, 0.12)], n_half=4)
    col_wl = loft_wing_sections([((-0.34, 0.08, 0.05), 0.48, 0.13), ((-1.06, 1.625, 0.08), 0.19, 0.12)], n_half=5)
    col_fl = loft_wing_sections([((-0.56, 0.56, 0.06), 0.36, 0.12), ((-0.96, 0.65, 0.78), 0.15, 0.12)],
                                normal_vec=(0.0, 0.99, -0.12), n_half=4)
    col = concat_meshes([col_fuse, col_cl, mirror_y(col_cl), col_wl, mirror_y(col_wl), col_fl, mirror_y(col_fl)])

    return UavTargetModel(
        model_dir="target_ababil1",
        key="ababil1",
        gui_label="Ababil-1 (Canard, 3.25 m)",
        description="Ababil-1 canard pusher UAV (2.88 m L x 3.25 m W), procedural multi-part STL + PBR.",
        length_m=2.88, wingspan_m=3.25, height_m=0.91,
        mass_kg=2.0, inertia_iso=0.14,
        visuals=(
            PartVisual("fuselage", fuselage, (0.68, 0.71, 0.75), metalness=0.12, roughness=0.50),
            PartVisual("nose", nose, (0.16, 0.20, 0.26), metalness=0.18, roughness=0.45),
            PartVisual("canards", canards, (0.72, 0.75, 0.78), metalness=0.12, roughness=0.48),
            PartVisual("wings", wings, (0.72, 0.75, 0.78), metalness=0.12, roughness=0.48),
            PartVisual("fins", fins, (0.56, 0.60, 0.65), metalness=0.15, roughness=0.50),
            PartVisual("prop", prop, (0.14, 0.15, 0.16), metalness=0.20, roughness=0.45,
                       pose=(-1.46, 0.0, 0.01), spin_omega=33.0),
        ),
        collision_tris=col,
    )


def build_shahed171() -> UavTargetModel:
    """Shahed-171 Simorgh stealth flying wing: 4.60 m L x 12.00 m W, cranked-kite, dorsal intake, twin pods."""
    # Cranked-kite stealth wing with W-shaped trailing edge (y = 0..+6.0 m mirrored)
    def _wing_sections(n_half: int) -> np.ndarray:
        sec = [
            ((2.30, 0.00, 0.02), 4.60, 0.115),   # center chord 4.60 m (x: +2.30 -> -2.30)
            ((1.95, 0.55, 0.02), 4.05, 0.115),
            ((1.42, 1.35, 0.03), 3.00, 0.110),   # inner W-notch TE at x = -1.58
            ((0.60, 2.60, 0.05), 2.85, 0.105),   # outer crank TE at x = -2.25
            ((-0.55, 4.30, 0.08), 1.68, 0.095),
            ((-1.66, 6.00, 0.12), 0.60, 0.090),  # tip x: -1.66 -> -2.26
        ]
        wl = loft_wing_sections(sec, camber=0.012, n_half=n_half)
        return concat_meshes([wl, mirror_y(wl)])

    wing = _wing_sections(n_half=14)

    # Central blended dorsal fuselage spine (jet duct + avionics hump)
    dorsal = fuselage_loft([
        (-2.15, 0.34, 0.36, 0.02),
        (-1.20, 0.52, 0.62, 0.00),
        (0.10, 0.64, 0.84, 0.00),
        (1.05, 0.58, 0.78, 0.02),
        (1.55, 0.44, 0.62, 0.05),
        (1.92, 0.22, 0.28, 0.05),
    ], n_theta=22, power=2.4)

    # Twin flanking teardrop gear/sensor pods (RQ-170 / Shahed-171 signature)
    pod_l = fuselage_loft([
        (-0.55, 0.10, 0.24, 0.06),
        (0.05, 0.26, 0.46, 0.06),
        (0.65, 0.24, 0.44, 0.06),
        (1.18, 0.06, 0.20, 0.06),
    ], n_theta=16, power=2.2) + np.array([0.0, 0.88, 0.0])
    pods = concat_meshes([pod_l, mirror_y(pod_l)])

    # Dark recessed dorsal jet intake + stealth rear exhaust slot
    intake = concat_meshes([
        box_mesh((1.58, 0.0, 0.52), (0.36, 0.52, 0.24)),
        box_mesh((-2.16, 0.0, 0.24), (0.28, 0.54, 0.14)),
    ])

    col_wing = _wing_sections(n_half=5)
    col_dorsal = fuselage_loft([
        (-2.15, 0.34, 0.36, 0.02),
        (0.10, 0.64, 0.84, 0.00),
        (1.85, 0.24, 0.32, 0.04),
    ], n_theta=10)
    col = concat_meshes([col_wing, col_dorsal])

    return UavTargetModel(
        model_dir="target_shahed171",
        key="shahed171",
        gui_label="Shahed-171 Simorgh (Stealth Wing, 12 m)",
        description="Shahed-171 Simorgh cranked-kite stealth flying wing (4.60 m L x 12.00 m W), procedural STL + PBR.",
        length_m=4.60, wingspan_m=12.00, height_m=1.10,
        mass_kg=3.5, inertia_iso=0.32,
        visuals=(
            PartVisual("wing", wing, (0.46, 0.50, 0.54), metalness=0.15, roughness=0.62),
            PartVisual("dorsal", dorsal, (0.42, 0.46, 0.50), metalness=0.15, roughness=0.60),
            PartVisual("pods", pods, (0.40, 0.44, 0.48), metalness=0.15, roughness=0.60),
            PartVisual("intake", intake, (0.09, 0.10, 0.12), metalness=0.30, roughness=0.45),
        ),
        collision_tris=col,
    )


def build_shahed107() -> UavTargetModel:
    """Shahed-107 loitering UAV: 2.50 m L x 3.00 m W, carbon-fiber cylinder, metallic nose, red ring, X-tail."""
    body_st = [
        (-1.18, 0.068, 0.068, -0.068),
        (-0.85, 0.088, 0.088, -0.088),
        (0.52, 0.096, 0.096, -0.096),
        (0.92, 0.095, 0.095, -0.095),
    ]
    fuselage = fuselage_loft(body_st, n_theta=22, power=2.0)

    # Metallic pointed conical-ogive warhead nose (x = +0.92..+1.30 m)
    nose_st = [
        (0.91, 0.096, 0.096, -0.096),
        (1.06, 0.074, 0.074, -0.074),
        (1.20, 0.040, 0.040, -0.040),
        (1.30, 0.008, 0.008, -0.008),
    ]
    nose = fuselage_loft(nose_st, n_theta=20, power=2.0)

    # Thin red collar behind nose section
    stripe = fuselage_loft([
        (0.45, 0.099, 0.099, -0.099),
        (0.51, 0.099, 0.099, -0.099),
    ], n_theta=22, power=2.0)

    # Straight high-mounted rectangular wing: 3.00 m span
    wing_l = loft_wing_sections([
        ((0.28, 0.04, 0.095), 0.28, 0.13),
        ((0.27, 1.46, 0.095), 0.27, 0.12),
        ((0.25, 1.50, 0.095), 0.22, 0.10),
    ], camber=0.02, n_half=12)
    wings = concat_meshes([wing_l, mirror_y(wing_l)])

    # X-shaped 4-fin cruciform stabilizing tail (45 deg diagonals)
    x_fins = []
    for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            # Normal perpendicular to fin span direction (0, sy, sz)
            nv = (0.0, -sz, sy)
            fin = loft_wing_sections([
                ((-0.78, 0.05 * sy, 0.05 * sz), 0.24, 0.10),
                ((-0.94, 0.31 * sy, 0.31 * sz), 0.13, 0.09),
            ], normal_vec=nv, n_half=8)
            x_fins.append(fin)
    xtail = concat_meshes(x_fins)

    engine = concat_meshes([
        cylinder_mesh((-1.16, 0.0, 0.0), (-1.24, 0.0, 0.0), 0.055, 0.045, n_seg=12),
        box_mesh((-1.18, 0.0, -0.05), (0.09, 0.11, 0.08)),
    ])
    prop = propeller_mesh((0.0, 0.0, 0.0), radius=0.24, n_blades=2, hub_r=0.032)

    col_fuse = fuselage_loft(body_st + nose_st[1:], n_theta=10)
    col_wl = loft_wing_sections([((0.28, 0.03, 0.095), 0.28, 0.14), ((0.26, 1.50, 0.095), 0.26, 0.12)], n_half=5)
    col_xfins = [
        loft_wing_sections([((-0.78, 0.04 * sy, 0.04 * sz), 0.24, 0.12), ((-0.94, 0.31 * sy, 0.31 * sz), 0.13, 0.12)],
                           normal_vec=(0.0, -sz, sy), n_half=4)
        for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ]
    col = concat_meshes([col_fuse, col_wl, mirror_y(col_wl), *col_xfins])

    return UavTargetModel(
        model_dir="target_shahed107",
        key="shahed107",
        gui_label="Shahed-107 (X-tail, 3.0 m)",
        description="Shahed-107 carbon-fiber X-tail loitering UAV (2.50 m L x 3.00 m W), procedural STL + PBR.",
        length_m=2.50, wingspan_m=3.00, height_m=0.62,
        mass_kg=1.8, inertia_iso=0.10,
        visuals=(
            PartVisual("fuselage", fuselage, (0.16, 0.18, 0.19), metalness=0.20, roughness=0.45),
            PartVisual("nose", nose, (0.56, 0.59, 0.62), metalness=0.45, roughness=0.35),
            PartVisual("stripe", stripe, (0.72, 0.16, 0.14), metalness=0.10, roughness=0.45),
            PartVisual("wings", wings, (0.18, 0.20, 0.21), metalness=0.18, roughness=0.48),
            PartVisual("xtail", xtail, (0.17, 0.19, 0.20), metalness=0.18, roughness=0.48),
            PartVisual("engine", engine, (0.45, 0.47, 0.50), metalness=0.55, roughness=0.38),
            PartVisual("prop", prop, (0.12, 0.13, 0.14), metalness=0.20, roughness=0.45,
                       pose=(-1.26, 0.0, 0.0), spin_omega=35.0),
        ),
        collision_tris=col,
    )


def build_shahed136() -> UavTargetModel:
    """Shahed-136 / Geran-2 delta UAV: 3.50 m L x 2.50 m W, protruding bullet nose, blue band, tip endplates, prop."""
    # Central fuselage + bullet nose (x = -1.52..+1.85 m)
    fuse_st = [
        (-1.52, 0.14, 0.14, -0.10),
        (-0.80, 0.17, 0.17, -0.13),
        (0.30, 0.17, 0.17, -0.14),
        (0.95, 0.15, 0.15, -0.13),
        (1.45, 0.135, 0.135, -0.12),
        (1.70, 0.095, 0.095, -0.085),
        (1.82, 0.045, 0.045, -0.040),
        (1.85, 0.012, 0.012, -0.012),
    ]
    fuselage = fuselage_loft(fuse_st, n_theta=22, power=2.0)

    # Cropped delta wing (y = 0..1.25 m mirrored, straight TE at x = -1.52 m)
    def _delta(n_half: int) -> np.ndarray:
        wl = loft_wing_sections([
            ((0.95, 0.12, 0.01), 2.47, 0.095),
            ((0.35, 0.50, 0.01), 1.87, 0.095),
            ((-0.25, 0.88, 0.01), 1.27, 0.090),
            ((-0.78, 1.25, 0.01), 0.74, 0.085),
        ], camber=0.0, n_half=n_half)
        return concat_meshes([wl, mirror_y(wl)])

    delta_wing = _delta(n_half=12)
    body = concat_meshes([fuselage, delta_wing])

    # Signature dark blue nose stripe
    stripe = fuselage_loft([
        (1.18, 0.146, 0.146, -0.129),
        (1.26, 0.145, 0.145, -0.128),
    ], n_theta=22, power=2.0)

    # Large vertical wingtip endplate stabilizers (extending both above AND below tips!)
    ep_l = loft_wing_sections([
        ((-0.82, 1.25, -0.22), 0.72, 0.05),
        ((-0.78, 1.25, 0.01), 0.77, 0.05),
        ((-0.94, 1.25, 0.36), 0.61, 0.05),
    ], normal_vec=(0.0, 1.0, 0.0), n_half=8)
    endplates = concat_meshes([ep_l, mirror_y(ep_l)])

    # Exposed rear twin-cylinder boxer engine block at trailing edge
    engine = concat_meshes([
        box_mesh((-1.56, 0.0, 0.01), (0.20, 0.24, 0.18)),
        cylinder_mesh((-1.56, -0.18, 0.01), (-1.56, 0.18, 0.01), 0.055, 0.055, n_seg=12),
    ])
    prop = propeller_mesh((0.0, 0.0, 0.0), radius=0.31, n_blades=2, hub_r=0.042)

    col_fuse = fuselage_loft(fuse_st[::2] + [fuse_st[-1]], n_theta=10)
    col_ep_l = loft_wing_sections([
        ((-0.82, 1.25, -0.22), 0.72, 0.07),
        ((-0.94, 1.25, 0.36), 0.61, 0.07),
    ], normal_vec=(0.0, 1.0, 0.0), n_half=4)
    col = concat_meshes([col_fuse, _delta(n_half=5), col_ep_l, mirror_y(col_ep_l)])

    return UavTargetModel(
        model_dir="target_shahed136",
        key="shahed136",
        gui_label="Shahed-136 / Geran-2 (Delta, 2.5 m)",
        description="Shahed-136 / Geran-2 cropped-delta UAV (3.50 m L x 2.50 m W), procedural multi-part STL + PBR.",
        length_m=3.50, wingspan_m=2.50, height_m=0.58,
        mass_kg=2.2, inertia_iso=0.14,
        visuals=(
            PartVisual("body", body, (0.86, 0.87, 0.87), metalness=0.08, roughness=0.48),
            PartVisual("stripe", stripe, (0.14, 0.20, 0.48), metalness=0.10, roughness=0.45),
            PartVisual("endplates", endplates, (0.82, 0.84, 0.85), metalness=0.08, roughness=0.50),
            PartVisual("engine", engine, (0.24, 0.26, 0.28), metalness=0.55, roughness=0.40),
            PartVisual("prop", prop, (0.28, 0.25, 0.22), metalness=0.15, roughness=0.55,
                       pose=(-1.65, 0.0, 0.01), spin_omega=33.0),
        ),
        collision_tris=col,
    )


UAV_BUILDERS = (
    build_shahed129,
    build_mohajer2,
    build_ababil1,
    build_shahed171,
    build_shahed107,
    build_shahed136,
)

# Registry metadata (key -> (model_dir, gui_label, span_m, (L, W, H)))
UAV_TARGET_META: Dict[str, Tuple[str, str, float, Tuple[float, float, float]]] = {
    "shahed129": ("target_shahed129", "Shahed-129 (MALE UAV, 16 m)", 16.00, (8.00, 16.00, 2.00)),
    "mohajer2":  ("target_mohajer2",  "Mohajer-2 (Twin-boom, 3.8 m)", 3.80, (2.91, 3.80, 0.85)),
    "ababil1":   ("target_ababil1",   "Ababil-1 (Canard, 3.25 m)", 3.25, (2.88, 3.25, 0.91)),
    "shahed171": ("target_shahed171", "Shahed-171 Simorgh (Stealth Wing, 12 m)", 12.00, (4.60, 12.00, 1.10)),
    "shahed107": ("target_shahed107", "Shahed-107 (X-tail, 3.0 m)", 3.00, (2.50, 3.00, 0.62)),
    "shahed136": ("target_shahed136", "Shahed-136 / Geran-2 (Delta, 2.5 m)", 2.50, (3.50, 2.50, 0.58)),
}


# ------------------------------------------------------------------ SDF & model writer
def _sdf_for_model(m: UavTargetModel) -> str:
    vis_blocks: List[str] = []
    spin_blocks: List[str] = []
    for p in m.visuals:
        r, g, b = p.rgb
        pose_xml = (f'        <pose>{p.pose[0]:g} {p.pose[1]:g} {p.pose[2]:g} 0 0 0</pose>\n'
                    if p.pose is not None else "")
        vis_blocks.append(
            f'      <visual name="{p.name}">\n'
            f'{pose_xml}'
            f'        <geometry><mesh><uri>model://{m.model_dir}/meshes/{p.name}.stl</uri></mesh></geometry>\n'
            f'        <material>\n'
            f'          <ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>\n'
            f'          <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>\n'
            f'          <specular>0.35 0.35 0.35 1</specular>\n'
            f'          <pbr><metal><metalness>{p.metalness:.2f}</metalness><roughness>{p.roughness:.2f}</roughness></metal></pbr>\n'
            f'        </material>\n'
            f'      </visual>'
        )
        if p.spin_omega:
            ax, ay, az = p.spin_axis
            spin_blocks.append(
                f'      <prop><visual>{p.name}</visual><axis>{ax:g} {ay:g} {az:g}</axis>'
                f'<omega>{p.spin_omega:g}</omega></prop>'
            )
    vis_xml = "\n".join(vis_blocks)
    plugin_xml = (
        '\n    <plugin filename="PropSpin" name="drone_chase::PropSpin">\n'
        '      <link_name>body</link_name>\n'
        + "\n".join(spin_blocks)
        + "\n    </plugin>"
    ) if spin_blocks else ""
    I = m.inertia_iso
    return f"""<?xml version="1.0"?>
<!-- {m.description}
     FLU frame (+x forward, +y left, +z up). Generated by sim/gazebo_targets_uav.py. -->
<sdf version="1.9">
  <model name="{m.model_dir}">
    <static>false</static>
    <link name="body">
      <kinematic>false</kinematic>
      <gravity>false</gravity>
      <inertial>
        <mass>{m.mass_kg:g}</mass>
        <!-- Isotropic inertia eliminates explicit-Euler gyroscopic blowup (w x Iw = 0) after impact -->
        <inertia><ixx>{I:g}</ixx><ixy>0</ixy><ixz>0</ixz><iyy>{I:g}</iyy><iyz>0</iyz><izz>{I:g}</izz></inertia>
      </inertial>
      <collision name="body_collision">
        <geometry><mesh><uri>model://{m.model_dir}/meshes/collision.stl</uri></mesh></geometry>
        <surface>
          <bounce><restitution_coefficient>0.05</restitution_coefficient><threshold>0.0</threshold></bounce>
          <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
          <contact><ode><soft_cfm>0.005</soft_cfm><soft_erp>0.2</soft_erp></ode></contact>
        </surface>
      </collision>
      <sensor name="impact_contact" type="contact">
        <contact>
          <collision>body_collision</collision>
        </contact>
        <always_on>true</always_on>
        <update_rate>200</update_rate>
      </sensor>
{vis_xml}
    </link>{plugin_xml}
  </model>
</sdf>
"""


def _model_config(m: UavTargetModel) -> str:
    return f"""<?xml version="1.0"?>
<model>
  <name>{m.model_dir}</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>{m.description}</description>
</model>
"""


def write_all_uav_models(models_dir: Path = MODELS_DIR) -> List[Path]:
    """Generate all 6 procedural UAV target models under `models_dir` and return their directories."""
    written: List[Path] = []
    for builder in UAV_BUILDERS:
        m = builder()
        d = models_dir / m.model_dir
        mesh_dir = d / "meshes"
        mesh_dir.mkdir(parents=True, exist_ok=True)
        for part in m.visuals:
            write_binary_stl(mesh_dir / f"{part.name}.stl", part.tris)
        write_binary_stl(mesh_dir / "collision.stl", m.collision_tris)
        (d / "model.sdf").write_text(_sdf_for_model(m))
        (d / "model.config").write_text(_model_config(m))
        all_v = concat_meshes([
            p.tris + np.array(p.pose, dtype=np.float64) if p.pose is not None else p.tris
            for p in m.visuals
        ]).reshape(-1, 3)
        dims = all_v.max(axis=0) - all_v.min(axis=0)
        print(
            f"[ok] {m.model_dir:18s}  dims=({dims[0]:.2f} L x {dims[1]:.2f} W x {dims[2]:.2f} H) m  "
            f"vis_tris={sum(len(p.tris) for p in m.visuals):4d}  col_tris={len(m.collision_tris):3d}"
        )
        written.append(d)
    return written


if __name__ == "__main__":
    write_all_uav_models()
