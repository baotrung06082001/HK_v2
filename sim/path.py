"""sim/path.py -- scenario segments (Segment), arc-length reference path, and dynamically feasible speed profile.

The reference path is uniformly sampled in arc length (ds, default 0.1 m): s, x, y, z, psi, kappa, v_cap.
psi is stored unwrapped (continuous); path followers use wrap_pi when comparing headings.
Geometry uses analytic segment formulas (no numerical differentiation) so curvature kappa is exact.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Tuple

import numpy as np

from .vehicle import VehicleParams

SEGMENT_TYPES = ("straight", "arc", "stop", "lane_change")


# ============================================================================ Segment
@dataclass(frozen=True)
class Segment:
    """A single scenario path segment.

    straight    : length_m, speed_mps
    arc         : radius_m, angle_deg (> 0 left / CCW turn, < 0 right turn), speed_mps
    lane_change : offset_m (> 0 left), length_m (longitudinal), speed_mps; quintic path with continuous kappa
    stop        : duration_s (decelerate to 0, hold for duration_s seconds, then accelerate again)
    grade (optional, all types except stop): slope dz/ds, e.g., 0.05 = 5% climb.
    Omitting speed_mps inherits the previous segment's speed.
    """

    type: str
    length_m: Optional[float] = None
    radius_m: Optional[float] = None
    angle_deg: Optional[float] = None
    offset_m: Optional[float] = None
    duration_s: Optional[float] = None
    speed_mps: Optional[float] = None
    grade: float = 0.0

    def __post_init__(self) -> None:
        if self.type not in SEGMENT_TYPES:
            raise ValueError(f"type must be in {SEGMENT_TYPES}, got {self.type!r}")
        need = {
            "straight": ("length_m",),
            "arc": ("radius_m", "angle_deg"),
            "lane_change": ("offset_m", "length_m"),
            "stop": ("duration_s",),
        }[self.type]
        for k in need:
            if getattr(self, k) is None:
                raise ValueError(f"segment '{self.type}' missing required field {k}")
        if self.length_m is not None and not self.length_m > 0.0:
            raise ValueError("length_m must be > 0")
        if self.radius_m is not None and not self.radius_m > 0.0:
            raise ValueError("radius_m must be > 0")
        if self.angle_deg is not None and (self.angle_deg == 0.0 or abs(self.angle_deg) > 720.0):
            raise ValueError("angle_deg must be non-zero with |angle| <= 720")
        if self.offset_m is not None and self.offset_m == 0.0:
            raise ValueError("offset_m must be non-zero")
        if self.duration_s is not None and self.duration_s < 0.0:
            raise ValueError("duration_s must be >= 0")
        if self.speed_mps is not None and self.speed_mps < 0.0:
            raise ValueError("speed_mps must be >= 0")
        if abs(self.grade) > 0.3:
            raise ValueError("|grade| > 0.3 is out of range (~16.7 deg road/climb slope limit)")

    @classmethod
    def from_dict(cls, d: Dict) -> "Segment":
        allowed = {f.name for f in fields(cls)}
        extra = set(d) - allowed
        if extra:
            raise ValueError(f"segment has unknown fields: {sorted(extra)}; allowed: {sorted(allowed)}")
        return cls(**d)

    def to_dict(self) -> Dict:
        out = {"type": self.type}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name != "type" and v is not None and not (f.name == "grade" and v == 0.0):
                out[f.name] = v
        return out


# ============================================================================ Path
@dataclass
class Path:
    ds_m: float
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    psi: np.ndarray            # unwrapped
    kappa: np.ndarray
    v_cap: np.ndarray          # per-segment speed cap (before dynamic feasibility)
    stops: List[Tuple[int, float, float]] = field(default_factory=list)  # (sample_idx, s, duration_s)
    seg_start_s: List[float] = field(default_factory=list)               # starting s of each segment (aligned with segments list)

    @property
    def length_m(self) -> float:
        return float(self.s[-1])

    def __len__(self) -> int:
        return self.s.shape[0]


def _rot(psi0: float, xl: np.ndarray, yl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c, s = math.cos(psi0), math.sin(psi0)
    return c * xl - s * yl, s * xl + c * yl


def _straight(x0, y0, psi0, length, ds):
    n = max(int(math.ceil(length / ds)), 1)
    sl = np.linspace(0.0, length, n + 1)[1:]
    return x0 + sl * math.cos(psi0), y0 + sl * math.sin(psi0), np.full(n, psi0), np.zeros(n), sl


def _arc(x0, y0, psi0, radius, angle_rad, ds):
    sign = 1.0 if angle_rad > 0 else -1.0
    length = radius * abs(angle_rad)
    n = max(int(math.ceil(length / ds)), 1)
    sl = np.linspace(0.0, length, n + 1)[1:]
    psi = psi0 + sign * sl / radius
    n0 = np.array([-math.sin(psi0), math.cos(psi0)])
    cx, cy = x0 + sign * radius * n0[0], y0 + sign * radius * n0[1]
    x = cx - sign * radius * (-np.sin(psi))
    y = cy - sign * radius * np.cos(psi)
    return x, y, psi, np.full(n, sign / radius), sl


def _lane_change(x0, y0, psi0, offset, length, ds):
    """y_l(tau) = d * (10*tau^3 - 15*tau^4 + 6*tau^5), x_l = Lc * tau; resampled uniformly in arc length."""
    tau = np.linspace(0.0, 1.0, 4001)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(length * tau), np.diff(offset * (10 * tau**3 - 15 * tau**4 + 6 * tau**5))))])
    total = float(cum[-1])
    n = max(int(math.ceil(total / ds)), 1)
    sl = np.linspace(0.0, total, n + 1)[1:]
    t = np.interp(sl, cum, tau)
    xl = length * t
    yl = offset * (10 * t**3 - 15 * t**4 + 6 * t**5)
    y1 = offset * (30 * t**2 - 60 * t**3 + 30 * t**4)
    y2 = offset * (60 * t - 180 * t**2 + 120 * t**3)
    psi_l = np.arctan2(y1, length)
    kappa = length * y2 / (length**2 + y1**2) ** 1.5
    dx, dy = _rot(psi0, xl, yl)
    return x0 + dx, y0 + dy, psi0 + psi_l, kappa, sl


def build_path(
    segments: List[Segment],
    x0: float = 0.0, y0: float = 0.0, z0: float = 0.0, psi0: float = 0.0,
    initial_speed_mps: Optional[float] = None, ds_m: float = 0.1,
) -> Path:
    """Build a reference path from segments starting at (x0, y0, z0) with heading psi0 (ENU)."""
    if not segments:
        raise ValueError("scenario has no segments")
    if not ds_m > 0.0:
        raise ValueError("ds_m must be > 0")

    S, X, Y, Z, P, K, V = ([0.0], [x0], [y0], [z0], [psi0], [0.0], [0.0])
    stops: List[Tuple[int, float, float]] = []
    seg_start: List[float] = []
    speed = initial_speed_mps
    n_pts = 1
    for seg in segments:
        seg_start.append(S[-1])
        if seg.type == "stop":
            stops.append((n_pts - 1, S[-1], float(seg.duration_s)))
            continue
        if seg.speed_mps is not None:
            speed = seg.speed_mps
        if speed is None:
            raise ValueError("first segment must specify speed_mps (or scenario must set start.speed_mps)")
        xs, ys, ps, ks, sl = (
            _straight(X[-1], Y[-1], P[-1], seg.length_m, ds_m) if seg.type == "straight"
            else _arc(X[-1], Y[-1], P[-1], seg.radius_m, math.radians(seg.angle_deg), ds_m) if seg.type == "arc"
            else _lane_change(X[-1], Y[-1], P[-1], seg.offset_m, seg.length_m, ds_m)
        )
        s_prev = S[-1]
        S.extend(s_prev + sl)
        Z.extend(Z[-1] + seg.grade * sl)
        X.extend(xs); Y.extend(ys); P.extend(ps); K.extend(ks)
        V.extend([speed] * len(sl))
        n_pts = len(S)
    if len(S) < 2:
        raise ValueError("scenario has no motion segments")
    K[0], V[0] = K[1], V[1]
    return Path(
        ds_m=ds_m, s=np.array(S), x=np.array(X), y=np.array(Y), z=np.array(Z),
        psi=np.array(P), kappa=np.array(K), v_cap=np.array(V), stops=stops, seg_start_s=seg_start,
    )


# ============================================================================ speed profile
def speed_profile(
    path: Path, vp: VehicleParams,
    v_init: Optional[float] = None, v_final: Optional[float] = None, margin: float = 0.9,
    start_index: int = 0,
) -> np.ndarray:
    """Dynamically feasible speed profile v(s): v <= v_cap, v <= sqrt(a_lat / |kappa|), v = 0 at stops, and
    v^2(i+1) <= v^2(i) + 2*margin*a_acc*ds (accel), v^2(i) <= v^2(i+1) + 2*margin*a_brk*ds (braking).

    `start_index`: sample where v_init applies (used when recomputing after a stop from the current position);
    earlier samples are filled with v[start_index] (vehicle does not reverse)."""
    if not 0.0 < margin <= 1.0:
        raise ValueError("margin must be in (0, 1]")
    v = np.minimum(path.v_cap, vp.max_speed_mps)
    k = np.abs(path.kappa)
    nz = k > 1e-9
    v[nz] = np.minimum(v[nz], np.sqrt(vp.max_lat_accel_mps2 / k[nz]))
    for idx, _, _ in path.stops:
        v[idx] = 0.0
    if not 0 <= start_index < len(v):
        raise ValueError("start_index out of path bounds")
    if v_init is not None:
        v[start_index] = min(v[start_index], v_init)
    if v_final is not None:
        v[-1] = min(v[-1], v_final)
    a_b, a_a = margin * vp.max_brake_mps2, margin * vp.max_accel_mps2
    ds_arr = np.diff(path.s)
    for i in range(len(v) - 2, start_index - 1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * a_b * ds_arr[i]))
    for i in range(start_index + 1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * a_a * ds_arr[i - 1]))
    v[:start_index] = v[start_index]
    return v
