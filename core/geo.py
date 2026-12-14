from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from pyproj import Transformer

ArrayLike = Union[float, np.ndarray]

# always_xy=True uses (lon, lat, h) <-> (X, Y, Z) ordering
_GEO2ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
_ECEF2GEO = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)


def _transform(tr: Transformer, a: np.ndarray, b: np.ndarray, c: np.ndarray):
    """Call pyproj; use scalar path for size-1 arrays to avoid NumPy >= 1.25 DeprecationWarning."""
    if a.size == 1:
        x, y, z = tr.transform(float(a[0]), float(b[0]), float(c[0]))
        return np.array([x]), np.array([y]), np.array([z])
    x, y, z = tr.transform(a, b, c)
    return np.asarray(x), np.asarray(y), np.asarray(z)


def wrap_pi(angle: ArrayLike) -> ArrayLike:
    """Wrap angle(s) in radians to [-pi, pi)."""
    return (np.asarray(angle, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def bearing_to_yaw_enu(bearing_rad: ArrayLike) -> ArrayLike:
    """Convert NED bearing/heading (clockwise from North) to ENU yaw (CCW from East)."""
    return wrap_pi(math.pi / 2.0 - np.asarray(bearing_rad, dtype=float))


def yaw_enu_to_bearing(psi_rad: ArrayLike) -> ArrayLike:
    """Convert ENU yaw to NED bearing/heading in [0, 2*pi) (for ArduPilot yaw commands)."""
    return (math.pi / 2.0 - np.asarray(psi_rad, dtype=float)) % (2.0 * math.pi)


def swap_ned_enu(v: ArrayLike) -> np.ndarray:
    """Swap (N, E, D) <-> (E, N, U): [a, b, c] -> [b, a, -c]. Involution ignoring meridian convergence.

    For exact velocity conversion across positions, use GeoFrame.vel_ned_to_enu.
    """
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 1], v[..., 0], -v[..., 2]], axis=-1)


ned_to_enu = swap_ned_enu
enu_to_ned = swap_ned_enu


def _enu_axes_in_ecef(lat_deg: ArrayLike, lon_deg: ArrayLike) -> np.ndarray:
    """Return R (..., 3, 3) where R[..., i, k] is the i-th ECEF component of axis k (E, N, U)."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    zero = np.zeros_like(sl)
    e = np.stack([-so, co, zero], axis=-1)
    n = np.stack([-sl * co, -sl * so, cl], axis=-1)
    u = np.stack([cl * co, cl * so, sl], axis=-1)
    return np.stack([e, n, u], axis=-1)


@dataclass(frozen=True)
class Origin:
    """Shared ENU tangent-plane origin. alt_m uses the same altitude datum as all altitudes (default AMSL)."""

    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0
    alt_datum: str = "AMSL"

    def __post_init__(self) -> None:
        if not (-90.0 <= self.lat_deg <= 90.0):
            raise ValueError(f"lat_deg out of [-90, 90]: {self.lat_deg}")
        if not (-180.0 <= self.lon_deg <= 180.0):
            raise ValueError(f"lon_deg out of [-180, 180]: {self.lon_deg}")
        if not math.isfinite(self.alt_m):
            raise ValueError(f"alt_m must be finite: {self.alt_m}")

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "Origin":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            lat_deg=float(d["lat_deg"]),
            lon_deg=float(d["lon_deg"]),
            alt_m=float(d.get("alt_m", 0.0)),
            alt_datum=str(d.get("alt_datum", "AMSL")),
        )


class GeoFrame:
    """WGS84 <-> local ENU coordinate conversions around an Origin."""

    def __init__(self, origin: Origin) -> None:
        self.origin = origin
        x, y, z = _GEO2ECEF.transform(origin.lon_deg, origin.lat_deg, origin.alt_m)
        self._ecef0 = np.array([x, y, z], dtype=float)
        self._R0 = _enu_axes_in_ecef(origin.lat_deg, origin.lon_deg)  # (3, 3)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "GeoFrame":
        return cls(Origin.from_json(path))

    def geodetic_to_enu(self, lat_deg: ArrayLike, lon_deg: ArrayLike, alt_m: ArrayLike) -> np.ndarray:
        """Convert (lat, lon, alt) to ENU [m] with broadcast shape (..., 3)."""
        lat, lon, alt = np.broadcast_arrays(
            *(np.asarray(a, dtype=float) for a in (lat_deg, lon_deg, alt_m))
        )
        shape = lat.shape
        x, y, z = _transform(_GEO2ECEF, lon.flatten(), lat.flatten(), alt.flatten())
        d = np.stack([x, y, z], axis=-1) - self._ecef0
        return (d @ self._R0).reshape(shape + (3,))

    def enu_to_geodetic(self, enu: ArrayLike) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convert ENU (..., 3) to (lat_deg, lon_deg, alt_m); returns scalars for a single (3,) input."""
        enu = np.asarray(enu, dtype=float)
        shape = enu.shape[:-1]
        ecef = self._ecef0 + enu.reshape(-1, 3) @ self._R0.T
        lon, lat, alt = _transform(_ECEF2GEO, ecef[:, 0].copy(), ecef[:, 1].copy(), ecef[:, 2].copy())
        return tuple(np.asarray(a).reshape(shape)[()] for a in (lat, lon, alt))  # type: ignore[return-value]

    def vel_ned_to_enu(
        self,
        v_ned: ArrayLike,
        lat_deg: Optional[ArrayLike] = None,
        lon_deg: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """Convert [vN, vE, vD] at (lat, lon) to [vE, vN, vU] in the Origin ENU frame.

        If lat/lon are omitted, performs a direct axis swap ignoring meridian convergence.
        """
        v_loc = swap_ned_enu(v_ned)  # Local ENU at the object position
        if lat_deg is None or lon_deg is None:
            return v_loc
        Rp = _enu_axes_in_ecef(lat_deg, lon_deg)
        v_ecef = np.einsum("...ik,...k->...i", Rp, v_loc)
        return v_ecef @ self._R0

    def vel_enu_to_ned(
        self,
        v_enu: ArrayLike,
        lat_deg: Optional[ArrayLike] = None,
        lon_deg: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """Convert [vE, vN, vU] in the Origin ENU frame to [vN, vE, vD] at (lat, lon)."""
        v_enu = np.asarray(v_enu, dtype=float)
        if lat_deg is None or lon_deg is None:
            return swap_ned_enu(v_enu)
        Rp = _enu_axes_in_ecef(lat_deg, lon_deg)
        v_ecef = v_enu @ self._R0.T
        v_loc = np.einsum("...ik,...i->...k", Rp, v_ecef)  # Rp^T @ v_ecef
        return swap_ned_enu(v_loc)
