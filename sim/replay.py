from __future__ import annotations

import math
from pathlib import Path as FsPath
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np

from core.geo import GeoFrame, wrap_pi
from core.io_schema import Measurement
from .vehicle import TruthTrajectory

TRUTH_SCHEMA = "drone_chase.truth/1"
MEAS_SCHEMA = "drone_chase.isac_meas/1"


def _read_csv(path: Union[str, FsPath]):
    import pandas as pd

    meta: Dict[str, str] = {}
    with FsPath(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            k, _, v = line[1:].strip().partition("=")
            meta[k.strip()] = v.strip()
    return meta, pd.read_csv(path, comment="#", skip_blank_lines=True, float_precision="round_trip")


def _check_schema(meta: Dict[str, str], prefix: str) -> None:
    s = meta.get("schema")
    if s is not None and not s.startswith(prefix):
        raise ValueError(f"schema '{s}' does not match '{prefix}...'")


# ============================================================================ truth from CSV
def load_truth_csv(path: Union[str, FsPath], dt_s: float = 0.02, clock: Optional[str] = None,
                   wheelbase_m: float = 2.7, v_min_heading_mps: float = 0.3) -> TruthTrajectory:
    """Load a truth trajectory CSV, resample uniformly at dt_s via cubic spline, and derive psi, omega, a, and delta."""
    from scipy.interpolate import CubicSpline

    meta, df = _read_csv(path)
    _check_schema(meta, "drone_chase.truth/")
    for c in ("t_s", "pE_m", "pN_m"):
        if c not in df.columns:
            raise ValueError(f"truth CSV missing required column {c}")
    df = df.dropna(subset=["t_s", "pE_m", "pN_m"])
    t = df["t_s"].to_numpy(float)
    if t.size < 4 or not np.all(np.diff(t) > 0.0):
        raise ValueError("t_s must be strictly increasing with >= 4 samples")
    tu = np.arange(t[0], t[-1] + 1e-9, dt_s)
    tu = tu[tu <= t[-1] + 1e-12]

    def series(pos: str, vel: str):
        sp = CubicSpline(t, df[pos].to_numpy(float)) if pos in df.columns else None
        if sp is None:
            return np.zeros_like(tu), np.zeros_like(tu)
        has_v = vel in df.columns and df[vel].notna().all()
        p = sp(tu)
        v = CubicSpline(t, df[vel].to_numpy(float))(tu) if has_v else sp(tu, 1)
        return p, v

    pE, vE = series("pE_m", "vE_mps")
    pN, vN = series("pN_m", "vN_mps")
    pU, vU = series("pU_m", "vU_mps")
    speed = np.hypot(vE, vN)

    if "psi_rad" in df.columns and df["psi_rad"].notna().all():
        psi_u = CubicSpline(t, np.unwrap(df["psi_rad"].to_numpy(float)))(tu)
    else:                                              # Derive heading from velocity; hold last valid psi at low speed
        raw = np.arctan2(vN, vE)
        ok = speed > v_min_heading_mps
        if not ok.any():
            raise ValueError("target never exceeds v_min_heading_mps; cannot determine heading psi")
        idx = np.maximum.accumulate(np.where(ok, np.arange(tu.size), -1))
        idx[idx < 0] = int(np.argmax(ok))
        psi_u = np.unwrap(raw[idx])
    psi = wrap_pi(psi_u)

    k = max(int(round(0.1 / dt_s)), 1)                 # Smooth omega over ~0.1 s
    omega = np.convolve(np.gradient(psi_u, dt_s), np.ones(k) / k, mode="same")
    omega[speed <= v_min_heading_mps] = 0.0
    a_long = np.gradient(speed, dt_s)
    delta = np.arctan(wheelbase_m * omega / np.maximum(speed, v_min_heading_mps))
    return TruthTrajectory(
        t_s=tu, pE_m=pE, pN_m=pN, pU_m=pU, vE_mps=vE, vN_mps=vN, vU_mps=vU,
        speed_mps=speed, psi_rad=psi, omega_rad_s=omega, a_long_mps2=a_long, a_lat_mps2=speed * omega,
        delta_rad=delta, clock=clock or meta.get("clock", "SIM"),
        meta={"source_file": str(path), "scenario": FsPath(path).stem, "dt_s": dt_s, "ref_point": "as_exported"},
    )


# ============================================================================ measurements from CSV
_GEO_COLS = ("lat_deg", "lon_deg", "alt_amsl_m", "vN_mps", "vE_mps", "vD_mps", "sigN_m", "sigE_m", "sigD_m",
             "rho_NE", "sigvN_mps", "sigvE_mps", "sigvD_mps")


def _num(x) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def load_measurements_csv(path: Union[str, FsPath], frame: Optional[GeoFrame] = None) -> "MeasurementStream":
    """Load measurements from CSV; ENU-format files require frame (shared Origin) to convert to GPS/NED."""
    meta, df = _read_csv(path)
    _check_schema(meta, "drone_chase.isac_meas/")
    if "status" in df.columns:
        df = df.loc[df["status"] == 0]
    if "t_meas_s" not in df.columns:
        raise ValueError("meas CSV missing column t_meas_s")
    df = df.dropna(subset=["t_meas_s"]).reset_index(drop=True)
    clock = meta.get("clock", "SIM")
    n = len(df)
    if n == 0:
        return MeasurementStream([], name=FsPath(path).stem)

    if "lat_deg" in df.columns:
        g = {c: (df[c].to_numpy(float) if c in df.columns else np.full(n, np.nan)) for c in _GEO_COLS}
    elif "pE_m" in df.columns:
        if frame is None:
            raise ValueError("ENU CSV requires frame=GeoFrame (shared Origin)")
        def c(name: str) -> np.ndarray:
            return df[name].to_numpy(float) if name in df.columns else np.full(n, np.nan)
        pE, pN, pU = c("pE_m"), c("pN_m"), c("pU_m")
        has_u = ~np.isnan(pU)
        enu = np.stack([pE, pN, np.where(has_u, pU, 0.0)], -1)
        lat, lon, alt = (np.atleast_1d(a) for a in frame.enu_to_geodetic(enu))
        v_enu = np.stack([c("vE_mps"), c("vN_mps"), c("vU_mps")], -1)
        v_ned = frame.vel_enu_to_ned(np.nan_to_num(v_enu), lat, lon)
        has_vh = ~np.isnan(v_enu[:, 0]) & ~np.isnan(v_enu[:, 1])
        has_vv = ~np.isnan(v_enu[:, 2])
        g = {
            "lat_deg": lat, "lon_deg": lon, "alt_amsl_m": np.where(has_u, alt, np.nan),
            "vN_mps": np.where(has_vh, v_ned[:, 0], np.nan), "vE_mps": np.where(has_vh, v_ned[:, 1], np.nan),
            "vD_mps": np.where(has_vv, v_ned[:, 2], np.nan),
            "sigN_m": c("sigN_m"), "sigE_m": c("sigE_m"), "sigD_m": c("sigU_m"), "rho_NE": c("rho_NE"),
            "sigvN_mps": c("sigvN_mps"), "sigvE_mps": c("sigvE_mps"), "sigvD_mps": c("sigvU_mps"),
        }
    else:
        raise ValueError("meas CSV requires lat_deg (GEODETIC) or pE_m (ENU)")

    t_meas = df["t_meas_s"].to_numpy(float)
    t_rx = df["t_rx_s"].to_numpy(float) if "t_rx_s" in df.columns else np.full(n, np.nan)
    seq = df["seq"].to_numpy() if "seq" in df.columns else np.arange(n)
    out: List[Measurement] = []
    for i in range(n):
        v = {k: _num(g[k][i]) for k in _GEO_COLS}
        out.append(Measurement(
            t_meas_s=float(t_meas[i]), t_rx_s=_num(t_rx[i]), seq=int(seq[i]),
            source=meta.get("source", "csv"), clock=clock,
            **{k: (0.0 if k == "rho_NE" and x is None else x) for k, x in v.items()},
        ))
    return MeasurementStream(out, name=FsPath(path).stem)


# ============================================================================ replay stream
def arrival_time(m: Measurement) -> float:
    return m.t_meas_s if m.t_rx_s is None else m.t_rx_s


class MeasurementStream:
    """Stream of measurements ordered by arrival time (t_rx_s, falling back to t_meas_s).

    Usage in a simulation loop: `for m in stream.pop_until(t_now_s): ekf.update(m.to_enu(frame))`.
    """

    def __init__(self, measurements: List[Measurement], name: str = "") -> None:
        self.name = name
        self._m = sorted(measurements, key=arrival_time)
        self._k = 0

    def __len__(self) -> int:
        return len(self._m)

    def __iter__(self) -> Iterator[Measurement]:
        return iter(self._m)

    def reset(self) -> None:
        self._k = 0

    @property
    def exhausted(self) -> bool:
        return self._k >= len(self._m)

    @property
    def time_span_s(self) -> Tuple[float, float]:
        if not self._m:
            raise ValueError("empty stream")
        return arrival_time(self._m[0]), arrival_time(self._m[-1])

    def pop_until(self, t_now_s: float) -> List[Measurement]:
        """Return all unpopped measurements with arrival time <= t_now_s in arrival order."""
        out: List[Measurement] = []
        while self._k < len(self._m) and arrival_time(self._m[self._k]) <= t_now_s:
            out.append(self._m[self._k])
            self._k += 1
        return out

    @classmethod
    def from_link(cls, result) -> "MeasurementStream":
        return cls(list(result.measurements), name="link")

    @classmethod
    def from_csv(cls, path: Union[str, FsPath], frame: Optional[GeoFrame] = None) -> "MeasurementStream":
        return load_measurements_csv(path, frame)
