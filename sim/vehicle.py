from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from core.geo import wrap_pi


# ============================================================================ parameters
@dataclass(frozen=True)
class VehicleParams:
    """Physical vehicle limits (accel and brake magnitudes > 0)."""

    wheelbase_m: float = 2.7
    max_steer_rad: float = 0.55            # ~31.5 deg; minimum turn radius = L / tan(delta_max)
    max_steer_rate_rad_s: float = 0.6
    max_accel_mps2: float = 3.0
    max_brake_mps2: float = 6.0
    max_speed_mps: float = 45.0
    max_lat_accel_mps2: float = 4.0        # Used by the speed planner to cap cornering speed

    def __post_init__(self) -> None:
        for name in (
            "wheelbase_m", "max_steer_rad", "max_steer_rate_rad_s",
            "max_accel_mps2", "max_brake_mps2", "max_speed_mps", "max_lat_accel_mps2",
        ):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        if self.max_steer_rad >= math.pi / 2:
            raise ValueError("max_steer_rad must be < pi/2")

    @property
    def min_radius_m(self) -> float:
        return self.wheelbase_m / math.tan(self.max_steer_rad)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "VehicleParams":
        d = dict(d or {})
        if "max_steer_deg" in d:                       # Allow degree inputs in config dicts
            d["max_steer_rad"] = math.radians(float(d.pop("max_steer_deg")))
        if "max_steer_rate_deg_s" in d:
            d["max_steer_rate_rad_s"] = math.radians(float(d.pop("max_steer_rate_deg_s")))
        return cls(**d)


# ============================================================================ kinematics
class BicycleModel:
    """RK4 kinematic bicycle integrator for state [x, y, psi, v, delta] with inputs (a_cmd, delta_cmd)."""

    def __init__(self, params: VehicleParams) -> None:
        self.p = params

    def _f(self, s4: np.ndarray, a: float, delta: float) -> np.ndarray:
        psi, v = s4[2], s4[3]
        return np.array([
            v * math.cos(psi), v * math.sin(psi),
            v * math.tan(delta) / self.p.wheelbase_m, a,
        ])

    def step(self, s: np.ndarray, a_cmd: float, delta_cmd: float, dt: float) -> Tuple[np.ndarray, float]:
        """Advance one step dt, returning (next_state, applied_accel) within steer, rate, accel, and speed limits."""
        p = self.p
        d_old = s[4]
        d_new = d_old + float(np.clip(delta_cmd - d_old, -p.max_steer_rate_rad_s * dt, p.max_steer_rate_rad_s * dt))
        d_new = float(np.clip(d_new, -p.max_steer_rad, p.max_steer_rad))
        d_mid = 0.5 * (d_old + d_new)

        v = s[3]
        a = float(np.clip(a_cmd, -p.max_brake_mps2, p.max_accel_mps2))
        if v + a * dt < 0.0:                           # No reversing: clamp braking to stop cleanly at v = 0
            a = -v / dt
        elif v + a * dt > p.max_speed_mps:
            a = (p.max_speed_mps - v) / dt

        y = s[:4]
        k1 = self._f(y, a, d_mid)
        k2 = self._f(y + 0.5 * dt * k1, a, d_mid)
        k3 = self._f(y + 0.5 * dt * k2, a, d_mid)
        k4 = self._f(y + dt * k3, a, d_mid)
        y_new = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        y_new[2] = float(wrap_pi(y_new[2]))
        y_new[3] = max(y_new[3], 0.0)
        return np.concatenate([y_new, [d_new]]), a


# ============================================================================ ground truth
TRUTH_COLUMNS: Tuple[str, ...] = (
    "t_s", "pE_m", "pN_m", "pU_m", "vE_mps", "vN_mps", "vU_mps",
    "speed_mps", "psi_rad", "omega_rad_s", "a_long_mps2", "a_lat_mps2", "delta_rad",
)


@dataclass
class TruthTrajectory:
    """High-rate ENU ground-truth trajectory around Origin (default 50 Hz, SIM clock)."""

    t_s: np.ndarray
    pE_m: np.ndarray
    pN_m: np.ndarray
    pU_m: np.ndarray
    vE_mps: np.ndarray
    vN_mps: np.ndarray
    vU_mps: np.ndarray
    speed_mps: np.ndarray
    psi_rad: np.ndarray
    omega_rad_s: np.ndarray
    a_long_mps2: np.ndarray
    a_lat_mps2: np.ndarray
    delta_rad: np.ndarray
    clock: str = "SIM"
    meta: Optional[Dict] = None

    def __post_init__(self) -> None:
        n = None
        for name in TRUTH_COLUMNS:
            a = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if a.ndim != 1:
                raise ValueError(f"column {name} must be 1-D")
            if n is None:
                n = a.shape[0]
            elif a.shape[0] != n:
                raise ValueError(f"column {name} has length {a.shape[0]} != {n}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"column {name} contains non-finite values")
            setattr(self, name, a)
        if n is None or n < 2:
            raise ValueError("TruthTrajectory requires at least 2 samples")
        if not np.all(np.diff(self.t_s) > 0.0):
            raise ValueError("t_s must be strictly increasing")
        self._psi_unwrapped = np.unwrap(self.psi_rad)
        self.meta = dict(self.meta or {})

    def __len__(self) -> int:
        return self.t_s.shape[0]

    @property
    def t0_s(self) -> float:
        return float(self.t_s[0])

    @property
    def t1_s(self) -> float:
        return float(self.t_s[-1])

    @property
    def dt_s(self) -> float:
        return float(np.median(np.diff(self.t_s)))

    # ---- interpolation at arbitrary times (cubic Hermite for position using velocity)
    def at(self, t: np.ndarray) -> Dict[str, np.ndarray]:
        """Interpolate state at 1-D timestamps t within [t0, t1], returning a dict of arrays."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        tol = 1e-9
        if t.size and (t.min() < self.t0_s - tol or t.max() > self.t1_s + tol):
            raise ValueError(f"t out of range [{self.t0_s}, {self.t1_s}]")
        t = np.clip(t, self.t0_s, self.t1_s)
        i = np.clip(np.searchsorted(self.t_s, t, side="right") - 1, 0, len(self) - 2)
        h = self.t_s[i + 1] - self.t_s[i]
        u = (t - self.t_s[i]) / h
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2

        def herm(p: np.ndarray, v: np.ndarray) -> np.ndarray:
            return h00 * p[i] + h10 * h * v[i] + h01 * p[i + 1] + h11 * h * v[i + 1]

        def lin(x: np.ndarray) -> np.ndarray:
            return (1.0 - u) * x[i] + u * x[i + 1]

        return {
            "pE_m": herm(self.pE_m, self.vE_mps),
            "pN_m": herm(self.pN_m, self.vN_mps),
            "pU_m": herm(self.pU_m, self.vU_mps),
            "vE_mps": lin(self.vE_mps),
            "vN_mps": lin(self.vN_mps),
            "vU_mps": lin(self.vU_mps),
            "speed_mps": lin(self.speed_mps),
            "psi_rad": wrap_pi(lin(self._psi_unwrapped)),
            "omega_rad_s": lin(self.omega_rad_s),
        }

    # ---- pandas
    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame({c: getattr(self, c) for c in TRUTH_COLUMNS}, columns=list(TRUTH_COLUMNS))

    @classmethod
    def from_dataframe(cls, df, clock: str = "SIM", meta: Optional[Dict] = None) -> "TruthTrajectory":
        missing = [c for c in TRUTH_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"missing ground truth columns: {missing}")
        return cls(**{c: df[c].to_numpy() for c in TRUTH_COLUMNS}, clock=clock, meta=meta)
