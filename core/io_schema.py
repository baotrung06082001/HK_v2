from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

from .geo import GeoFrame

SCHEMA_VERSION = 1
SCHEMA_TAG = f"drone_chase.prediction/{SCHEMA_VERSION}"
ALT_DATUM = "AMSL"
VEL_FRAME = "NED"

N_ROWS = 120
DT_S = 0.5
HORIZON_S = N_ROWS * DT_S  # 60 s

COLUMNS: Tuple[str, ...] = (
    "t_s",
    "lat_deg", "lon_deg", "alt_amsl_m",
    "vN_mps", "vE_mps", "vD_mps",
    "sigN_m", "sigE_m", "sigD_m",
    "sigvN_mps", "sigvE_mps", "sigvD_mps",
)
_SIGMA_COLUMNS = COLUMNS[7:]


def _check_finite(name: str, x: Optional[float]) -> None:
    if x is not None and not math.isfinite(x):
        raise ValueError(f"{name} must be finite or None, got {x!r}")


@dataclass(frozen=True)
class Measurement:
    """Single ISAC target measurement with optional partial components (None when absent).

    Paired fields must both be present or both None: (lat, lon), (vN, vE), (sigN, sigE), (sigvN, sigvE).
    Altitude `alt_amsl_m` and `vD_mps` may appear independently.
    Sigmas are 1-sigma along NED axes; `rho_NE` is the N-E position error correlation coefficient.
    """

    t_meas_s: float                        # Measurement validity timestamp (not receipt time)
    t_rx_s: Optional[float] = None         # Receipt timestamp on the drone (delay = t_rx - t_meas)
    lat_deg: Optional[float] = None
    lon_deg: Optional[float] = None
    alt_amsl_m: Optional[float] = None
    vN_mps: Optional[float] = None
    vE_mps: Optional[float] = None
    vD_mps: Optional[float] = None
    sigN_m: Optional[float] = None
    sigE_m: Optional[float] = None
    sigD_m: Optional[float] = None
    rho_NE: float = 0.0
    sigvN_mps: Optional[float] = None
    sigvE_mps: Optional[float] = None
    sigvD_mps: Optional[float] = None
    seq: Optional[int] = None
    source: str = "isac"
    clock: str = "GPST"

    def __post_init__(self) -> None:
        if not math.isfinite(self.t_meas_s):
            raise ValueError("t_meas_s must be finite")
        for name in (
            "t_rx_s", "lat_deg", "lon_deg", "alt_amsl_m", "vN_mps", "vE_mps", "vD_mps",
            "sigN_m", "sigE_m", "sigD_m", "sigvN_mps", "sigvE_mps", "sigvD_mps",
        ):
            _check_finite(name, getattr(self, name))
        for a, b in (
            ("lat_deg", "lon_deg"), ("vN_mps", "vE_mps"),
            ("sigN_m", "sigE_m"), ("sigvN_mps", "sigvE_mps"),
        ):
            if (getattr(self, a) is None) != (getattr(self, b) is None):
                raise ValueError(f"{a} and {b} must be provided together (both set or both None)")
        if self.lat_deg is not None and not (-90.0 <= self.lat_deg <= 90.0):
            raise ValueError(f"lat_deg out of [-90, 90]: {self.lat_deg}")
        if self.lon_deg is not None and not (-180.0 <= self.lon_deg <= 180.0):
            raise ValueError(f"lon_deg out of [-180, 180]: {self.lon_deg}")
        for name in ("sigN_m", "sigE_m", "sigD_m", "sigvN_mps", "sigvE_mps", "sigvD_mps"):
            s = getattr(self, name)
            if s is not None and not s > 0.0:
                raise ValueError(f"{name} must be > 0, got {s}")
        if not (-1.0 < self.rho_NE < 1.0):
            raise ValueError(f"rho_NE must be in (-1, 1), got {self.rho_NE}")

    @property
    def has_pos_h(self) -> bool:
        return self.lat_deg is not None

    @property
    def has_alt(self) -> bool:
        return self.alt_amsl_m is not None

    @property
    def has_vel_h(self) -> bool:
        return self.vN_mps is not None

    @property
    def has_vel_v(self) -> bool:
        return self.vD_mps is not None

    @property
    def is_empty(self) -> bool:
        return not (self.has_pos_h or self.has_alt or self.has_vel_h or self.has_vel_v)

    @property
    def delay_s(self) -> Optional[float]:
        return None if self.t_rx_s is None else self.t_rx_s - self.t_meas_s

    def to_enu(self, frame: GeoFrame) -> "MeasurementENU":
        """Convert to local ENU around `frame`'s origin, keeping absent components as None.

        When altitude is missing alongside (lat, lon), uses the origin altitude to compute (E, N).
        """
        o = frame.origin
        pos_en = up = R_pos_en = None
        if self.has_pos_h:
            alt = self.alt_amsl_m if self.has_alt else o.alt_m
            e, n, u = frame.geodetic_to_enu(self.lat_deg, self.lon_deg, alt)
            pos_en = np.array([e, n])
            if self.has_alt:
                up = float(u)
        elif self.has_alt:
            up = float(self.alt_amsl_m - o.alt_m)  # Exact along the vertical through the origin
        if self.sigN_m is not None:
            cov_en = self.rho_NE * self.sigE_m * self.sigN_m
            R_pos_en = np.array([[self.sigE_m ** 2, cov_en], [cov_en, self.sigN_m ** 2]])

        vel_en = vel_up = R_vel_en = None
        if self.has_vel_h:
            vD = self.vD_mps if self.has_vel_v else 0.0
            lat = self.lat_deg if self.has_pos_h else None
            lon = self.lon_deg if self.has_pos_h else None
            v_enu = frame.vel_ned_to_enu([self.vN_mps, self.vE_mps, vD], lat, lon)
            vel_en = np.array(v_enu[:2])
            if self.has_vel_v:
                vel_up = float(v_enu[2])
        elif self.has_vel_v:
            vel_up = float(-self.vD_mps)
        if self.sigvN_mps is not None:
            R_vel_en = np.diag([self.sigvE_mps ** 2, self.sigvN_mps ** 2])

        return MeasurementENU(
            t_meas_s=self.t_meas_s, t_rx_s=self.t_rx_s,
            pos_en=pos_en, up=up, R_pos_en=R_pos_en, sigma_up=self.sigD_m,
            vel_en=vel_en, vel_up=vel_up, R_vel_en=R_vel_en, sigma_vel_up=self.sigvD_mps,
            seq=self.seq, source=self.source, clock=self.clock,
        )


@dataclass(frozen=True, eq=False)
class MeasurementENU:
    """Measurement converted to internal ENU [m, m/s] with (E, N) ordering; absent fields are None."""

    t_meas_s: float
    t_rx_s: Optional[float]
    pos_en: Optional[np.ndarray]        # (2,) [E, N]
    up: Optional[float]                 # U relative to origin
    R_pos_en: Optional[np.ndarray]      # (2, 2) covariance in (E, N); None if sigma absent
    sigma_up: Optional[float]
    vel_en: Optional[np.ndarray]        # (2,) [vE, vN]
    vel_up: Optional[float]
    R_vel_en: Optional[np.ndarray]      # (2, 2) covariance in (E, N)
    sigma_vel_up: Optional[float]
    seq: Optional[int] = None
    source: str = "isac"
    clock: str = "GPST"


@dataclass
class PredictionTable:
    """Geodetic/NED prediction table (default 120 rows at 0.5 s step up to +60 s).

    Velocities and 1-sigma uncertainties are in NED. Row k corresponds to t_ref + 0.5 * k (k = 1..120).
    """

    t_s: np.ndarray
    lat_deg: np.ndarray
    lon_deg: np.ndarray
    alt_amsl_m: np.ndarray
    vN_mps: np.ndarray
    vE_mps: np.ndarray
    vD_mps: np.ndarray
    sigN_m: np.ndarray
    sigE_m: np.ndarray
    sigD_m: np.ndarray
    sigvN_mps: np.ndarray
    sigvE_mps: np.ndarray
    sigvD_mps: np.ndarray
    t_ref_s: Optional[float] = None     # EKF reference timestamp used to generate the table
    clock: str = "GPST"
    model: str = ""                     # Motion model name, e.g. "CTRV"

    def __post_init__(self) -> None:
        n: Optional[int] = None
        for name in COLUMNS:
            a = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if a.ndim != 1:
                raise ValueError(f"column {name} must be 1-D, got shape {a.shape}")
            if n is None:
                n = a.shape[0]
            elif a.shape[0] != n:
                raise ValueError(f"column {name} has length {a.shape[0]} != {n}")
            if not np.all(np.isfinite(a)):
                raise ValueError(f"column {name} contains non-finite values")
            setattr(self, name, a)
        if n == 0:
            raise ValueError("empty table")
        if n > 1 and not np.all(np.diff(self.t_s) > 0.0):
            raise ValueError("t_s must be strictly increasing")
        for name in _SIGMA_COLUMNS:
            if np.any(getattr(self, name) < 0.0):
                raise ValueError(f"column {name} must be >= 0")

    def __len__(self) -> int:
        return self.t_s.shape[0]

    @staticmethod
    def time_grid(t_ref_s: float, n: int = N_ROWS, dt_s: float = DT_S) -> np.ndarray:
        """Return t_ref + dt * k for k = 1..n (excluding k = 0)."""
        return t_ref_s + dt_s * np.arange(1, n + 1)

    @classmethod
    def from_enu(
        cls,
        t_s: np.ndarray,
        p_enu: np.ndarray,
        v_enu: np.ndarray,
        sigma_p_enu: np.ndarray,
        sigma_v_enu: np.ndarray,
        frame: GeoFrame,
        t_ref_s: Optional[float] = None,
        clock: str = "GPST",
        model: str = "",
    ) -> "PredictionTable":
        """Build from ENU arrays of shape (N, 3) ordered [E, N, U]; swaps marginal sigmas (E, N, U) -> (N, E, D)."""
        p_enu = np.asarray(p_enu, dtype=float)
        v_enu = np.asarray(v_enu, dtype=float)
        sp = np.asarray(sigma_p_enu, dtype=float)
        sv = np.asarray(sigma_v_enu, dtype=float)
        lat, lon, alt = frame.enu_to_geodetic(p_enu)
        v_ned = frame.vel_enu_to_ned(v_enu, lat, lon)
        return cls(
            t_s=t_s, lat_deg=lat, lon_deg=lon, alt_amsl_m=alt,
            vN_mps=v_ned[:, 0], vE_mps=v_ned[:, 1], vD_mps=v_ned[:, 2],
            sigN_m=sp[:, 1], sigE_m=sp[:, 0], sigD_m=sp[:, 2],
            sigvN_mps=sv[:, 1], sigvE_mps=sv[:, 0], sigvD_mps=sv[:, 2],
            t_ref_s=t_ref_s, clock=clock, model=model,
        )

    def to_enu(self, frame: GeoFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert to (p_enu, v_enu, sigma_p_enu, sigma_v_enu), each shape (N, 3) ordered [E, N, U]."""
        p_enu = frame.geodetic_to_enu(self.lat_deg, self.lon_deg, self.alt_amsl_m)
        v_ned = np.stack([self.vN_mps, self.vE_mps, self.vD_mps], axis=-1)
        v_enu = frame.vel_ned_to_enu(v_ned, self.lat_deg, self.lon_deg)
        sp = np.stack([self.sigE_m, self.sigN_m, self.sigD_m], axis=-1)
        sv = np.stack([self.sigvE_mps, self.sigvN_mps, self.sigvD_mps], axis=-1)
        return p_enu, v_enu, sp, sv

    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame({name: getattr(self, name) for name in COLUMNS}, columns=list(COLUMNS))

    @classmethod
    def from_dataframe(cls, df, t_ref_s: Optional[float] = None, clock: str = "GPST", model: str = ""):
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}")
        return cls(**{c: df[c].to_numpy() for c in COLUMNS}, t_ref_s=t_ref_s, clock=clock, model=model)

    def to_csv(self, path: Union[str, Path]) -> None:
        t_ref = "" if self.t_ref_s is None else repr(float(self.t_ref_s))
        header = (
            f"# schema={SCHEMA_TAG}\n# clock={self.clock}\n# t_ref_s={t_ref}\n"
            f"# alt_datum={ALT_DATUM}\n# vel_frame={VEL_FRAME}\n# model={self.model}\n"
        )
        # Use repr(float) for exact shortest round-trip formatting independent of pandas
        cols = [getattr(self, c) for c in COLUMNS]
        with Path(path).open("w", encoding="utf-8", newline="") as f:
            f.write(header)
            f.write(",".join(COLUMNS) + "\n")
            for i in range(len(self)):
                f.write(",".join(repr(float(c[i])) for c in cols) + "\n")

    @classmethod
    def from_csv(cls, path: Union[str, Path]) -> "PredictionTable":
        meta: Dict[str, str] = {}
        n_comment = 0
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if not line.startswith("#"):
                    names = tuple(line.strip().split(","))
                    break
                n_comment += 1
                k, _, v = line[1:].strip().partition("=")
                meta[k.strip()] = v.strip()
            else:
                raise ValueError("CSV file has no header row")
        schema = meta.get("schema", "")
        if not schema.startswith("drone_chase.prediction/"):
            raise ValueError("missing or invalid header '# schema=drone_chase.prediction/<n>'")
        if int(schema.rsplit("/", 1)[1]) != SCHEMA_VERSION:
            raise ValueError(f"schema {schema} does not match version {SCHEMA_VERSION}")
        if names != COLUMNS:
            raise ValueError(f"column names or order mismatch: {names}")
        # np.loadtxt parses with Python float(), matching repr(float) round-trip precision
        data = np.loadtxt(path, delimiter=",", skiprows=n_comment + 1, ndmin=2)
        t_ref = float(meta["t_ref_s"]) if meta.get("t_ref_s") else None
        return cls(
            **{c: data[:, i] for i, c in enumerate(COLUMNS)},
            t_ref_s=t_ref, clock=meta.get("clock", "GPST"), model=meta.get("model", ""),
        )
