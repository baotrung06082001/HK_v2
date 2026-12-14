"""ros2_nodes/vehicle_core.py — pure-Python (no rclpy) core of vehicle_interface: converts MAVROS state <-> project ENU
and samples setpoints from PlanTable. Only vehicle_interface (this module + vehicle_interface_node.py) knows ArduPilot/MAVROS.

Conventions (docs/CONVENTIONS.md §5-6):
  * Project ENU (centered at the ISAC station Origin) differs from MAVROS local ENU (centered at the FCU EKF origin),
    so position is taken from GPS (lat, lon) + AMSL altitude rather than /mavros/local_position.
  * /mavros/global_position/global (NavSatFix) carries ELLIPSOIDAL altitude (MAVROS adds EGM96 geoid undulation);
    ArduCopter VFR_HUD.altitude is AMSL. Undulation N = h_ell - h_amsl is treated as constant within a few km:
    estimated as the median while stationary, then frozen.
  * Setpoints are sent in LOCAL_NED (SET_POSITION_TARGET_LOCAL_NED) via /mavros/setpoint_raw/local (MAVROS accepts ENU
    and converts to NED) — CONVENTIONS §6: ArduCopter 4.6 handles GLOBAL_INT via set_destination_posvel and ignores
    feedforward acceleration; only LOCAL_NED calls set_destination_posvelaccel.
    The FCU EKF origin is estimated once while stationary from paired (GPS, local pose) samples and frozen (EkfOrigin);
    project ENU setpoints map to exact (lat, lon, alt AMSL) and then to local NED via ArduPilot's flat-earth formula
    (Location::get_distance_NE), eliminating Earth-curvature mismatch between tangent planes.
    Velocity and acceleration map from project ENU -> NED at the setpoint -> ENU for MAVROS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from core.geo import GeoFrame, swap_ned_enu
from core.planner_api import PlanTable

# SET_POSITION_TARGET_* type_mask bits (MAVLink POSITION_TARGET_TYPEMASK)
IGNORE_VX, IGNORE_VY, IGNORE_VZ = 8, 16, 32
IGNORE_AFX, IGNORE_AFY, IGNORE_AFZ = 64, 128, 256
IGNORE_YAW, IGNORE_YAW_RATE = 1024, 2048
MASK_POS_VEL_ACC_YAW = IGNORE_YAW_RATE
MASK_POS_YAW = IGNORE_VX | IGNORE_VY | IGNORE_VZ | IGNORE_AFX | IGNORE_AFY | IGNORE_AFZ | IGNORE_YAW_RATE
FRAME_GLOBAL_INT = 5            # MAV_FRAME_GLOBAL_INT: AMSL altitude
FRAME_LOCAL_NED = 1             # MAV_FRAME_LOCAL_NED (MAVROS setpoint_raw/local accepts ENU and converts to NED)
AP_DEG_TO_M = 0.011131884502145034 * 1e7    # ArduPilot LOCATION_SCALING_FACTOR (m / 1e-7 deg) -> m / deg


def ap_longitude_scale(lat_deg: float) -> float:
    """ArduPilot Location::longitude_scale."""
    return max(math.cos(math.radians(lat_deg)), 0.01)


def ap_offset_ne(lat0: float, lon0: float, lat: float, lon: float) -> Tuple[float, float]:
    """ArduPilot Location::get_distance_NE (flat-earth at mid-latitude): (north, east) meters from (lat0, lon0)."""
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    return ((lat - lat0) * AP_DEG_TO_M, dlon * AP_DEG_TO_M * ap_longitude_scale(0.5 * (lat0 + lat)))


class EkfOrigin:
    """FCU local origin (EKF origin) inferred from paired (lat, lon, alt AMSL) GPS and local ENU samples while
    stationary (same EKF estimate -> constant offset); takes median of n_needed consistent samples and freezes."""

    def __init__(self, n_needed: int = 20, max_spread_m: float = 0.3) -> None:
        self.n_needed, self.max_spread_m = n_needed, max_spread_m
        self._samples: List[Tuple[float, float, float]] = []
        self.value: Optional[Tuple[float, float, float]] = None     # (lat0, lon0, alt0_amsl)

    def add(self, lat: float, lon: float, alt_amsl: float, p_local_enu) -> None:
        if self.value is not None:
            return
        e, n, u = (float(x) for x in p_local_enu)
        if not all(math.isfinite(x) for x in (lat, lon, alt_amsl, e, n, u)):
            return
        lat0 = lat - n / AP_DEG_TO_M
        lon0 = lon - e / (AP_DEG_TO_M * ap_longitude_scale(0.5 * (lat + lat0)))
        self._samples.append((lat0, lon0, alt_amsl - u))
        if len(self._samples) >= self.n_needed:
            s = np.array(self._samples[-self.n_needed:])
            spread_m = max(float(np.ptp(s[:, 0])) * AP_DEG_TO_M,
                           float(np.ptp(s[:, 1])) * AP_DEG_TO_M * ap_longitude_scale(float(s[0, 0])),
                           float(np.ptp(s[:, 2])))
            if spread_m <= self.max_spread_m:
                self.value = tuple(float(x) for x in np.median(s, axis=0))

    @property
    def ready(self) -> bool:
        return self.value is not None

    def local_enu(self, lat: float, lon: float, alt_amsl: float) -> np.ndarray:
        """Convert (lat, lon, alt AMSL) -> FCU local ENU position (matching ArduPilot flat-earth)."""
        if self.value is None:
            raise RuntimeError("EKF origin not yet known (drone must remain stationary for a few seconds)")
        lat0, lon0, alt0 = self.value
        n, e = ap_offset_ne(lat0, lon0, lat, lon)
        return np.array([e, n, alt_amsl - alt0])


class GeoidOffset:
    """Estimate geoid undulation N = h_ellipsoid - h_AMSL from paired samples; freezes median after n_needed samples."""

    def __init__(self, n_needed: int = 20, max_spread_m: float = 0.5) -> None:
        self.n_needed, self.max_spread_m = n_needed, max_spread_m
        self._samples: List[float] = []
        self.value: Optional[float] = None

    def add(self, h_ell_m: float, h_amsl_m: float) -> None:
        if self.value is not None or not (math.isfinite(h_ell_m) and math.isfinite(h_amsl_m)):
            return
        self._samples.append(h_ell_m - h_amsl_m)
        if len(self._samples) >= self.n_needed:
            s = np.array(self._samples[-self.n_needed:])
            if float(np.ptp(s)) <= self.max_spread_m:      # drone stationary, both sources consistent
                self.value = float(np.median(s))

    @property
    def ready(self) -> bool:
        return self.value is not None


@dataclass
class Setpoint:
    lat_deg: float
    lon_deg: float
    alt_amsl_m: float
    vel_enu_local: np.ndarray     # local ENU at drone (for MAVROS), m/s
    acc_enu_local: np.ndarray
    yaw_enu_rad: float
    type_mask: int
    p_enu: np.ndarray             # project ENU for logging/debugging
    p_local_enu: Optional[np.ndarray] = None   # FCU local ENU (relative to EKF origin) for setpoint_raw/local


class VehicleCore:
    def __init__(self, frame: GeoFrame, hold_enu: Tuple[float, float, float], stale_after_s: float = 0.5) -> None:
        self.frame = frame
        self.hold_enu = np.array(hold_enu, float)
        self.stale_after_s = stale_after_s
        self.geoid = GeoidOffset()
        self.ekf_origin = EkfOrigin()
        self.plan: Optional[PlanTable] = None

    def raise_hold_above(self, ground_u: float, min_climb_m: float = 3.0, climb_m: float = 5.0) -> bool:
        """If the drone starts on an elevated surface (e.g. rooftop), ensure hold_enu[2] >= ground_u + min_climb_m,
        otherwise raise it to ground_u + climb_m. Returns True if raised."""
        if self.hold_enu[2] >= ground_u + min_climb_m:
            return False
        self.hold_enu[2] = ground_u + climb_m
        return True

    # ---- drone state -> project ENU
    def position_enu(self, lat_deg: float, lon_deg: float, h_ell_m: float) -> np.ndarray:
        if not self.geoid.ready:
            raise RuntimeError("geoid undulation not yet known (drone must remain stationary for a few seconds)")
        e, n, u = self.frame.geodetic_to_enu(lat_deg, lon_deg, h_ell_m - self.geoid.value)
        return np.array([float(e), float(n), float(u)])

    def velocity_enu(self, v_enu_local: np.ndarray, lat_deg: float, lon_deg: float) -> np.ndarray:
        """Local ENU at drone (MAVROS) -> project ENU at Origin (accounts for meridian convergence, ~1e-4 rad over a few km)."""
        v_ned = swap_ned_enu(np.asarray(v_enu_local, float))
        return np.asarray(self.frame.vel_ned_to_enu(v_ned, lat_deg, lon_deg), float).reshape(3)

    @staticmethod
    def dead_reckon(p_fix: np.ndarray, t_fix: float, v_enu: np.ndarray, t_now: float, max_dt_s: float = 2.0) -> np.ndarray:
        """Extrapolate position at t_now from GPS fix at t_fix + velocity (clamped to max_dt_s) so delayed or paused
        GPS updates do not make the published 20 Hz state appear stationary."""
        dt = min(max(float(t_now) - float(t_fix), 0.0), max_dt_s)
        return np.asarray(p_fix, float) + np.asarray(v_enu, float) * dt

    # ---- setpoints
    def _make(self, p: np.ndarray, v: np.ndarray, a: np.ndarray, yaw: float, mask: int) -> Setpoint:
        lat, lon, alt = self.frame.enu_to_geodetic(p)
        lat, lon, alt = float(lat), float(lon), float(alt)
        vl = swap_ned_enu(np.asarray(self.frame.vel_enu_to_ned(v, lat, lon), float).reshape(3))
        al = swap_ned_enu(np.asarray(self.frame.vel_enu_to_ned(a, lat, lon), float).reshape(3))
        pl = self.ekf_origin.local_enu(lat, lon, alt) if self.ekf_origin.ready else None
        return Setpoint(lat, lon, alt, vl, al, float(yaw), mask, np.asarray(p, float), pl)

    def hold_setpoint(self, yaw_enu_rad: float = math.pi / 2) -> Setpoint:
        return self._make(self.hold_enu, np.zeros(3), np.zeros(3), yaw_enu_rad, MASK_POS_YAW)

    def set_plan(self, plan: PlanTable) -> None:
        self.plan = plan

    def setpoint_at(self, t: float, fallback_yaw: float = math.pi / 2) -> Setpoint:
        """Sample (p, v, a, yaw) at t when a plan is active. Past plan end + stale_after_s: hold terminal point
        (position-only). Without a plan: hold at hold_enu."""
        if self.plan is None:
            return self.hold_setpoint(fallback_yaw)
        pl = self.plan
        if t > pl.t_s[-1] + self.stale_after_s:
            return self._make(pl.p_enu[-1], np.zeros(3), np.zeros(3), float(pl.yaw_rad[-1]), MASK_POS_YAW)
        p, v, yaw = pl.at(t)
        return self._make(p, v, pl.acc_at(t), yaw, MASK_POS_VEL_ACC_YAW)
