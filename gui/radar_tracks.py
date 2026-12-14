"""gui/radar_tracks.py -- tactical track, target-queue, and CPA/TCPA extraction from FrameSnapshot.

Pure-Python data layer (no Qt/matplotlib): converts ENU state snapshots into NTDS-classified tracks
with metric units (range and CPA in metres, speed in km/h, bearings/courses in degrees clockwise from North).
Birds are intentionally omitted because their radar cross-section (RCS) is below radar detection threshold.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .snapshot import FrameSnapshot, infer_target_category, mission_state

PROTECTED_ZONE_RADIUS_M = 300.0
RADAR_TRACK_TIMEOUT_S = 2.5     # drop radar track if no fresh ISAC scan arrives within this window
RADAR_IMPACT_TIMEOUT_S = 0.8    # faster drop once impact occurred and falling returns stop (ground contact)


def bearing_deg(dx_e: float, dy_n: float) -> float:
    """Azimuth bearing in [0, 360) deg clockwise from North (+N = 0, +E = 90)."""
    return math.degrees(math.atan2(dx_e, dy_n)) % 360.0


def cpa_tcpa(rel_en: np.ndarray, vel_en: Optional[np.ndarray]) -> Tuple[float, float]:
    """Horizontal Closest Point of Approach (m) and Time to CPA (s >= 0) relative to Base."""
    r = np.asarray(rel_en, float)[:2]
    r_now = float(np.hypot(r[0], r[1]))
    if vel_en is None or not np.all(np.isfinite(vel_en[:2])):
        return r_now, 0.0
    v = np.asarray(vel_en, float)[:2]
    v2 = float(v[0] * v[0] + v[1] * v[1])
    if v2 < 1e-4:
        return r_now, 0.0
    t_cpa = -float(r[0] * v[0] + r[1] * v[1]) / v2
    if t_cpa <= 0.0:
        return r_now, 0.0
    p_cpa = r + t_cpa * v
    return float(np.hypot(p_cpa[0], p_cpa[1])), t_cpa


def format_mmss(seconds: float) -> str:
    """Format non-negative duration in seconds as MM:SS, or '--:--' if unavailable."""
    if not math.isfinite(seconds) or seconds < 0.0:
        return "--:--"
    total = int(round(seconds))
    mins = min(total // 60, 99)
    secs = total % 60
    return f"{mins:02d}:{secs:02d}"


def format_latlon_dm(lat_deg: float, lon_deg: float) -> str:
    """Format geodetic lat/lon in naval degrees + decimal minutes: 36° 38.2320'N 127° 29.3820'E."""
    def _one(val: float, pos: str, neg: str, w: int) -> str:
        hemi = pos if val >= 0.0 else neg
        a = abs(val)
        d = int(math.floor(a))
        m = (a - d) * 60.0
        return f"{d:0{w}d}\u00b0 {m:07.4f}'{hemi}"
    return f"{_one(lat_deg, 'N', 'S', 2)} {_one(lon_deg, 'E', 'W', 3)}"


@dataclass
class RadarTrack:
    track_id: str                           # e.g., "0001", "KSISR-1"
    label: str                              # short radar label ("0001", "KSISR 1")
    category: str                           # "AIR" | "SRF" | "KSISR"
    affiliation: str                        # "HOSTILE" | "UNKNOWN" | "FRIENDLY"
    pos_enu: np.ndarray                     # (3,) [E, N, U] in metres
    vel_enu: Optional[np.ndarray]           # (3,) [vE, vN, vU] in m/s
    bearing_deg: float                      # 0..360 deg from Base
    range_m: float                          # horizontal distance from Base [m]
    course_deg: float                       # heading 0..360 deg (NaN if stationary)
    speed_kmh: float                        # speed [km/h]
    cpa_m: float                            # closest point of approach to Base [m]
    tcpa_s: float                           # time to CPA [s]
    is_target: bool = False
    is_ksisr: bool = False
    ksisr_index: Optional[int] = None
    trail_enu: Optional[np.ndarray] = None  # (N, 3)


@dataclass
class TargetQueueEntry:
    track_id: str                           # e.g., "0001"
    wpn: str                                # e.g., "KSISR 1"
    ksisr_index: int                        # 1-based interceptor index
    qty: int                                # 1
    eta_s: float                            # estimated time remaining to follow/intercept point [s]
    status: str                             # "RDY" | "FLY" | "LCK" | "HVR"
    target_speed_kmh: float                 # target speed [km/h]
    target_range_m: float                   # Radar/Base -> Target horizontal range [m]
    ksisr_flight_s: float                   # KSISR flight time since launch [s]
    ksisr_speed_kmh: float                  # KSISR speed [km/h]
    ksisr_range_m: float                    # KSISR -> Target horizontal range [m]


def _speed_3d_kmh(vel: Optional[np.ndarray]) -> float:
    if vel is None or not np.all(np.isfinite(vel[:2])):
        return math.nan
    v = np.asarray(vel, float)
    sp = float(np.linalg.norm(v if len(v) >= 3 and math.isfinite(v[2]) else v[:2]))
    return 3.6 * sp


def _course_from_vel(vel: Optional[np.ndarray], yaw_enu: float = math.nan) -> float:
    if vel is not None and np.all(np.isfinite(vel[:2])) and math.hypot(vel[0], vel[1]) > 0.4:
        return bearing_deg(float(vel[0]), float(vel[1]))
    if math.isfinite(yaw_enu):
        # ENU yaw: 0 = East, +pi/2 = North -> compass bearing = 90 - deg(yaw)
        return (90.0 - math.degrees(yaw_enu)) % 360.0
    return math.nan


def _estimate_eta_s(snap: FrameSnapshot) -> float:
    """Remaining ETA [s] from current time to planned arrival at the follow/intercept point."""
    if snap.phase == "hover":
        return 0.0
    if math.isfinite(snap.t_arrive_pred_s):
        return 0.0
    if snap.plan is not None and len(snap.plan.t_s) >= 2:
        # Look for first index entering follow phase, else end of plan
        phases = snap.plan.phase
        idx = int(np.argmax(phases != 0)) if np.any(phases != 0) else len(snap.plan.t_s) - 1
        t_arr = float(snap.plan.t_s[idx])
        return max(t_arr - snap.t_now_s, 0.0)
    return math.nan


def extract_tactical_state(snap: FrameSnapshot) -> Tuple[List[RadarTrack], List[TargetQueueEntry]]:
    """Build NTDS radar tracks and target-queue entries from a FrameSnapshot."""
    base = np.asarray(snap.base_enu, float) if snap.base_enu is not None else np.zeros(3)
    tracks: List[RadarTrack] = []
    queue: List[TargetQueueEntry] = []

    # ---- Primary radar target (track 0001)
    # Use LIVE radar-scanned detections (not EKF predictions) so the radar reflects actual sensed presence:
    # if the target crashes or leaves radar coverage and scans stop arriving, the track drops cleanly.
    tgt_pos = None
    tgt_vel = None
    tgt_trail = None
    used_est = False
    timeout_s = RADAR_IMPACT_TIMEOUT_S if snap.target_impacted else RADAR_TRACK_TIMEOUT_S
    has_radar_time = math.isfinite(snap.radar_t_s)
    radar_stale = has_radar_time and (snap.t_now_s - snap.radar_t_s) > timeout_s
    if snap.radar_pos is not None and np.all(np.isfinite(snap.radar_pos[:2])):
        if not radar_stale and not snap.mission_accomplished and not (snap.target_impacted and snap.finished):
            tgt_pos = np.asarray(snap.radar_pos, float)
            tgt_vel = None if snap.radar_vel is None else np.asarray(snap.radar_vel, float)
            tgt_trail = snap.radar_path if snap.radar_path.size else snap.meas_xy
    elif not has_radar_time and not snap.target_impacted and not snap.mission_accomplished:
        if snap.meas_pos is not None and np.all(np.isfinite(snap.meas_pos[:2])):
            tgt_pos = np.asarray(snap.meas_pos, float)
            tgt_vel = None if snap.meas_vel is None else np.asarray(snap.meas_vel, float)
            tgt_trail = snap.meas_xy if snap.meas_xy.size else None
        elif not snap.has_truth and snap.est_pos is not None and np.all(np.isfinite(snap.est_pos[:2])):
            # Fallback only for synthetic/minimal snapshots without a live radar stream or truth source
            tgt_pos = np.asarray(snap.est_pos, float)
            tgt_vel = None if snap.est_vel is None else np.asarray(snap.est_vel, float)
            tgt_trail = snap.track_path if snap.track_path.size else None
            used_est = True

    # Ignore bird-only datasets if source explicitly indicates bird and no radar detection
    # (in real/Gazebo live scenarios, live birds are never published as radar tracks).
    tgt_range_m = math.nan
    tgt_speed_kmh = math.nan
    if tgt_pos is not None:
        rel = tgt_pos[:2] - base[:2]
        tgt_range_m = float(np.hypot(rel[0], rel[1]))
        tgt_brg = bearing_deg(float(rel[0]), float(rel[1]))
        tgt_crs = _course_from_vel(tgt_vel, snap.est_psi if used_est else math.nan)
        tgt_speed_kmh = _speed_3d_kmh(tgt_vel)
        cpa_m, tcpa_s = cpa_tcpa(rel, tgt_vel)
        cat = infer_target_category(snap.source_name, tgt_pos, snap.target_category)
        # Confirmed hostile once EKF is tracking or KSISR engaged; unknown while acquiring
        aff = "HOSTILE" if (snap.tracking or snap.phase != "tracking") else "UNKNOWN"
        pos3 = np.array([tgt_pos[0], tgt_pos[1], tgt_pos[2] if len(tgt_pos) > 2 and math.isfinite(tgt_pos[2]) else 0.0])
        tracks.append(RadarTrack(
            track_id="0001", label="0001", category=cat, affiliation=aff,
            pos_enu=pos3, vel_enu=tgt_vel, bearing_deg=tgt_brg, range_m=tgt_range_m,
            course_deg=tgt_crs, speed_kmh=tgt_speed_kmh, cpa_m=cpa_m, tcpa_s=tcpa_s,
            is_target=True, trail_enu=tgt_trail,
        ))

    # ---- Assigned interceptor KSISR 1 (dropped immediately on impact / link loss)
    ksisr_speed_kmh = math.nan
    ksisr_to_tgt_m = math.nan
    if (not snap.target_impacted and not snap.mission_accomplished
            and snap.drone_pos is not None and np.all(np.isfinite(snap.drone_pos[:2]))):
        dp = np.asarray(snap.drone_pos, float)
        dv = None if snap.drone_vel is None else np.asarray(snap.drone_vel, float)
        rel_d = dp[:2] - base[:2]
        d_rng = float(np.hypot(rel_d[0], rel_d[1]))
        d_brg = bearing_deg(float(rel_d[0]), float(rel_d[1])) if d_rng > 1e-2 else 0.0
        d_crs = _course_from_vel(dv, snap.drone_yaw)
        ksisr_speed_kmh = _speed_3d_kmh(dv)
        d_cpa, d_tcpa = cpa_tcpa(rel_d, dv)
        if tgt_pos is not None:
            ksisr_to_tgt_m = float(np.hypot(dp[0] - tgt_pos[0], dp[1] - tgt_pos[1]))
        tracks.append(RadarTrack(
            track_id="KSISR 1", label="KSISR 1", category="AIR", affiliation="FRIENDLY",
            pos_enu=dp.copy(), vel_enu=dv, bearing_deg=d_brg, range_m=d_rng,
            course_deg=d_crs, speed_kmh=ksisr_speed_kmh, cpa_m=d_cpa, tcpa_s=d_tcpa,
            is_ksisr=True, ksisr_index=1, trail_enu=snap.drone_path if snap.drone_path.size else None,
        ))

    # ---- Target Queue entry (Track 0001 -> KSISR 1)
    if tgt_pos is not None:
        mstate = mission_state(snap)
        sts_map = {"tracking": "RDY" if snap.tracking else "ACQ", "flying": "FLY", "arrived": "LCK", "hover": "HVR"}
        sts = "HIT" if snap.target_impacted else sts_map.get(mstate, "RDY")
        eta = 0.0 if snap.target_impacted else _estimate_eta_s(snap)
        flight_s = (
            math.nan if snap.target_impacted
            else ((snap.t_now_s - snap.t_go_s) if (snap.phase != "tracking" and math.isfinite(snap.t_go_s)) else math.nan)
        )
        queue.append(TargetQueueEntry(
            track_id="0001", wpn="KSISR 1", ksisr_index=1, qty=1,
            eta_s=eta, status=sts,
            target_speed_kmh=tgt_speed_kmh, target_range_m=tgt_range_m,
            ksisr_flight_s=flight_s, ksisr_speed_kmh=ksisr_speed_kmh,
            ksisr_range_m=ksisr_to_tgt_m,
        ))

    return tracks, queue
