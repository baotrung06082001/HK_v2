"""sim/scenario.py -- Scenario schema (YAML/JSON), path tracker, and ground-truth simulation loop.

Tracker: steer = atan(L * kappa_ff) + k_psi * e_psi + atan(k_cte * e_left / (v + k_soft)) (curvature FF + Stanley)
         accel = a_ff + k_v * (v_ref - v), with a_ff = v * dv/ds from the feasible speed profile (path.speed_profile).
Stops: when within stop_tol_m of a stop point and v < 0.05 m/s, hold for duration_s seconds before resuming.
Ground truth is produced by the constrained bicycle model, so it is always dynamically feasible.

Aerial targets (configs/scenarios_air/) use the same engine with 2D coordinated turns (bank phi = atan(v * omega / g))
and altitude defined by `grade`.
Scenario options:
  speed_random: {min_mps, max_mps, knot_spacing_s=15, seed=None}
      random reference speed v_rnd(s) in [min, max]: knots spaced by ds = knot_spacing_s * (min + max) / 2 along arc
      length, uniform U[min, max] (seeded by Scenario.seed by default), cosine-interpolated (C^1, no overshoot).
      Effective speed = min(segment speed, turn limit, vehicle cap, v_rnd), then passed through the feasible profile.
      |dv/dt| of v_rnd <= v * pi * (max - min) / (2 * ds) (~0.4 m/s^2 for 10-14 m/s, 15 s).
  start_heading_offset_deg: added to initial psi (even when GUI overrides psi) for off-heading intercept scenarios.
  grade_smooth_m: > 0 applies a moving-average window of this length to dz/ds (linear grade ramps so aircraft do not
      step vertical velocity instantaneously; vertical accel ~ v^2 * dgrade / grade_smooth_m). 0 disables smoothing.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields, asdict, replace
from pathlib import Path as FsPath
from typing import Dict, List, Optional, Union

import numpy as np

from core.geo import wrap_pi
from .path import Segment, build_path, speed_profile
from .vehicle import BicycleModel, TruthTrajectory, VehicleParams


# ============================================================================ tracker
@dataclass(frozen=True)
class TrackerParams:
    k_psi: float = 1.0
    k_cte: float = 1.5
    k_soft_mps: float = 1.0
    k_v: float = 2.0
    preview_s: float = 0.1            # lookahead distance v * preview_s for kappa_ff to compensate steering lag
    lookahead_m: float = 0.5          # minimum lookahead when sampling v_ref (helps launch from rest)
    lookahead_s: float = 0.3
    stop_tol_m: float = 1.5           # treat stop as reached when distance < stop_tol_m and v < 0.05 m/s
    profile_margin: float = 0.9
    ds_m: float = 0.1
    max_duration_s: float = 3600.0

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "TrackerParams":
        return cls(**(d or {}))


# ============================================================================ Scenario
@dataclass
class Scenario:
    name: str
    segments: List[Segment]
    seed: int = 0
    dt_s: float = 0.02                                # 50 Hz
    start_e_m: float = 0.0
    start_n_m: float = 0.0
    start_up_m: float = 0.0
    start_psi_rad: float = 0.0                        # ENU psi (CCW from East)
    start_speed_mps: Optional[float] = None           # None -> speed of first motion segment
    final_speed_mps: Optional[float] = None           # None -> unconstrained
    vehicle: Dict = field(default_factory=dict)
    tracker: Dict = field(default_factory=dict)
    description: str = ""
    speed_random: Optional[Dict] = None               # see module docstring
    start_heading_offset_deg: float = 0.0
    grade_smooth_m: float = 0.0

    def __post_init__(self) -> None:
        if not self.dt_s > 0.0:
            raise ValueError("dt_s must be > 0")
        if not self.segments:
            raise ValueError("scenario requires at least one segment")
        if self.speed_random is not None:
            sr = dict(self.speed_random)
            extra = set(sr) - {"min_mps", "max_mps", "knot_spacing_s", "seed"}
            if extra:
                raise ValueError(f"unknown speed_random fields: {sorted(extra)}")
            lo, hi = float(sr["min_mps"]), float(sr["max_mps"])
            if not 0.0 < lo <= hi:
                raise ValueError("speed_random requires 0 < min_mps <= max_mps")
            if not float(sr.get("knot_spacing_s", 15.0)) > 0.0:
                raise ValueError("speed_random.knot_spacing_s must be > 0")
        if self.grade_smooth_m < 0.0:
            raise ValueError("grade_smooth_m must be >= 0")

    # ---- I/O
    @classmethod
    def from_dict(cls, d: Dict) -> "Scenario":
        d = dict(d)
        start = dict(d.pop("start", {}) or {})
        if "psi_deg" in start and "bearing_deg" in start:
            raise ValueError("start: specify at most one of psi_deg and bearing_deg")
        psi = math.radians(start.pop("psi_deg", 0.0))
        if "bearing_deg" in start:                    # clockwise from North -> psi = pi/2 - bearing
            psi = math.pi / 2 - math.radians(start.pop("bearing_deg"))
        known = {"e_m", "n_m", "up_m", "speed_mps"}
        if set(start) - known:
            raise ValueError(f"unknown start fields: {sorted(set(start) - known)}")
        segs = [Segment.from_dict(s) for s in d.pop("segments")]
        allowed = {"name", "seed", "dt_s", "final_speed_mps", "vehicle", "tracker", "description",
                   "speed_random", "start_heading_offset_deg", "grade_smooth_m"}
        extra = set(d) - allowed
        if extra:
            raise ValueError(f"unknown scenario fields: {sorted(extra)}")
        return cls(
            segments=segs, start_e_m=start.get("e_m", 0.0), start_n_m=start.get("n_m", 0.0),
            start_up_m=start.get("up_m", 0.0), start_psi_rad=float(wrap_pi(psi)),
            start_speed_mps=start.get("speed_mps"), **d,
        )

    def to_dict(self) -> Dict:
        start = {"e_m": self.start_e_m, "n_m": self.start_n_m, "up_m": self.start_up_m,
                 "psi_deg": math.degrees(self.start_psi_rad)}
        if self.start_speed_mps is not None:
            start["speed_mps"] = self.start_speed_mps
        d = {"name": self.name, "description": self.description, "seed": self.seed, "dt_s": self.dt_s,
             "start": start, "vehicle": self.vehicle, "tracker": self.tracker,
             "segments": [s.to_dict() for s in self.segments]}
        if self.final_speed_mps is not None:
            d["final_speed_mps"] = self.final_speed_mps
        if self.speed_random is not None:
            d["speed_random"] = dict(self.speed_random)
        if self.start_heading_offset_deg:
            d["start_heading_offset_deg"] = self.start_heading_offset_deg
        if self.grade_smooth_m:
            d["grade_smooth_m"] = self.grade_smooth_m
        return d

    @classmethod
    def from_file(cls, path: Union[str, FsPath]) -> "Scenario":
        p = FsPath(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            d = yaml.safe_load(text)
        elif p.suffix.lower() == ".json":
            d = json.loads(text)
        else:
            raise ValueError(f"unsupported format: {p.suffix} (use .yaml/.yml/.json)")
        d.setdefault("name", p.stem)
        return cls.from_dict(d)

    def save(self, path: Union[str, FsPath]) -> None:
        p = FsPath(path)
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml
            p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
        else:
            p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


# ============================================================================ random speed
def random_speed_cap(s_m: np.ndarray, cfg: Dict, seed: int) -> np.ndarray:
    """v_rnd(s) in [min_mps, max_mps] (see module docstring). Same seed yields identical values on shared prefixes
    of s because knots are sampled sequentially along arc length."""
    lo, hi = float(cfg["min_mps"]), float(cfg["max_mps"])
    spacing = float(cfg.get("knot_spacing_s", 15.0)) * 0.5 * (lo + hi)
    rng = np.random.default_rng(int(cfg["seed"]) if cfg.get("seed") is not None else int(seed))
    n_knots = int(math.ceil(float(s_m[-1]) / spacing)) + 2
    knots = rng.uniform(lo, hi, n_knots)
    u = np.asarray(s_m, float) / spacing
    k = np.floor(u).astype(int)
    w = 0.5 * (1.0 - np.cos(math.pi * (u - k)))
    return knots[k] + (knots[k + 1] - knots[k]) * w


def smooth_grade(s_m: np.ndarray, z_m: np.ndarray, window_m: float) -> np.ndarray:
    """Smooth z(s) by moving-averaging dz/ds over window_m (clamped endpoint grades); z[0] is preserved."""
    ds = np.diff(s_m)
    g = np.diff(z_m) / np.maximum(ds, 1e-12)
    n = int(round(window_m / max(float(np.median(ds)), 1e-9)))
    if n < 2 or len(g) < 2:
        return np.asarray(z_m, float).copy()
    gp = np.concatenate([np.full(n // 2, g[0]), g, np.full(n - 1 - n // 2, g[-1])])
    cs = np.concatenate([[0.0], np.cumsum(gp)])
    gs = (cs[n:] - cs[:-n]) / n
    return float(z_m[0]) + np.concatenate([[0.0], np.cumsum(gs * ds)])


# ============================================================================ simulation
def simulate(
    scn: Scenario,
    vehicle: Optional[VehicleParams] = None,
    tracker: Optional[TrackerParams] = None,
) -> TruthTrajectory:
    """Run scenario -> TruthTrajectory (dt = scn.dt_s). Explicit arguments override scenario configuration."""
    vp = vehicle or VehicleParams.from_dict(scn.vehicle)
    tp = tracker or TrackerParams.from_dict(scn.tracker)
    L, dt = vp.wheelbase_m, scn.dt_s

    psi0 = float(wrap_pi(scn.start_psi_rad + math.radians(scn.start_heading_offset_deg)))
    path = build_path(scn.segments, scn.start_e_m, scn.start_n_m, scn.start_up_m, psi0,
                      scn.start_speed_mps, tp.ds_m)
    if scn.grade_smooth_m > 0.0:
        path = replace(path, z=smooth_grade(path.s, path.z, scn.grade_smooth_m))
    if scn.speed_random is not None:
        path = replace(path, v_cap=np.minimum(path.v_cap, random_speed_cap(path.s, scn.speed_random, scn.seed)))
    k_max = math.tan(vp.max_steer_rad) / L
    if np.max(np.abs(path.kappa)) > k_max * (1.0 + 1e-9):
        raise ValueError(
            f"path curvature {np.max(np.abs(path.kappa)):.4f} 1/m exceeds steering limit {k_max:.4f} 1/m "
            f"(minimum turn radius {vp.min_radius_m:.2f} m)")
    vprof = speed_profile(path, vp, scn.start_speed_mps, scn.final_speed_mps, tp.profile_margin)
    dvds = np.gradient(vprof, path.s)
    stops = list(path.stops)                         # (index, s, duration)
    s_end = path.length_m

    model = BicycleModel(vp)
    v0 = min(scn.start_speed_mps if scn.start_speed_mps is not None else vprof[0], vprof[0])
    state = np.array([path.x[0], path.y[0], float(wrap_pi(path.psi[0])), v0, math.atan(L * path.kappa[0])])
    state[4] = float(np.clip(state[4], -vp.max_steer_rad, vp.max_steer_rad))

    rec = {k: [] for k in ("t", "x", "y", "z", "psi", "v", "vz", "a", "delta")}
    idx, k_stop, t_dwell, t = 0, 0, 0.0, 0.0
    n_max = int(tp.max_duration_s / dt)
    for _ in range(n_max):
        x, y, psi, v, delta = state
        # ---- project onto path (window around idx for speed and monotonicity)
        lo, hi = max(idx - 30, 0), min(idx + int(60.0 / tp.ds_m) + 1, len(path))
        j = lo + int(np.argmin((path.x[lo:hi] - x) ** 2 + (path.y[lo:hi] - y) ** 2))
        idx = j
        tj = float(path.psi[idx])
        s_prog = float(path.s[idx] + (x - path.x[idx]) * math.cos(tj) + (y - path.y[idx]) * math.sin(tj))
        # interpolate reference by s (avoids nearest-sample psi_ref quantization and steering chatter)
        xr, yr = float(np.interp(s_prog, path.s, path.x)), float(np.interp(s_prog, path.s, path.y))
        tj = float(np.interp(s_prog, path.s, path.psi))
        c, sn = math.cos(tj), math.sin(tj)
        e_left_of_car = -((x - xr) * (-sn) + (y - yr) * c)                     # path to the left of vehicle: > 0
        e_psi = float(wrap_pi(tj - psi))

        # ---- record state
        grade = float(np.interp(s_prog, path.s, np.gradient(path.z, path.s)))
        rec["t"].append(t); rec["x"].append(x); rec["y"].append(y); rec["psi"].append(psi)
        rec["z"].append(float(np.interp(s_prog, path.s, path.z))); rec["v"].append(v)
        rec["vz"].append(v * grade); rec["delta"].append(delta)

        # ---- termination
        if k_stop >= len(stops) and s_prog >= s_end - 0.05:
            rec["a"].append(0.0)
            break

        # ---- speed control
        s_look = s_prog + max(tp.lookahead_m, v * tp.lookahead_s)
        brake_hold = False
        if k_stop < len(stops):
            _, s_stop, dur = stops[k_stop]
            s_look = min(s_look, s_stop)
            if s_stop - s_prog < tp.stop_tol_m and v < 0.05:
                t_dwell += dt
                brake_hold = True
                if t_dwell >= dur:
                    k_stop, t_dwell, brake_hold = k_stop + 1, 0.0, False
                    # recompute speed profile starting from rest at current index, dropping passed stops
                    vprof = speed_profile(replace(path, stops=stops[k_stop:]), vp, 0.0,
                                          scn.final_speed_mps, tp.profile_margin, start_index=idx)
                    dvds = np.gradient(vprof, path.s)
                    s_look = s_prog + max(tp.lookahead_m, v * tp.lookahead_s)
        s_look = min(s_look, s_end)
        v_ref = float(np.interp(s_look, path.s, vprof))
        a_ff = float(np.interp(s_look, path.s, dvds)) * v_ref
        a_cmd = -vp.max_brake_mps2 if brake_hold else a_ff + tp.k_v * (v_ref - v)

        # ---- steering control
        kap = float(np.interp(min(s_prog + v * tp.preview_s, s_end), path.s, path.kappa))
        d_cmd = (math.atan(L * kap) + tp.k_psi * e_psi
                 + math.atan(tp.k_cte * e_left_of_car / (v + tp.k_soft_mps)))

        state, a_real = model.step(state, a_cmd, d_cmd, dt)
        rec["a"].append(a_real)
        t += dt
    else:
        raise RuntimeError(f"simulation did not finish within {tp.max_duration_s} s (vehicle stuck?)")

    r = {k: np.array(v) for k, v in rec.items()}
    n = len(r["t"])
    psi, v, delta = r["psi"], r["v"], r["delta"]
    omega = v * np.tan(delta) / L
    meta = {"scenario": scn.name, "seed": scn.seed, "dt_s": dt, "wheelbase_m": L, "speed_random": scn.speed_random,
            "ref_point": "rear_axle", "path_length_m": path.length_m,
            "vehicle": asdict(vp), "tracker": asdict(tp)}
    return TruthTrajectory(
        t_s=r["t"], pE_m=r["x"], pN_m=r["y"], pU_m=r["z"],
        vE_mps=v * np.cos(psi), vN_mps=v * np.sin(psi), vU_mps=r["vz"],
        speed_mps=v, psi_rad=psi, omega_rad_s=omega,
        a_long_mps2=r["a"][:n], a_lat_mps2=v * omega, delta_rad=delta,
        clock="SIM", meta=meta,
    )


def extend_scenario(scn: Scenario, truth: TruthTrajectory, need_s: float) -> Scenario:
    """Extend a scenario by need_s seconds: moving target -> straight at final speed; stopped -> extended stop.
    (Shared by GUI and ROS scenario_node.)"""
    v_end = float(truth.speed_mps[-1])
    if scn.speed_random is not None and v_end >= 0.5:      # flying: continue random speed on the extension
        v_end = max(v_end, float(scn.speed_random["max_mps"]))
    if v_end < 0.5:
        seg = Segment(type="stop", duration_s=float(need_s) + 2.0)
    else:
        seg = Segment(type="straight", length_m=v_end * (need_s + 2.0) + 10.0, speed_mps=v_end)
    return replace(scn, segments=list(scn.segments) + [seg], final_speed_mps=None)


def simulate_for(scn: Scenario, duration_s: float = 0.0) -> TruthTrajectory:
    """Run simulate(), extending the scenario if shorter than duration_s (0 = native scenario duration)."""
    truth = simulate(scn)
    span = truth.t1_s - truth.t0_s
    if duration_s > 0 and span < duration_s:
        truth = simulate(extend_scenario(scn, truth, duration_s - span))
    return truth
