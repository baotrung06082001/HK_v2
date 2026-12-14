"""sim/live_birds.py -- procedural bird flocks for real-time Gazebo simulation (chase world + SITL) for live detector testing.

Pure logic (no gz imports): selects species, spawns flocks crossing ahead of the drone camera, computes poses for
5 models per bird (body + 4 wing segments, as in sim/bird_dataset.py) over time, and parks expired flocks before
spawning replacements. The gz-transport runner lives in scripts/live_birds.py.

Geometry (ENU, Gazebo x = E, y = N, z = up): camera faces along the drone yaw (body-fixed or leveled gimbal pitched
down by cam_pitch_deg from horizontal). Each new flock enters from one FOV edge (0.55-0.85 * hfov/2 off drone heading)
with elevation within +/-0.75 half vertical FOV around the optical axis (staying above ground) at a range giving
wingspan px in px_range (fx = W / 2 / tan(hfov / 2)), flies roughly across the line of sight (+/-35 deg) toward the
opposite edge with gentle meandering, and expires after ~1.25x crossing time.
Visual-only models (no collisions): the drone can fly through them safely.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from sim import aircraft_dataset as ds
from sim import bird_dataset as bd

Pose = Tuple[str, Sequence[float], Tuple[float, float, float]]


@dataclass
class LiveConfig:
    n_flocks: int = 3                       # simultaneous flocks
    species: Tuple[str, ...] = ()           # () = randomly pick n_species
    n_species: int = 4
    slots_per_species: int = 6              # max birds per species (5 Gazebo models per bird)
    hfov_deg: float = 90.0                  # chase camera (iris_fixed_cam): 90 deg
    width_px: int = 1440
    height_px: int = 1080
    cam_pitch_deg: float = 45.0             # optical axis downward pitch from horizontal (default gimbal 45 deg)
    px_range: Tuple[float, float] = (6.0, 60.0)
    life_s: Tuple[float, float] = (4.0, 30.0)      # flock lifetime clamped to this range
    gap_s: Tuple[float, float] = (1.0, 6.0)
    el_frac: Tuple[float, float] = (-0.75, 0.75)   # elevation offset around optical axis (fraction of half VFOV)
    min_alt_m: float = 4.0
    seed: int = 0

    def fx(self) -> float:
        return self.width_px / 2 / math.tan(math.radians(self.hfov_deg) / 2)

    def half_vfov(self) -> float:
        return math.atan(math.tan(math.radians(self.hfov_deg) / 2) * self.height_px / self.width_px)


@dataclass
class Flock:
    species: str
    slots: List[int]
    t0: float
    tracks: List[bd.BirdTrack]

    @property
    def n_samples(self) -> int:
        return len(self.tracks[0].pos)


def choose_species(cfg: LiveConfig, rng) -> Tuple[str, ...]:
    if cfg.species:
        bad = [s for s in cfg.species if s not in bd.SPECIES]
        if bad:
            raise ValueError(f"unknown species: {bad}; available: {sorted(bd.SPECIES)}")
        return tuple(cfg.species)
    names = sorted(bd.SPECIES)
    k = max(1, min(cfg.n_species, len(names)))
    return tuple(rng.choice(names, size=k, replace=False).tolist())


def flock_path(rng, s: bd.Species, cfg: LiveConfig, drone_pos, drone_yaw: float) -> Optional[np.ndarray]:
    """Flock center trajectory (N, 3) [m] sampled at FPS: enters from one FOV edge ahead of the drone and crosses to the other.
    Lifetime ~ 1.25 * crossing_time + 2 s, clamped to [4 s, life_s[1]]. Returns None if the drone is too low for the
    downward camera angle to place birds above ground (caller retries later)."""
    hx, hy = math.radians(cfg.hfov_deg) / 2, cfg.half_vfov()
    axis = -math.radians(cfg.cam_pitch_deg)
    z_min = cfg.min_alt_m + 2 * s.span_m
    dz = float(drone_pos[2]) - z_min                   # clearance below drone so birds stay above ground
    for _ in range(40):                                # sample (px size, elevation) keeping birds above ground
        px = math.exp(rng.uniform(math.log(cfg.px_range[0]), math.log(cfg.px_range[1])))
        r0 = max(s.span_m * cfg.fx() / px, 8.0)
        el = axis + rng.uniform(*cfg.el_frac) * hy
        if el >= 0 or r0 * math.sin(-el) <= dz:
            break
    else:
        return None
    side = float(rng.choice([-1, 1]))                  # +1: fly toward left of image (increasing azimuth)
    a0 = -side * rng.uniform(0.55, 0.85) * hx          # enter from opposite edge
    az = drone_yaw + a0
    p0 = np.asarray(drone_pos, float) + r0 * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                                        math.sin(el)])
    p0[2] = max(p0[2], z_min)
    dev = rng.uniform(-0.6, 0.6)                       # deviation from perpendicular to line of sight [rad]
    hdg0 = az + side * math.pi / 2 + dev
    v = rng.uniform(*s.speed)
    cross = r0 * math.cos(el) * (math.tan(hx) + math.tan(abs(a0))) / max(v * math.cos(dev), 1.0)
    life = min(max(1.25 * cross + 2.0, 4.0), cfg.life_s[1])
    dt = 1.0 / bd.FPS
    t = np.arange(int(life * bd.FPS)) * dt
    hdg = hdg0 + ds.smooth_noise(rng, t, 0.25, 0.02, 0.1)                       # gentle meandering
    climb = ds.smooth_noise(rng, t, 0.6, 0.05, 0.3)                             # m/s
    vel = np.stack([v * np.cos(hdg), v * np.sin(hdg), climb], 1)
    path = p0 + np.cumsum(vel, 0) * dt - vel[0] * dt
    path[:, 2] = np.maximum(path[:, 2], z_min)
    return path


class LiveBirds:
    """Manages n_flocks active flocks; each species has slots_per_species pre-spawned slots, at most one active flock per species."""

    def __init__(self, cfg: LiveConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.species = choose_species(cfg, self.rng)
        S = cfg.slots_per_species
        self.slots: Dict[str, List[int]] = {sp: list(range(i * S, (i + 1) * S)) for i, sp in enumerate(self.species)}
        self.flocks: List[Optional[Flock]] = [None] * max(1, cfg.n_flocks)
        self.next_spawn = [float(self.rng.uniform(0.0, 3.0)) for _ in self.flocks]
        self.spawned = 0

    def species_slots(self) -> List[Tuple[str, int]]:
        return [(sp, k) for sp in self.species for k in self.slots[sp]]

    def model_names(self) -> List[str]:
        return [bd.part_name(k, q) for _, k in self.species_slots() for q in bd.PARTS]

    def _spawn(self, i: int, t: float, drone_pos, drone_yaw: float) -> Optional[Flock]:
        busy = {f.species for f in self.flocks if f is not None}
        free = [sp for sp in self.species if sp not in busy]
        if not free:
            return None
        sp = free[int(self.rng.integers(len(free)))]
        s = bd.SPECIES[sp]
        n = int(self.rng.integers(s.flock[0], s.flock[1] + 1))
        n = max(1, min(n, self.cfg.slots_per_species))
        center = flock_path(self.rng, s, self.cfg, drone_pos, drone_yaw)
        if center is None:
            return None
        tt = np.arange(len(center)) / bd.FPS
        tracks = bd.tracks_along(self.rng, s, n, self.slots[sp][:n], tt, center, self.cfg.min_alt_m)
        self.spawned += 1
        return Flock(sp, self.slots[sp][:n], t, tracks)

    def step(self, t: float, drone_pos, drone_yaw: float) -> Tuple[List[Pose], List[str]]:
        """Return (model poses to update, text event log). Expired flock models are parked underground."""
        poses: List[Pose] = []
        events: List[str] = []
        for i, f in enumerate(self.flocks):
            if f is not None and int((t - f.t0) * bd.FPS) >= f.n_samples:
                for sl in self.slots[f.species]:
                    poses += bd.park_poses(sl)
                events.append(f"flock {f.species} x{len(f.slots)} expired")
                self.flocks[i] = f = None
                self.next_spawn[i] = t + float(self.rng.uniform(*self.cfg.gap_s))
            if f is None and t >= self.next_spawn[i]:
                f = self._spawn(i, t, drone_pos, drone_yaw)
                if f is None:
                    self.next_spawn[i] = t + 1.0
                    continue
                self.flocks[i] = f
                p = f.tracks[0].pos[0]
                d = float(np.linalg.norm(p - np.asarray(drone_pos, float)))
                events.append(f"flock {f.species} x{len(f.slots)} spawned {d:.0f} m from drone "
                              f"(~{bd.SPECIES[f.species].span_m * self.cfg.fx() / max(d, 1e-3):.0f} px)")
            if f is not None:
                k = min(max(int((t - f.t0) * bd.FPS), 0), f.n_samples - 1)
                for tr in f.tracks:
                    poses += bd.part_poses(tr, k)
        return poses, events

    def park_all(self) -> List[Pose]:
        return [p for _, k in self.species_slots() for p in bd.park_poses(k)]


def yaw_from_quat(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
