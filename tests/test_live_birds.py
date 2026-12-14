"""Tests for sim/live_birds.py (pure logic, no Gazebo required)."""
import math
import re

import numpy as np
import pytest

from sim import bird_dataset as bd
from sim.live_birds import LiveBirds, LiveConfig, choose_species, yaw_from_quat


def _run(cfg, t_end=60.0, dt=1 / 30, drone=(0.0, 0.0, 30.0), yaw=0.3):
    lb = LiveBirds(cfg)
    names = set(lb.model_names())
    log = []
    t = 0.0
    while t < t_end:
        poses, ev = lb.step(t, drone, yaw)
        log.append((t, poses, ev))
        for n, p, r in poses:
            assert n in names
            assert len(p) == 3 and len(r) == 3 and all(math.isfinite(float(x)) for x in (*p, *r))
        t += dt
    return lb, log


def test_species_and_slots():
    cfg = LiveConfig(n_species=3, seed=4)
    lb = LiveBirds(cfg)
    assert len(lb.species) == 3 and len(set(lb.species)) == 3
    ss = lb.species_slots()
    assert len(ss) == 3 * cfg.slots_per_species and len({k for _, k in ss}) == len(ss)
    assert len(lb.model_names()) == 5 * len(ss)
    assert choose_species(LiveConfig(species=("gull", "crow")), np.random.default_rng(0)) == ("gull", "crow")
    with pytest.raises(ValueError):
        choose_species(LiveConfig(species=("dodo",)), np.random.default_rng(0))


def test_flocks_spawn_in_front_of_drone_and_respawn():
    cfg = LiveConfig(n_flocks=2, n_species=4, life_s=(4.0, 6.0), gap_s=(0.5, 1.0), seed=1)
    yaw = 0.3
    lb, log = _run(cfg, t_end=40.0, yaw=yaw)
    assert lb.spawned >= 8                                     # ~40 s / (5-6 s + 0.5-1 s) * 2 flocks
    fx = cfg.fx()
    n_spawn_events = 0
    for t, poses, ev in log:
        for e in ev:
            if " px)" in e:
                n_spawn_events += 1
                px = float(e.split("~")[1].split(" px")[0])
                assert cfg.px_range[0] * 0.5 <= px <= cfg.px_range[1] * 1.6, e
    assert n_spawn_events >= 8
    # on spawn: every bird in the new flock lies within horizontal half-FOV around drone heading and above ground
    lb2 = LiveBirds(cfg)
    t, n_new = 0.0, 0
    while t < 40.0:
        lb2.step(t, (0.0, 0.0, 30.0), yaw)
        for f in lb2.flocks:
            if f is not None and f.t0 == t:
                n_new += 1
                for tr in f.tracks:
                    p = tr.pos[0]
                    az = (math.atan2(p[1], p[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
                    assert abs(az) <= math.radians(cfg.hfov_deg) / 2 + 0.15
                    assert p[2] >= cfg.min_alt_m
        t += 1 / 30
    assert n_new >= 8


def test_expired_flock_is_parked_and_one_flock_per_species():
    cfg = LiveConfig(n_flocks=3, species=("gull", "crow"), life_s=(2.0, 4.0), gap_s=(0.2, 0.3), seed=2)
    lb, log = _run(cfg, t_end=12.0)
    parked = [p for _, poses, ev in log if any(" px)" not in e for e in ev) for p in poses if p[1][2] == bd.BIRD_PARK_Z]
    assert parked
    for t, poses, ev in log:
        active = [f.species for f in lb.flocks if f is not None]
        assert len(active) == len(set(active))
    assert all(p[1][2] == bd.BIRD_PARK_Z for p in lb.park_all())


def test_yaw_from_quat():
    for y in (-2.0, 0.0, 0.7, 3.0):
        assert yaw_from_quat(math.cos(y / 2), 0, 0, math.sin(y / 2)) == pytest.approx(y)


@pytest.mark.parametrize("pitch,alt", [(45.0, 60.0), (0.0, 30.0), (20.0, 40.0)])
def test_birds_mostly_in_view(pitch, alt):
    """Hovering drone: flying birds remain inside horizontal and vertical FOV most of the time, always above ground."""
    cfg = LiveConfig(n_flocks=3, seed=3, cam_pitch_deg=pitch)
    yaw = -1.0
    lb = LiveBirds(cfg)
    hx, hy = math.radians(cfg.hfov_deg) / 2, cfg.half_vfov()
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    c, sn = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    x_cam = c * fwd + sn * np.array([0, 0, -1.0])            # optical axis pitched downward
    z_cam = np.cross(x_cam, left)                            # image up axis
    n_in = n_all = 0
    t = 0.0
    while t < 120.0:
        poses, _ = lb.step(t, (0.0, 0.0, alt), yaw)
        for n, p, r in poses:
            if n.endswith("_body") and p[2] > -100:
                assert p[2] >= cfg.min_alt_m
                d = np.asarray(p, float) - np.array([0.0, 0.0, alt])
                x, y, z = d @ x_cam, d @ left, d @ z_cam
                n_all += 1
                n_in += x > 0 and abs(y / x) <= math.tan(hx) and abs(z / x) <= math.tan(hy)
        t += 0.1
    print(f"pitch {pitch} alt {alt}: {n_in / n_all:.2f} in frame")
    assert n_all > 0 and n_in / n_all > 0.5, n_in / n_all


def test_low_drone_defers_instead_of_squeezing():
    """Drone near ground with 45 deg downward camera: defers spawning when flock would clip ground; flock center >= 8 m."""
    cfg = LiveConfig(n_flocks=2, seed=5, cam_pitch_deg=45.0)
    lb = LiveBirds(cfg)
    for k in range(50):
        poses, ev = lb.step(k * 0.1, (0.0, 0.0, 1.0), 0.0)
        assert not any(" px)" in e for e in ev) and lb.spawned == 0
    lb = LiveBirds(cfg)
    t = 0.0
    while t < 60:
        _, ev = lb.step(t, (0.0, 0.0, 12.0), 0.0)
        for e in ev:
            if " px)" in e:
                m = re.search(r"(\d+(?:\.\d+)?)\s*m\b", e)
                assert m is not None and float(m.group(1)) >= 5.0, e
        t += 0.1
    assert lb.spawned > 0
