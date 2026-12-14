"""Tests for sim/bird_dataset.py: bird species, wing meshes, shoulder/elbow joints, world SDF, clip plan (no Gazebo required)."""
import math
import struct
import xml.etree.ElementTree as ET
import zlib

import numpy as np
import pytest

from sim import aircraft_dataset as ds
from sim import bird_dataset as bd
from sim.gazebo_targets import rpy_to_R


def test_species_catalog_sane():
    assert len(bd.SPECIES) == 10
    for s in bd.SPECIES.values():
        g = bd.wing_geom(s)
        assert g.L_in + g.L_out == pytest.approx(s.span_m / 2 - s.body_w)
        assert 0 < g.c_tip < g.c_root < 0.5 * s.span_m
        assert 0 <= s.glide_frac < 1 and s.flap_hz > 0
        assert s.flock[0] >= 1 and s.flock[1] <= bd.SLOTS_PER_SPECIES


def test_stl_is_closed_prism(tmp_path):
    m = bd.write_meshes(tmp_path, bd.SPECIES["gull"])
    assert set(m) == {"inL", "inR", "outL", "outR", "tail"}
    data = m["inL"].read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n and n == 2 * (4 - 2) + 2 * 4   # 4-vertex polygon: 2*2 caps + 8 side faces
    # left wing lies at y >= 0, right wing is symmetric
    tri = np.frombuffer(data[84:], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    assert tri["v"].reshape(-1, 3)[:, 1].min() >= -1e-6
    triR = np.frombuffer(m["inR"].read_bytes()[84:], dtype=tri.dtype)
    assert triR["v"].reshape(-1, 3)[:, 1].max() <= 1e-6


def _track(species="pigeon", seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(240) / bd.FPS
    cam_pos = np.tile([0.0, 0.0, 60.0], (len(t), 1))
    cam_rpy = np.zeros((len(t), 3))
    return bd.make_group(rng, bd.SPECIES[species], 3, [0, 1, 2], t, cam_pos, cam_rpy, (20, 60)), cam_pos, cam_rpy


def test_outer_wing_hangs_on_inner_tip():
    tracks, _, _ = _track()
    assert tracks is not None and len(tracks) == 3
    s = bd.SPECIES["pigeon"]
    g = bd.wing_geom(s)
    for k in (0, 57, 133):
        poses = {n.rsplit("_", 1)[1]: (np.asarray(p), r) for n, p, r in bd.part_poses(tracks[0], k)}
        for side, sg in (("L", 1.0), ("R", -1.0)):
            p_in, r_in = poses[f"in{side}"]
            tip = p_in + rpy_to_R(*r_in) @ np.array([0.0, sg * g.L_in, 0.0])
            assert np.allclose(tip, poses[f"out{side}"][0], atol=1e-9)
            assert np.linalg.norm(p_in - poses["body"][0]) < 0.3 * s.span_m


def test_flap_is_periodic_and_bounded():
    s = bd.SPECIES["crow"]
    t = np.arange(600) / bd.FPS
    th_in, ph_in, th_out, ph_out = bd.flap_schedule(np.random.default_rng(3), s, t)
    assert np.abs(th_in).max() < math.radians(70)
    assert ph_in.min() >= -1e-9 and ph_out.max() < math.radians(110)
    # dominant frequency near flap_hz
    x = th_in - th_in.mean()
    f = np.fft.rfftfreq(len(x), 1 / bd.FPS)[np.argmax(np.abs(np.fft.rfft(x))[1:]) + 1]
    assert 0.5 * s.flap_hz < f < 1.6 * s.flap_hz


def test_birds_start_in_view_and_above_ground():
    tracks, cam_pos, cam_rpy = _track("gull", 5)
    for tr in tracks:
        assert tr.pos[:, 2].min() >= 3.0
    k = len(cam_pos) // 2
    boxes = [bd.bird_box_px(tr, k, cam_pos[k], cam_rpy[k]) for tr in tracks]
    vis = [b for b in boxes if not math.isnan(b[0]) and b[2] > 0 and b[0] < ds.WIDTH and b[3] > 0 and b[1] < ds.HEIGHT]
    assert vis


def test_world_sdf_valid_and_labels(tmp_path):
    w = bd.make_worlds(3)[1]
    root = ET.fromstring(bd.world_sdf(w, tmp_path))
    world = root.find("world")
    names = [m.get("name") for m in world.findall("model")]
    n_slots = len(w.species) * bd.SLOTS_PER_SPECIES
    assert sum(n.startswith("bird") for n in names) == 5 * n_slots
    labels = {int(m.find("plugin/label").text) for m in world.findall("model") if m.get("name").startswith("bird")}
    assert labels == {bd.BIRD_LABEL0 + i for i in range(n_slots)}
    assert world.find("model[@name='ds_cam']/link/sensor[@name='ds_bbox']") is not None
    for c in world.iter("ambient"):
        assert all(0.0 <= float(x) <= 1.0 for x in c.text.split())


def test_plan_names_unique_and_split():
    plan = bd.make_plan(bd.make_worlds(30))
    stems = [c.stem for c in plan]
    assert len(set(stems)) == len(stems) == 30 * 33
    for c in plan:
        assert ds.STEM_RE.match(c.stem) if hasattr(ds, "STEM_RE") else c.stem.count("_") == 2
        if c.kind == "mix":
            assert c.aircraft in ds.AIRCRAFT and c.view in ds.VIEWS
        else:
            assert c.view in bd.PATROL_VIEWS
    val = sum(bd.is_val(s) for s in stems) / len(stems)
    assert 0.1 < val < 0.25
    assert bd.is_val("x") == (zlib.crc32(b"x") % 6 == 0)
    assert {c.species[0] for c in plan if c.kind == "bird"} == set(bd.SPECIES)


def test_generate_mix_places_some_birds_near_drone():
    w = bd.make_worlds(1)[0]
    plan = [c for c in bd.make_plan([w]) if c.kind == "mix"]
    n_near = 0
    for c in plan:
        clip = bd.generate(c, w)
        assert clip.ac is not None and len(clip.t) == 480
        k = len(clip.t) // 2
        dc = ds.project(clip.ac.ac_pos[k][None], clip.cam_pos[k], clip.cam_rpy[k])[0]
        for tr in clip.birds:
            b = bd.bird_box_px(tr, k, clip.cam_pos[k], clip.cam_rpy[k])
            if not math.isnan(b[0]) and math.hypot((b[0] + b[2]) / 2 - dc[0], (b[1] + b[3]) / 2 - dc[1]) < 300:
                n_near += 1
    assert n_near > 0
