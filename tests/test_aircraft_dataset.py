import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from sim import aircraft_dataset as ds


def test_camera_is_35mm_ff_1440x1080_60fps():
    assert (ds.WIDTH, ds.HEIGHT, ds.FPS) == (1440, 1080, 60)
    assert ds.FOV_H_DEG == pytest.approx(52.6, abs=0.05)
    assert ds.FOV_V_DEG == pytest.approx(40.7, abs=0.05)


def test_plan_names_and_rear_focus():
    clips = ds.make_plan(list(ds.AIRCRAFT))
    assert len(clips) == len(ds.AIRCRAFT) * sum(ds.DEFAULT_PLAN.values())
    stems = [c.stem for c in clips]
    assert len(set(stems)) == len(stems)
    assert "iris_rear_01" in stems and "zephyr_bottom_01" in stems
    rear = sum(c.view.startswith("rear") for c in clips) / len(clips)
    assert rear >= 0.8
    near = sum(c.view in ds.REAR_NEAR_LEVEL for c in clips) / len(clips)
    assert near >= 0.4                                         # prioritize near-level rear views
    assert len({c.seed for c in clips}) == len(clips)
    sky = sum(c.view in ds.SKY_VIEWS for c in clips) / len(clips)
    assert sky >= 0.35                                         # prioritize sky-background views


def test_rear_near_level_views():
    for name in ("rearlevel", "rearabove", "rearbelow"):
        v = ds.VIEWS[name]
        assert max(map(abs, v.az_deg)) <= 8 and max(map(abs, v.el_deg)) <= 12
    assert ds.VIEWS["rearabove"].el_deg[0] >= 0 >= ds.VIEWS["rearbelow"].el_deg[1]


def test_sky_views_look_up():
    for name in ds.SKY_VIEWS:
        assert ds.VIEWS[name].el_deg[1] <= -8                  # camera stays at least 8 deg below aircraft


def test_project_axes():
    cam, rpy = np.zeros(3), (0.0, 0.0, 0.0)          # looking along +x (East)
    uv = ds.project(np.array([[10.0, 0, 0], [10.0, 1, 0], [10.0, 0, 1], [-5.0, 0, 0]]), cam, rpy)
    assert uv[0] == pytest.approx([720, 540])
    assert uv[1, 0] < 720 and uv[1, 1] == pytest.approx(540)   # left of center -> smaller u
    assert uv[2, 1] < 540                                      # above center -> smaller v
    assert np.isnan(uv[3]).all()
    # positive pitch tilts down: lower point projects to center
    uv = ds.project(np.array([[10.0, 0, -10.0]]), cam, (0.0, math.radians(45), 0.0))
    assert uv[0] == pytest.approx([720, 540], abs=1e-6)


@pytest.mark.parametrize("name", list(ds.AIRCRAFT))
@pytest.mark.parametrize("view", list(ds.VIEWS))
def test_clip_keeps_target_in_frame_and_geometry(name, view):
    clip = ds.generate_clip(ds.ClipSpec(name, view, 1, seed=hash((name, view)) % 10_000, duration_s=6.0))
    a, v = ds.AIRCRAFT[name], ds.VIEWS[view]
    n = 6 * ds.FPS
    assert clip.ac_pos.shape == clip.cam_pos.shape == (n, 3)
    assert np.isfinite(clip.cam_rpy).all() and np.isfinite(clip.ac_rpy).all()
    assert clip.ac_pos[:, 2].min() >= 8.0 - 1e-6
    assert clip.cam_pos[:, 2].min() >= 3.0 - 1e-6
    assert clip.range_m.min() >= (2.0 * a.span_m if v.r_min_m is None else 0.9 * v.r_min_m)
    for k in range(0, n, 15):
        aim = clip.ac_pos[k] + ds.rpy_to_R(*clip.ac_rpy[k]) @ np.array(a.aim)
        u, vv = ds.project(aim[None], clip.cam_pos[k], clip.cam_rpy[k])[0]
        assert 0.05 * ds.WIDTH < u < 0.95 * ds.WIDTH and 0.05 * ds.HEIGHT < vv < 0.95 * ds.HEIGHT
        x1, y1, x2, y2 = ds.approx_bbox(a, clip.ac_pos[k], clip.ac_rpy[k], clip.cam_pos[k], clip.cam_rpy[k])
        assert x1 <= u <= x2 and y1 <= vv <= y2
    # actual view angle stays near nominal range; turn tracking lag <= ~25 deg
    vel = np.gradient(clip.ac_pos, 1.0 / ds.FPS, axis=0)
    rel = clip.cam_pos - clip.ac_pos
    el = np.degrees(np.arcsin(rel[:, 2] / np.linalg.norm(rel, axis=1)))
    assert v.el_deg[0] - 12 <= np.median(el) <= v.el_deg[1] + 12
    if view.startswith("rear") and abs(v.el_deg[0]) < 50:
        fwd = np.einsum("ij,ij->i", -rel[:, :2], vel[:, :2])    # camera behind aircraft: (aircraft - camera) . v > 0
        assert (fwd > 0).mean() > 0.9


def test_clip_deterministic():
    s = ds.ClipSpec("vtol", "rear", 1, 77, 2.0)
    a, b = ds.generate_clip(s), ds.generate_clip(s)
    assert np.array_equal(a.cam_pos, b.cam_pos) and np.array_equal(a.ac_rpy, b.ac_rpy)


def test_scale_range_covers_small_and_large_targets():
    px = []
    for k in range(40):
        c = ds.generate_clip(ds.ClipSpec("iris", "rear", 1, 1000 + k, 1.0))
        fx = ds.camera_K()[0, 0]
        px.append(ds.AIRCRAFT["iris"].span_m * fx / c.range_m)
    px = np.concatenate(px)
    assert px.min() < 20 and px.max() > 120


def test_world_sdf_lockstep_camera():
    sdf = ds.world_sdf(list(ds.AIRCRAFT.values()), seed=1, n_trees=5, n_buildings=5, n_fields=3)
    root = ET.fromstring(sdf.encode())
    w = root.find("world")
    step = float(w.find("physics/max_step_size").text)
    assert step >= 1.0 / ds.FPS                              # each step triggers the 60 Hz camera
    cam = w.find(".//sensor[@name='ds_camera']")
    assert int(cam.find("camera/image/width").text) == 1440 and int(cam.find("camera/image/height").text) == 1080
    assert float(cam.find("update_rate").text) == ds.FPS
    assert math.degrees(float(cam.find("camera/horizontal_fov").text)) == pytest.approx(ds.FOV_H_DEG, abs=1e-4)
    names = {i.findtext("name") for i in w.findall("include")}
    assert names == {ds.entity_name(a) for a in ds.AIRCRAFT.values()}


@pytest.mark.skipif(not ds.PX4_MODELS.exists(), reason="PX4-Autopilot not found")
def test_px4_models_flatten(tmp_path):
    out = ds.write_px4_models(tmp_path)
    assert {p.name for p in out} == {f"ds_{a.name}" for a in ds.AIRCRAFT.values() if a.px4_model}
    for p in out:
        m = ET.parse(p / "model.sdf").getroot().find("model")
        vis = m.findall("link/visual")
        assert len(vis) >= 3 and m.findall("link/collision") == [] and m.find(".//plugin") is None


def test_close_plan_rear_close_fills_frame():
    """Close plan places iris directly ahead at close range, filling most of the frame."""
    clips = ds.make_plan(["iris"], ds.CLOSE_PLAN, seed_offset=ds.PLANS["close"][1])
    assert len(clips) == 24 and {c.view for c in clips} == set(ds.REAR_CLOSE)
    assert next(c.seed for c in clips if c.stem == "iris_rearcloseright_04") == 202600000 + 500 + 4 * 20 + 3  # preserve deterministic seed
    default_seeds = {c.seed for c in ds.make_plan(list(ds.AIRCRAFT))}
    assert not default_seeds & {c.seed for c in clips}          # disjoint from default plan seeds
    fx, px, el, az = ds.camera_K()[0, 0], [], [], []
    for c in clips:
        clip = ds.generate_clip(c)
        px.append(ds.AIRCRAFT["iris"].span_m * fx / clip.range_m)
        el.append(clip.meta["el0_deg"])
        az.append(clip.meta["az0_deg"])
    px = np.concatenate(px)
    assert px.min() >= 200 and px.max() >= 1000                 # much larger than default plan (max ~265 px)
    assert np.percentile(px, 50) > 400
    assert max(map(abs, el)) <= 14 and max(map(abs, az)) <= 16  # small offsets around directly behind
    for c in clips:
        if c.view == "rearclosecenter":                          # zero offset: exact zero azimuth/elevation without oscillation
            clip = ds.generate_clip(c)
            assert clip.meta["az0_deg"] == 0 and clip.meta["el0_deg"] == 0
            rel = clip.cam_pos - clip.ac_pos
            el_t = np.degrees(np.arcsin(rel[:, 2] / np.linalg.norm(rel, axis=1)))
            assert np.abs(el_t).max() < 1.0


def test_default_views_unchanged_by_close_fields():
    for name in ds.DEFAULT_PLAN:
        v = ds.VIEWS[name]
        assert v.px_range == (12.0, 260.0) and v.r_min_m is None and v.track_err == 0.4
