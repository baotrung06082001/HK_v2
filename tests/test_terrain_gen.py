"""Tests for sim/terrain_gen.py: continuous noise, layout (water/roads/clearings), textures, OBJ meshes, model/world SDF."""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sim import terrain_gen as tg

SPEC = tg.TerrainSpec(seed=3, half_m=1000.0, tile_m=500.0, inner_half_m=500.0, res_inner=2.0, res_outer=4.0,
                      grid_m=4.0, r3d_m=700.0, tree_spacing_m=10.0)
PATH = np.c_[np.linspace(0, 900, 50), np.zeros(50)]


@pytest.fixture(scope="module")
def lay():
    return tg.build_layout(SPEC, [PATH])


def test_noise_deterministic_continuous_range():
    x = np.linspace(-50, 50, 2001)
    a = tg.fbm(x, np.zeros_like(x), 20.0, 4, 1)
    assert np.array_equal(a, tg.fbm(x, np.zeros_like(x), 20.0, 4, 1))
    assert a.min() >= 0 and a.max() <= 1
    assert np.max(np.abs(np.diff(a))) < 0.05                  # continuous (0.05 m step)
    assert not np.array_equal(a, tg.fbm(x, np.zeros_like(x), 20.0, 4, 2))


def test_tiles_and_resolution():
    assert SPEC.n_tiles == 4
    assert SPEC.tile_bounds(0, 0) == (-1000.0, -1000.0, -500.0, -500.0)
    assert SPEC.tile_res(1, 1) == 2.0 and SPEC.tile_res(0, 0) == 4.0
    X, Y = tg.tile_xy(SPEC, 1, 2)
    assert X.shape == (250, 250) and X[0, 0] < X[0, 1] and Y[0, 0] > Y[1, 0]       # row 0 = North
    assert abs(X[0, 0] - (-500 + 1.0)) < 1e-9 and abs(Y[0, 0] - (500 - 1.0)) < 1e-9


def test_layout_rules(lay):
    t = lay.trees
    assert len(t) > 100 and len(lay.houses) > 5
    assert np.all(np.hypot(t[:, 0], t[:, 1]) < SPEC.r3d_m)
    assert not np.any(lay.in_facility(t[:, 0], t[:, 1], SPEC.facility_margin_m))
    assert np.all(lay.sample(lay.road_sd, t[:, 0], t[:, 1]) > 2.5)
    assert np.all(lay.sample(lay.water_sd, t[:, 0], t[:, 1]) > 2.5)
    assert np.all(lay.sample(lay.path_d, t[:, 0], t[:, 1]) > SPEC.path_clear_m - SPEC.grid_m)
    hx = np.array([[h.x, h.y] for h in lay.houses])
    assert not np.any(lay.in_facility(hx[:, 0], hx[:, 1], SPEC.facility_margin_m))
    # scenario path is paved road
    assert np.all(lay.sample(lay.road_sd, PATH[5:-5, 0], PATH[5:-5, 1]) < 0)
    assert (lay.water_sd < 0).mean() > 0.005                      # water present
    assert lay.sample(lay.water_sd, np.zeros(1), np.zeros(1))[0] > 150
    assert np.all(lay.sample(lay.forest, np.zeros(1), np.zeros(1)) < SPEC.forest_thr)


def test_layout_deterministic():
    a, b = tg.build_layout(SPEC, [PATH]), tg.build_layout(SPEC, [PATH])
    assert np.array_equal(a.trees, b.trees) and len(a.houses) == len(b.houses)
    assert not np.array_equal(a.trees[:50], tg.build_layout(tg.TerrainSpec(**{**SPEC.__dict__, "seed": 4}), [PATH]).trees[:50])


def test_render_tile(lay):
    img = tg.render_tile(lay, 1, 1)
    assert img.shape == (250, 250, 3) and img.dtype == np.uint8
    assert 30 < img.mean() < 200 and img.std() > 5
    # BASE pad (|x|<150, |y|<100) concrete color in NE corner of tile (1,1) near Origin
    X, Y = tg.tile_xy(SPEC, 1, 1)
    m = (np.abs(X) < 140) & (np.abs(Y) < 90)
    assert np.allclose(img[m].mean(0) / 255, tg.C_CONCRETE, atol=0.03)
    # asphalt road along East axis
    X, Y = tg.tile_xy(SPEC, 2, 1)
    m = (np.abs(Y) < 1.5) & (X > 200) & (X < 480)
    assert np.allclose(img_c := tg.render_tile(lay, 2, 1)[m].mean(0) / 255, tg.C_ASPHALT, atol=0.06), img_c


def test_obj_writer_and_objects(lay, tmp_path):
    w = tg.tile_objects(lay, 1, 1)
    assert w.n_tris > 100
    p = tmp_path / "o.obj"
    w.write(p, "m.mtl")
    nv = sum(1 for ln in p.read_text().splitlines() if ln.startswith("v "))
    idx = [int(t.split("//")[0]) for ln in p.read_text().splitlines() if ln.startswith("f ") for t in ln.split()[1:]]
    assert max(idx) == nv and min(idx) == 1
    mats = {ln.split()[1] for ln in p.read_text().splitlines() if ln.startswith("usemtl")}
    assert mats <= {ln.split()[1] for ln in tg.mtl_text().splitlines() if ln.startswith("newmtl")}
    hs = tg.House(0, 0, 10, 6, 3, 0.3, 0, 0)
    w2 = tg.ObjWriter()
    tg.add_house(w2, hs)
    z = np.array(w2.v)[:, 2]
    assert z.min() == 0 and abs(z.max() - (3 + 0.35 * 6)) < 1e-9
    n = np.array(w2.vn)
    assert np.all(np.abs(np.linalg.norm(n, axis=1) - 1) < 1e-3)
    w3 = tg.ObjWriter()
    tg.add_tree(w3, 5, 5, 10, 2, 0, 0)
    tg.add_tree(w3, 5, 5, 10, 2, 1, 0)
    assert np.array(w3.v)[:, 2].max() == 10


def test_ground_obj_uv():
    obj, mtl = tg.ground_obj(SPEC, 0, 1, "../textures/t.jpg")
    vs = [list(map(float, ln.split()[1:])) for ln in obj.splitlines() if ln.startswith("v ")]
    vt = [list(map(float, ln.split()[1:])) for ln in obj.splitlines() if ln.startswith("vt ")]
    assert vs[0][:2] == [-1000, -500] and vt[0] == [0, 0]          # South-West <-> UV (0,0)
    assert vs[2][:2] == [-500, 0] and vt[2] == [1, 1]
    assert "map_Kd ../textures/t.jpg" in mtl


def test_model_and_world_sdf(tmp_path):
    s = tg.model_sdf(SPEC, [(0, 0), (1, 1)], [(1, 1)], tmp_path)
    m = ET.fromstring(s).find("model")
    names = [v.get("name") for v in m.find("link").findall("visual")]
    assert names == ["ground_0_0", "ground_1_1", "obj_1_1", "outer"]
    chase = (Path(__file__).resolve().parents[1] / "sim" / "gazebo" / "worlds" / "chase.sdf").read_text()
    w = tg.terrain_world(chase, tmp_path)
    wr = ET.fromstring(w).find("world")
    g = [x for x in wr.findall("model") if x.get("name") == "ground"][0]
    assert g.find("link/visual") is None and g.find("link/collision") is not None
    inc = wr.findall("include")
    assert any(i.findtext("name") == "terrain" and i.findtext("uri").startswith("file:///") for i in inc)
    assert len(wr.findall("model")) == len(ET.fromstring(chase).find("world").findall("model"))
