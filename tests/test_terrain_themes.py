"""Tests for sim/terrain_themes.py: hills <= 50 m and flat at BASE/roads; structures stay clear of scenario paths and BASE."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from sim import terrain_gen as tg
from sim import terrain_themes as th

BASE = dict(half_m=1600.0, tile_m=800.0, inner_half_m=800.0, res_inner=2.0, res_outer=4.0, grid_m=4.0,
            r3d_m=1400.0, tree_spacing_m=12.0)
PATH = np.c_[np.linspace(0, 1500, 400), np.linspace(0, 400, 400)]


@pytest.fixture(scope="module", params=["hills", "urban", "industrial", "military"])
def lay(request):
    return tg.build_layout(tg.TerrainSpec(seed=2, theme=request.param, **BASE), [PATH])


def _verts(lay):
    out = []
    for i in range(lay.spec.n_tiles):
        for j in range(lay.spec.n_tiles):
            out += tg.tile_objects(lay, i, j).v
    return np.array(out)


def test_seed_themes():
    assert th.SEED_THEMES == {1: "rural", 2: "hills", 3: "urban", 4: "industrial", 5: "military"}


def test_height_limits(lay):
    z = _verts(lay)[:, 2]
    assert z.min() >= 0 and z.max() <= 50.0
    if lay.spec.theme == "hills":
        assert 20.0 < lay.height.max() <= th.HILL_MAX_M
    else:
        assert lay.height is None and len(lay.props) > 100


def test_path_and_base_stay_clear(lay):
    if lay.height is not None:
        assert lay.sample(lay.height, PATH[:, 0], PATH[:, 1]).max() < 0.05
        x, y = np.meshgrid(np.linspace(-150, 150, 31), np.linspace(-100, 100, 21))
        assert lay.sample(lay.height, x, y).max() < 0.05
    if lay.spec.theme == "military":                     # decorated BASE compound: keep clear around control tower
        V3 = _verts(lay)
        near = lay.in_facility(V3[:, 0], V3[:, 1])
        assert near.sum() > 1000 and V3[near, 2].max() <= 18.0
        assert not np.any(np.maximum(np.abs(V3[:, 0]), np.abs(V3[:, 1])) < 13.0)
        for e, n, we, wn, _ in th.WORKSHOPS:             # 5 fixed world workshops, exempt from path clearance check
            V3 = V3[~((np.abs(V3[:, 0] - e) < we / 2 + 2.5) & (np.abs(V3[:, 1] - n) < wn / 2 + 2.5))]
        V = V3[:, :2]
    else:
        V = _verts(lay)[:, :2]
        assert not np.any(lay.in_facility(V[:, 0], V[:, 1], 20.0))
    d = np.sqrt(((V[:, None, 0] - PATH[None, ::4, 0]) ** 2 + (V[:, None, 1] - PATH[None, ::4, 1]) ** 2)).min(1) \
        if len(V) < 100000 else lay.sample(lay.path_d, V[:, 0], V[:, 1])
    assert d.min() > 10.0


def test_render_and_height_mesh(lay):
    img = tg.render_tile(lay, 1, 2)
    assert img.dtype == np.uint8 and img.std() > 5
    mats = {ln.split()[1] for ln in tg.mtl_text().splitlines() if ln.startswith("newmtl")}
    assert set(tg.tile_objects(lay, 1, 1).faces) <= mats
    if lay.height is not None:
        obj = tg.height_obj(lay, 1, 2).splitlines()
        n = sum(ln.startswith("v ") for ln in obj)
        assert n == 41 * 41 and sum(ln.startswith("f ") for ln in obj) == 2 * 40 * 40
        assert sum(ln.startswith("vt ") for ln in obj) == n == sum(ln.startswith("vn ") for ln in obj)


# ------------------------------------------------------------------ control tower at BASE
def _world(pose="5 5 0.195 0 0 90", model="iris_fixed_cam"):
    chase = (Path(__file__).resolve().parents[1] / "sim" / "gazebo" / "worlds" / "chase.sdf").read_text()
    return chase.replace("5 5 0.195 0 0 90", pose).replace("model://iris_fixed_cam", f"model://{model}")


def _parse(w):
    world = ET.fromstring(w).find("world")
    base = [m for m in world.findall("model") if m.get("name") == "BASE"]
    drone = [i for i in world.findall("include") if "fixed_cam" in i.findtext("uri")]
    assert len(base) == 1 and len(drone) == 1
    return base[0], [float(v) for v in drone[0].findtext("pose").split()]


@pytest.mark.parametrize("model", ["iris_fixed_cam", "ksisr_fixed_cam"])
def test_tower_world_puts_drone_on_deck(model):
    base, pose = _parse(th.tower_world(_world(model=model)))
    assert pose[:2] == [5, 5] and abs(pose[2] - (th.TOWER_DECK_M + 0.195)) < 1e-6
    deck = base.find("link/collision[@name='deck_col']")
    z = float(deck.findtext("pose").split()[2])
    size = [float(v) for v in deck.findtext("geometry/box/size").split()]
    assert abs(z + size[2] / 2 - th.TOWER_DECK_M) < 1e-6 and size[0] / 2 > 5 + 1
    names = [e.get("name") for e in base.find("link")]
    assert len(names) == len(set(names))                      # Gazebo requires unique names


def test_tower_world_far_start_stays_on_ground():
    _, pose = _parse(th.tower_world(_world(pose="500 -250 0.195 0 0 90")))
    assert pose[2] == 0.195


def test_terrain_world_uses_tower_only_for_military(tmp_path):
    for theme, lifted in (("military", True), ("urban", False)):
        d = tmp_path / theme
        d.mkdir()
        (d / "terrain.json").write_text(json.dumps({"spec": {"theme": theme}}))
        _, pose = _parse(tg.terrain_world(_world(), d))
        assert (pose[2] > 1.0) is lifted


# ------------------------------------------------------------------ military_base
def test_workshops_match_chase_world():
    world = ET.fromstring(_world()).find("world")
    for i, (e, n, we, wn, h) in enumerate(th.WORKSHOPS, 1):
        m = world.find(f"model[@name='workshop_{i}']")
        assert [float(v) for v in m.findtext("pose").split()][:2] == [e, n]
        assert [float(v) for v in m.findtext("link/collision/geometry/box/size").split()] == [we, wn, h]


def test_tower_world_hides_plain_boxes_but_keeps_collision():
    world = ET.fromstring(th.tower_world(_world())).find("world")
    assert world.find("model[@name='facility_ground']/link/visual") is None
    for i in range(1, 6):
        m = world.find(f"model[@name='workshop_{i}']")
        assert m.find("link/visual") is None and m.find("link/collision") is not None
    assert world.find("model[@name='ground']/link/visual") is not None      # other models preserved


def test_mesh_normals_point_outward():
    from sim import military_base as mb
    m = mb.Mesh()
    m.box("metal", 3, -2, 1, 4, 6, 2, yaw=0.4)
    m.tube("metal", (0, 0, 0), (1, 2, 3), 0.5)
    m.loft("metal", [(-2, 0.5, 0.5, 1), (2, 1.0, 1.0, 1)])
    assert len(m.t) > 40
    box = [tri for _, tri in m.t[:12]]
    for tri in box:
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        assert np.dot(n, tri.mean(0) - (3, -2, 2)) > 0


def test_models_sit_on_ground_and_use_known_materials():
    from sim import military_base as mb
    mats = {ln.split()[1] for ln in tg.mtl_text().splitlines() if ln.startswith("newmtl")}
    models = [mb.fighter(), mb.delta_fighter(), mb.ucav(), mb.transport(), mb.transport(True), mb.attack_helicopter(),
              mb.utility_helicopter(), mb.tank(), mb.truck("cargo"), mb.truck("fuel"), mb.truck("fire"), mb.jeep(),
              mb.sam_launcher(), mb.watchtower(), mb.floodlight(), mb.flagpole(), mb.windsock(), mb.sandbags(),
              mb.barrier(), mb.crates(), mb.tent(), mb.container("rust"), mb.building(14, 8, 7.5), mb.barracks(),
              mb.shelter(), mb.hangar(), mb.radar_dish(), mb.radome(), mb.fuel_tank(), mb.fence(), mb.light("red"),
              mb.approach_bar()]
    for m in models:
        lo, hi = m.bounds()
        assert -0.05 <= lo[2] <= 0.05 and hi[2] <= 25.0, m.name
        assert {mat for mat, _ in m.t} <= mats, m.name
    # aircraft shelter is wide and tall enough for a fighter inside
    f, s = mb.fighter().bounds(), mb.shelter().bounds()
    assert f[1][0] < s[1][0] - 3 and f[1][2] < 8.0


def test_military_airfield_has_no_trees():
    from types import SimpleNamespace
    t = np.array([[0.0, 0, 8, 3, 0, 0], [900.0, 700, 8, 3, 0, 0], [1105.0, 0, 8, 3, 0, 0], [2000.0, 0, 8, 3, 0, 0]])
    lay = SimpleNamespace(spec=SimpleNamespace(theme="military"), trees=t, props=[], paint=[])
    th.clear_trees(lay)
    assert lay.trees[:, 0].tolist() == [2000.0]
