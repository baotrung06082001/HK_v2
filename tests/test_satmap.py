"""Tests for sim/satmap.py: Web Mercator / quadkey / URL math, tile cache mosaicking, OSM -> ENU parsing, and OSM layout."""
import math
from pathlib import Path

import numpy as np
import pytest

from core.geo import GeoFrame, Origin
from sim import satmap as sm
from sim import terrain_gen as tg

FR = GeoFrame(Origin(36.6372, 127.4897, 0.0))


def test_mercator_roundtrip_and_scale():
    x, y = sm.lonlat_to_px(0.0, 0.0, 0)
    assert abs(x - 128) < 1e-9 and abs(y - 128) < 1e-9
    lon, lat = 127.4897, 36.6372
    gx, gy = sm.lonlat_to_px(lon, lat, 17)
    lo, la = sm.px_to_lonlat(gx, gy, 17)
    assert abs(lo - lon) < 1e-9 and abs(la - lat) < 1e-9
    assert abs(sm.m_per_px(0.0, 0) - 156543.034) < 0.01
    assert 0.47 < sm.m_per_px(lat, 18) < 0.49
    # 1 px East at z18 ~= m_per_px meters in ENU
    lo2, _ = sm.px_to_lonlat(gx * 2 + 1, gy * 2, 18)
    e = FR.geodetic_to_enu(lat, lo2, 0.0)
    assert abs(e[0] - sm.m_per_px(lat, 18)) < 0.01


def test_quadkey_url_and_tiles():
    assert sm.quadkey(3, 5, 3) == "213"                        # Bing Maps reference example
    assert sm.tile_url("esri", 1, 2, 3).endswith("/tile/3/2/1")
    assert "a213.jpeg" in sm.tile_url("bing", 3, 5, 3)
    with pytest.raises(ValueError, match="API key"):
        sm.tile_url("vworld", 1, 2, 3)
    assert "/KEY/Satellite/3/2/1.jpeg" in sm.tile_url("vworld", 1, 2, 3, key="KEY")
    t = sm.tiles_for_lonlat_box(127.48, 36.63, 127.50, 36.64, 17)
    xs, ys = {a for a, _ in t}, {b for _, b in t}
    assert len(t) == len(xs) * len(ys) and 7 <= len(xs) <= 9


def test_mosaic_sample_from_cache(tmp_path):
    import cv2
    z, tx, ty = 10, 5, 7
    for k, col in enumerate(((255, 0, 0), (0, 0, 255))):          # BGR: left tile blue, right tile red
        p = sm.tile_path("esri", tx + k, ty, z, tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), np.full((256, 256, 3), col, np.uint8))
    gx = np.array([[tx * 256 + 100.0, (tx + 1) * 256 + 100.0]])
    gy = np.full_like(gx, ty * 256 + 128.0)
    img, miss = sm.mosaic_sample("esri", z, gx, gy, tmp_path)
    assert miss == 0 and img[0, 0, 2] > 200 and img[0, 1, 0] > 200        # RGB: left blue, right red
    _, miss = sm.mosaic_sample("esri", z, gx, gy + 256, tmp_path)
    assert miss == 2
    # Parent zoom (z - 1) fallback fills missing tiles seamlessly
    for px in {tx >> 1, (tx + 1) >> 1}:
        pp = sm.tile_path("esri", px, (ty + 1) >> 1, z - 1, tmp_path)
        pp.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(pp), np.full((256, 256, 3), (0, 255, 0), np.uint8))  # green BGR
    img_fb, miss_fb = sm.mosaic_sample("esri", z, gx, gy + 256, tmp_path)
    assert miss_fb == 0 and img_fb[0, 0, 1] > 200 and img_fb[0, 1, 1] > 200


def test_enu_grid_to_lonlat_matches_exact():
    X, Y = np.meshgrid(np.linspace(-1000, 0, 37), np.linspace(500, -500, 41))
    lon, lat = sm.enu_grid_to_lonlat(FR, X, Y, step=8)
    la, lo, _ = FR.enu_to_geodetic(np.stack([X, Y, np.zeros_like(X)], -1))
    m = 111_000.0
    assert np.max(np.abs(lat - la)) * m < 0.05 and np.max(np.abs(lon - lo)) * m * math.cos(math.radians(36.6)) < 0.05


def _ll(e, n):
    la, lo, _ = FR.enu_to_geodetic(np.array([e, n, 0.0]))
    return {"lat": float(la), "lon": float(lo)}


def _sq(cx, cy, h):
    return [_ll(cx - h, cy - h), _ll(cx + h, cy - h), _ll(cx + h, cy + h), _ll(cx - h, cy + h), _ll(cx - h, cy - h)]


DATA = {"elements": [
    {"type": "way", "tags": {"building": "house", "building:levels": "2"}, "geometry": _sq(400, 300, 6)},
    {"type": "way", "tags": {"building": "yes"}, "geometry": _sq(20, 20, 5)},              # inside BASE compound -> excluded
    {"type": "relation", "tags": {"landuse": "forest"}, "members": [
        {"role": "outer", "geometry": _sq(-300, -300, 120)}, {"role": "inner", "geometry": _sq(-300, -300, 40)}]},
    {"type": "way", "tags": {"natural": "water"}, "geometry": _sq(300, -300, 60)},
    {"type": "way", "tags": {"highway": "primary"}, "geometry": [_ll(-450, 200), _ll(450, 200)]},
]}


def test_osm_features_and_layout():
    f = sm.osm_features(DATA, FR)
    assert len(f["buildings"]) == 2 and abs(f["buildings"][0][1] - 7.0) < 1e-9
    poly = f["buildings"][0][0]
    assert np.allclose(poly.mean(0), [400, 300], atol=3.0)
    assert len(f["forest"]) == 1 and len(f["forest"][0][1]) == 1 and len(f["water"]) == 1
    assert f["roads"][0][1] == 14.0
    spec = tg.TerrainSpec(seed=1, half_m=500.0, tile_m=500.0, inner_half_m=500.0, res_inner=2.0, grid_m=2.0,
                          r3d_m=500.0, tree_spacing_m=8.0, sparse_tree_p=0.0)
    lay = sm.build_layout_osm(spec, f)
    t = lay.trees
    assert len(t) > 50
    assert np.all((np.abs(t[:, 0] + 300) < 125) & (np.abs(t[:, 1] + 300) < 125))       # only inside forest
    assert not np.any((np.abs(t[:, 0] + 300) < 35) & (np.abs(t[:, 1] + 300) < 35))      # outside inner clearing
    assert lay.sample(lay.water_sd, np.array([300.0]), np.array([-300.0]))[0] < 0
    assert lay.sample(lay.road_sd, np.array([0.0]), np.array([200.0]))[0] < 0
    assert len(lay.buildings) == 1                                                       # building inside BASE excluded


def test_triangulate_concave_and_building():
    L = np.array([[0, 0], [4, 0], [4, 1], [1, 1], [1, 3], [0, 3]], float)
    tris = tg.triangulate(L)
    area = sum(abs(np.cross(L[b] - L[a], L[c] - L[a])) / 2 for a, b, c in tris)
    assert len(tris) == 4 and abs(area - 6.0) < 1e-9
    w = tg.ObjWriter()
    tg.add_building(w, np.vstack([L, L[:1]]), 9.0)
    z = np.array(w.v)[:, 2]
    assert z.min() == 0 and z.max() == 9.0 and w.n_tris == 6 * 2 + 4


def test_registration_offset_recovers_shift():
    import cv2
    rng = np.random.default_rng(0)
    res, x0, y1 = 0.5, -200.0, 200.0
    img = np.full((800, 800), 90, np.uint8)
    polys = []
    for _ in range(60):
        c = rng.uniform(-170, 170, 2)
        w, h = rng.uniform(6, 14, 2)
        P = np.array([[c[0] - w, c[1] - h], [c[0] + w, c[1] - h], [c[0] + w, c[1] + h], [c[0] - w, c[1] + h]]) / 2 + c / 2
        polys.append(P)
        Q = P + [3.0, -4.0]                                        # roof in imagery shifted (+3, -4) m relative to OSM
        px = np.stack([(Q[:, 0] - x0) / res - 0.5, (y1 - Q[:, 1]) / res - 0.5], 1)
        cv2.fillPoly(img, [np.round(px * 16).astype(np.int32)], int(rng.integers(160, 230)), cv2.LINE_8, 4)
    r = sm.registration_offset(img, x0, y1, res, polys, search_m=6)
    assert (r["dx"], r["dy"]) == (3.0, -4.0) and r["score"] > 1.5 * r["score0"]
    f = sm.shift_features({"buildings": [(polys[0], 5.0)], "forest": [], "water": [], "roads": []}, 1.0, 2.0)
    assert np.allclose(f["buildings"][0][0], polys[0] + [1, 2])
