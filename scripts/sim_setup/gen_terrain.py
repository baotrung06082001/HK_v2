#!/usr/bin/env python3
"""scripts/sim_setup/gen_terrain.py — build procedural or satellite Gazebo terrain models (sim/terrain_gen.py) for the chase world.

    "Drone Detection/.venv/bin/python" scripts/sim_setup/gen_terrain.py --seed 1
      -> sim/gazebo/generated/terrain_proc_s1/{model.sdf, model.config, terrain.json, meshes/*.obj|mtl|jpg}

Ground trajectories from all scenarios (configs/scenarios*/*.yaml, altitude ~0) are paved as asphalt roads clear of 3D objects.
Usage: scripts/sim_setup/run_chase_sim.sh --terrain proc:1 (or a model directory path). Generated assets under generated/
are untracked (~200-400 MB, reproducible on demand).

Real satellite map (sim/satmap.py): downloads satellite imagery around BASE + OSM buildings/forest/water/roads:
    ... gen_terrain.py --sat esri --lat 36.6372 --lon 127.4897      (google | bing | vworld; vworld needs --key / VWORLD_KEY)
      -> sim/gazebo/generated/terrain_sat_esri_36.63720_127.48970/
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sim import terrain_gen as tg  # noqa: E402
from sim.terrain_themes import SEED_THEMES, THEMES  # noqa: E402

_LAY = None
_MESH = None
_SAT = None             # (provider, frame, z_inner, z_outer) when using satellite imagery
_SPEC = None


def scenario_ground_paths(step_m: float = 5.0):
    import yaml
    from sim.scenario import Scenario, simulate_for
    out = []
    for f in sorted(glob.glob(str(ROOT / "configs" / "scenarios*" / "*.yaml"))):
        t = simulate_for(Scenario.from_dict(yaml.safe_load(open(f))))
        if np.max(np.abs(t.pU_m)) > 1.0:            # aerial target: no ground road needed
            continue
        p = np.c_[t.pE_m, t.pN_m]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        k = np.searchsorted(s, np.arange(0, s[-1], step_m))
        out.append((Path(f).stem, p[np.r_[k, len(p) - 1]]))
    return out


def _tex(ij):
    """Generate texture and ground quad for tile (i, j) from satellite mosaic or procedural renderer."""
    import cv2
    i, j = ij
    spec = _SPEC
    if _SAT is None:
        img, miss = tg.render_tile(_LAY, i, j), 0
    else:
        from sim import satmap as sm
        prov, frame, zi, zo = _SAT
        X, Y = tg.tile_xy(spec, i, j)
        lon, lat = sm.enu_grid_to_lonlat(frame, X, Y)
        z = zi if spec.tile_res(i, j) == spec.res_inner else zo
        gx, gy = sm.lonlat_to_px(lon, lat, z)
        img, miss = sm.mosaic_sample(prov, z, gx, gy)
    tex = f"tile_{i}_{j}.jpg"
    cv2.imwrite(str(_MESH / tex), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    obj, mtl = tg.ground_obj(spec, i, j, tex)
    if _SAT is None and _LAY.height is not None:
        obj = tg.height_obj(_LAY, i, j)
    (_MESH / f"ground_{i}_{j}.obj").write_text(obj)
    (_MESH / f"ground_{i}_{j}.mtl").write_text(mtl)
    return i, j, img.shape[0], float(img.mean()), miss


def _obj(ij):
    """Build 3D object mesh for tile (i, j) (satellite mode samples OSM roof colors from tile texture)."""
    import cv2
    i, j = ij
    img = None
    if _SAT is not None:
        img = cv2.cvtColor(cv2.imread(str(_MESH / f"tile_{i}_{j}.jpg")), cv2.COLOR_BGR2RGB)
    w = tg.tile_objects(_LAY, i, j, img)
    if w.n_tris:
        w.write(_MESH / f"obj_{i}_{j}.obj", "objects.mtl")
    return w.n_tris


def inner_gray(spec, mesh: Path) -> np.ndarray:
    """Stitch inner tiles (+/-inner_half_m, res_inner) into a single grayscale mosaic (row 0 = North)."""
    import cv2
    k = int(round(spec.inner_half_m / spec.tile_m))
    c0 = spec.n_tiles // 2 - k
    n = int(round(spec.tile_m / spec.res_inner))
    big = np.zeros((2 * k * n, 2 * k * n), np.uint8)
    for i in range(c0, c0 + 2 * k):
        for j in range(c0, c0 + 2 * k):
            big[(c0 + 2 * k - 1 - j) * n:(c0 + 2 * k - j) * n, (i - c0) * n:(i - c0 + 1) * n] = \
                cv2.imread(str(mesh / f"tile_{i}_{j}.jpg"), cv2.IMREAD_GRAYSCALE)
    return big


def main(argv=None) -> int:
    global _LAY, _MESH, _SPEC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="")
    ap.add_argument("--theme", default="", choices=("",) + THEMES,
                    help="procedural theme (default by seed: " + str(SEED_THEMES) + ")")
    ap.add_argument("--r3d", type=float, default=tg.TerrainSpec.r3d_m, help="radius containing 3D objects [m]")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--sat", default="", help="real map source: esri | google | bing | vworld (empty = procedural)")
    ap.add_argument("--lat", type=float, default=None, help="BASE latitude (default configs/origin.json)")
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--key", default="", help="API key (vworld; or env VWORLD_KEY)")
    ap.add_argument("--half-m", type=float, default=None, help="map radius in meters (default 5000 for --sat, 4000 procedural)")
    ap.add_argument("--inner-half-m", type=float, default=2000.0, help="high-res core radius in meters (default 2000)")
    ap.add_argument("--z-inner", type=int, default=19, help="satellite zoom for inner core (default 19, ~0.24 m/px)")
    ap.add_argument("--z-outer", type=int, default=18, help="satellite zoom for outer ring (default 18, ~0.48 m/px)")
    ap.add_argument("--res-inner", type=float, default=None, help="inner ENU tile m/px (default 0.25 for z>=19 else 0.5)")
    ap.add_argument("--res-outer", type=float, default=None, help="outer ENU tile m/px (default 0.5 for z>=18 else 1.0)")
    ap.add_argument("--fetch-workers", type=int, default=10, help="parallel HTTP tile download threads (default 10)")
    ap.add_argument("--no-osm", action="store_true", help="real map without OSM 3D objects")
    ap.add_argument("--no-register", action="store_true", help="skip automatic OSM-to-imagery alignment")
    a = ap.parse_args(argv)
    t0 = time.time()
    paths = scenario_ground_paths()
    meta_extra = {}
    if not a.sat:
        kw = dict(seed=a.seed, r3d_m=a.r3d, theme=a.theme or SEED_THEMES.get(a.seed, "rural"))
        if a.half_m is not None:
            kw["half_m"] = a.half_m
        spec = tg.TerrainSpec(**kw)
        out = Path(a.out) if a.out else ROOT / "sim" / "gazebo" / "generated" / f"terrain_proc_s{a.seed}"
        _LAY = tg.build_layout(spec, [p for _, p in paths])
        _SPEC = spec
        tex_res = None
    else:
        global _SAT
        import os
        import cv2
        from core.geo import GeoFrame, Origin
        from sim import satmap as sm
        if a.sat not in sm.PROVIDERS:
            ap.error(f"--sat ∈ {tuple(sm.PROVIDERS)}")
        o = json.loads((ROOT / "configs" / "origin.json").read_text())
        lat = o["lat_deg"] if a.lat is None else a.lat
        lon = o["lon_deg"] if a.lon is None else a.lon
        key = a.key or os.environ.get(sm.PROVIDERS[a.sat].get("key_env", "") or "_", "")
        half_m = 5000.0 if a.half_m is None else a.half_m
        inner_half_m = min(a.inner_half_m, half_m)
        zi = min(a.z_inner, sm.PROVIDERS[a.sat]["zmax"])
        zo = min(a.z_outer, sm.PROVIDERS[a.sat]["zmax"])
        res_inner = a.res_inner if a.res_inner is not None else (0.25 if zi >= 19 else 0.5)
        res_outer = a.res_outer if a.res_outer is not None else (0.5 if zo >= 18 else 1.0)
        spec = tg.TerrainSpec(seed=a.seed, half_m=half_m, inner_half_m=inner_half_m,
                              res_inner=res_inner, res_outer=res_outer, r3d_m=a.r3d, sparse_tree_p=0.0)
        out = Path(a.out) if a.out else ROOT / "sim" / "gazebo" / "generated" / f"terrain_sat_{a.sat}_{lat:.5f}_{lon:.5f}"
        frame = GeoFrame(Origin(lat, lon, 0.0))
        corners = []
        inner_la_lo = None
        for idx, (half, z) in enumerate(((spec.inner_half_m, zi), (spec.half_m, zo))):
            c = np.array([[-half, -half, 0], [half, half, 0], [-half, half, 0], [half, -half, 0]], float) * 1.02
            la, lo, _ = frame.enu_to_geodetic(c)
            tiles = sm.tiles_for_lonlat_box(lo.min(), la.min(), lo.max(), la.max(), z)
            if idx == 0:
                inner_la_lo = (la, lo)
            elif inner_la_lo is not None and spec.inner_half_m < spec.half_m and spec.res_inner != spec.res_outer:
                # Skip outer-zoom tiles strictly inside the high-res core (keep a 2-tile border for interpolation)
                ila, ilo = inner_la_lo
                in_t = sm.tiles_for_lonlat_box(ilo.min(), ila.min(), ilo.max(), ila.max(), z)
                if in_t:
                    ix0, ix1 = min(t[0] for t in in_t), max(t[0] for t in in_t)
                    iy0, iy1 = min(t[1] for t in in_t), max(t[1] for t in in_t)
                    tiles = [t for t in tiles if not (ix0 + 2 <= t[0] <= ix1 - 2 and iy0 + 2 <= t[1] <= iy1 - 2)]
            print(f"[terrain] {sm.PROVIDERS[a.sat]['label']}: z{z} {len(tiles)} tile ({sm.m_per_px(lat, z):.2f} m/px)",
                  flush=True)
            st = sm.fetch_tiles(a.sat, tiles, z, key, workers=a.fetch_workers, log=lambda m: print(m, flush=True))
            print(f"[terrain] z{z}: {st}", flush=True)
            meta_extra[f"z{z}"] = st
            if st["failed"] > 0 and z > 1:
                missing_t = [t for t in tiles if not sm.tile_path(a.sat, t[0], t[1], z).exists()]
                parents = sorted({(x >> 1, y >> 1) for x, y in missing_t})
                print(f"[terrain] z{z} fallback: fetching {len(parents)} parent tiles at z{z - 1}", flush=True)
                st_fb = sm.fetch_tiles(a.sat, parents, z - 1, key, workers=a.fetch_workers, log=lambda m: print(m, flush=True))
                print(f"[terrain] z{z - 1} fallback: {st_fb}", flush=True)
                meta_extra[f"z{z}_fallback_z{z - 1}"] = st_fb
            corners.append((la, lo))
        if a.no_osm:
            feats = {"buildings": [], "forest": [], "water": [], "roads": []}
        else:
            la, lo = corners[-1]
            data = sm.fetch_osm(la.min(), lo.min(), la.max(), lo.max(),
                                sm.CACHE / "osm" / f"{lat:.5f}_{lon:.5f}_{spec.half_m:.0f}.json",
                                log=lambda m: print(m, flush=True))
            feats = sm.osm_features(data, frame)
        print(f"[terrain] OSM: {len(feats['buildings'])} buildings, {len(feats['forest'])} forests, {len(feats['water'])} water, "
              f"{len(feats['roads'])} roads", flush=True)
        _SAT, _SPEC = (a.sat, frame, zi, zo), spec
        _MESH = out / "meshes"
        _MESH.mkdir(parents=True, exist_ok=True)
        with mp.get_context("fork").Pool(a.workers) as pool:
            tex_res = pool.map(_tex, [(i, j) for i in range(spec.n_tiles) for j in range(spec.n_tiles)])
        reg = {"dx": 0.0, "dy": 0.0, "applied": False}
        low = [p for p, h in feats["buildings"] if h <= 10 and np.max(np.abs(p)) < spec.inner_half_m - 50 and
               60 < abs(0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])) < 3000]
        if len(low) >= 100 and not a.no_register:
            gray = inner_gray(spec, _MESH)
            reg_res = spec.res_inner
            if reg_res < 0.4:
                gray = cv2.resize(gray, (gray.shape[1] // 2, gray.shape[0] // 2), interpolation=cv2.INTER_AREA)
                reg_res *= 2.0
            reg = sm.registration_offset(gray, -spec.inner_half_m, spec.inner_half_m, reg_res, low)
            reg["applied"] = reg["score"] > 1.02 * reg["score0"]
            if reg["applied"]:
                feats = sm.shift_features(feats, reg["dx"], reg["dy"])
            print(f"[terrain] OSM-to-imagery alignment ({reg['n']} low buildings): shift ({reg['dx']:+.0f}, {reg['dy']:+.0f}) m, "
                  f"score {reg['score0']:.2f} -> {reg['score']:.2f} (median {reg['median']:.2f}), "
                  f"{'APPLIED' if reg['applied'] else 'skipped'}", flush=True)
        meta_extra["osm_registration"] = reg
        _LAY = sm.build_layout_osm(spec, feats, [p for _, p in paths])
        meta_extra.update({"source": "satellite", "provider": a.sat, "lat": lat, "lon": lon, "z_inner": zi, "z_outer": zo,
                           "attribution": sm.PROVIDERS[a.sat]["attribution"] +
                           ("" if a.no_osm else "; © OpenStreetMap contributors (ODbL)"),
                           "osm_buildings_3d": len(_LAY.buildings)})
    _MESH = out / "meshes"
    _MESH.mkdir(parents=True, exist_ok=True)
    t_lay = time.time() - t0
    print(f"[terrain] layout {t_lay:.0f} s: {len(_LAY.trees)} trees, {len(_LAY.houses) + len(_LAY.buildings)} buildings, "
          f"{len(_LAY.greenhouses)} greenhouses, {len(_LAY.villages)} villages, scenario roads: {', '.join(n for n, _ in paths)}",
          flush=True)
    (_MESH / "objects.mtl").write_text(tg.mtl_text())
    tiles = [(i, j) for i in range(spec.n_tiles) for j in range(spec.n_tiles)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        if tex_res is None:
            tex_res = pool.map(_tex, tiles)
        ntris = pool.map(_obj, tiles)
    res = [(i, j, px, nt, m, 0.0, miss) for (i, j, px, m, miss), nt in zip(tex_res, ntris)]
    obj_tiles = [(i, j) for i, j, _, nt, _, _, _ in res if nt]
    (out / "model.sdf").write_text(tg.model_sdf(spec, tiles, obj_tiles, _MESH.resolve()))
    (out / "model.config").write_text(
        '<?xml version="1.0"?>\n<model>\n  <name>terrain</name>\n  <version>1.0</version>\n'
        '  <sdf version="1.9">model.sdf</sdf>\n  <description>procedural ground (sim/terrain_gen.py)</description>\n'
        '</model>\n')
    g = _LAY.water_sd
    stats = {"spec": spec.__dict__, "seconds": round(time.time() - t0, 1), "layout_s": round(t_lay, 1),
             "trees": len(_LAY.trees), "houses": len(_LAY.houses), "greenhouses": len(_LAY.greenhouses),
             "villages": len(_LAY.villages), "props": len(_LAY.props),
             "height_max_m": 0.0 if _LAY.height is None else float(_LAY.height.max()), "tris": int(sum(r[3] for r in res)),
             "water_frac": float((g < 0).mean()), "forest_frac": float((_LAY.forest > spec.forest_thr).mean()),
             "road_frac": float((_LAY.road_sd < 0).mean()), "scenario_roads": [n for n, _ in paths],
             "missing_imagery_tiles": int(sum(r[6] for r in res)), **meta_extra,
             "tiles": {f"{i}_{j}": {"px": px, "tris": nt, "mean": round(m, 1)} for i, j, px, nt, m, _, _ in res}}
    (out / "terrain.json").write_text(json.dumps(stats, indent=1))
    print(f"[terrain] done in {stats['seconds']} s -> {out}: {stats['tris']} 3D tris, water {stats['water_frac']:.1%}, "
          f"forest {stats['forest_frac']:.1%}, road {stats['road_frac']:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
