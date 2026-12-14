"""sim/satmap.py -- real-world satellite imagery and OpenStreetMap terrain around the BASE GPS origin.

  * Satellite imagery: 256 px Web Mercator XYZ tiles from a configurable provider (PROVIDERS: esri / google / bing / vworld),
    downloaded in parallel with local caching (~/.cache/drone_chase/tiles/<provider>/<z>/<x>/<y>.jpg), and resampled into
    1 km ENU tiles matching sim/terrain_gen.py (+/-2 km at 0.5 m/px from zoom 18, outer region at 1 m/px from zoom 17).
  * 3D features from OpenStreetMap (Overpass API, ODbL): building footprints (height from height / building:levels tags),
    forest polygons (3D trees), water bodies, and roads (tree-free). Ground plane remains flat at z = 0.
  * Coordinates: ENU centered at the configured BASE (lat, lon) via core.geo.GeoFrame.
Tile usage terms depend on the selected provider (provider attribution is recorded in terrain.json).
Pure functions (tile math, OSM parsing) are unit-tested; network helpers are fetch_tiles / fetch_osm.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

TILE = 256
UA = "drone-chase-sim-terrain/1.0"          # generic User-Agent, no personal info
PROVIDERS: Dict[str, Dict] = {
    "esri": dict(url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                 zmax=19, attribution="Esri, Maxar, Earthstar Geographics, and the GIS User Community", label="ESRI World Imagery"),
    "google": dict(url="https://mt{s}.google.com/vt/lyrs=s&x={x}&y={y}&z={z}", subs="0123", zmax=20,
                   attribution="Google", label="Google Satellite"),
    "bing": dict(url="https://ecn.t{s}.tiles.virtualearth.net/tiles/a{q}.jpeg?g=1", subs="0123", zmax=19, quadkey=True,
                 attribution="Microsoft Bing", label="Bing Aerial"),
    "vworld": dict(url="https://api.vworld.kr/req/wmts/1.0.0/{key}/Satellite/{z}/{y}/{x}.jpeg", zmax=19, key_env="VWORLD_KEY",
                   attribution="VWorld (Ministry of Land, Infrastructure and Transport, Korea)", label="VWorld (Korea, API key)"),
}
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter")
CACHE = Path.home() / ".cache" / "drone_chase"


# ------------------------------------------------------------------ Web Mercator
def lonlat_to_px(lon, lat, z: int) -> Tuple[np.ndarray, np.ndarray]:
    """Global Web Mercator pixel coordinates (float) at zoom z (256 px tiles)."""
    lat = np.clip(np.asarray(lat, float), -85.05112878, 85.05112878)
    n = TILE * 2 ** z
    x = (np.asarray(lon, float) + 180.0) / 360.0 * n
    s = np.sin(np.radians(lat))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def px_to_lonlat(x, y, z: int) -> Tuple[np.ndarray, np.ndarray]:
    n = TILE * 2 ** z
    lon = np.asarray(x, float) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * np.asarray(y, float) / n))))
    return lon, lat


def m_per_px(lat: float, z: int) -> float:
    return 2 * math.pi * 6378137.0 * math.cos(math.radians(lat)) / (TILE * 2 ** z)


def quadkey(x: int, y: int, z: int) -> str:
    q = []
    for i in range(z, 0, -1):
        m = 1 << (i - 1)
        q.append(str((1 if x & m else 0) + (2 if y & m else 0)))
    return "".join(q)


def tile_url(provider: str, x: int, y: int, z: int, key: str = "") -> str:
    p = PROVIDERS[provider]
    if p.get("key_env") and not key:
        raise ValueError(f"provider {provider} requires an API key (env {p['key_env']})")
    subs = p.get("subs", "")
    s = subs[(x + y) % len(subs)] if subs else ""
    return p["url"].format(x=x, y=y, z=z, s=s, q=quadkey(x, y, z) if p.get("quadkey") else "", key=key)


def tiles_for_lonlat_box(lon0, lat0, lon1, lat1, z: int) -> List[Tuple[int, int]]:
    x0, y0 = lonlat_to_px(min(lon0, lon1), max(lat0, lat1), z)
    x1, y1 = lonlat_to_px(max(lon0, lon1), min(lat0, lat1), z)
    return [(x, y) for x in range(int(x0 // TILE), int(x1 // TILE) + 1) for y in range(int(y0 // TILE), int(y1 // TILE) + 1)]


def tile_path(provider: str, x: int, y: int, z: int, cache: Path = CACHE) -> Path:
    return cache / "tiles" / provider / str(z) / str(x) / f"{y}.jpg"


def fetch_tiles(provider: str, tiles: Sequence[Tuple[int, int]], z: int, key: str = "", cache: Path = CACHE,
                workers: int = 6, log=print) -> Dict[str, int]:
    """Download uncached tiles in parallel (up to 3 retries). Returns {'cached', 'fetched', 'failed'}."""
    import concurrent.futures as cf
    import requests
    todo = [t for t in tiles if not tile_path(provider, t[0], t[1], z, cache).exists()]
    st = {"cached": len(tiles) - len(todo), "fetched": 0, "failed": 0}
    sess = requests.Session()
    sess.headers["User-Agent"] = UA

    def one(t):
        x, y = t
        p = tile_path(provider, x, y, z, cache)
        for k in range(3):
            try:
                r = sess.get(tile_url(provider, x, y, z, key), timeout=20)
                if r.status_code == 200 and len(r.content) > 100 and r.content[:3] in (b"\xff\xd8\xff", b"\x89PN"):
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(r.content)
                    return True
                if r.status_code in (401, 403, 404):
                    return False
            except Exception:
                pass
            time.sleep(1.0 + 2 * k)
        return False

    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        for k, ok in enumerate(ex.map(one, todo)):
            st["fetched" if ok else "failed"] += 1
            if (k + 1) % 200 == 0:
                log(f"[satmap] z{z}: {k + 1}/{len(todo)} tile, {time.time() - t0:.0f} s")
    return st


def _load_tile_with_fallback(provider: str, tx: int, ty: int, z: int, cache: Path, max_down: int = 2):
    """Load tile (tx, ty) at zoom z from cache, or crop & upsample from a lower-zoom cached parent tile."""
    import cv2
    p = tile_path(provider, tx, ty, z, cache)
    im = cv2.imread(str(p)) if p.exists() else None
    if im is not None and im.shape[:2] == (TILE, TILE):
        return im
    for shift in range(1, min(max_down, z) + 1):
        fz = z - shift
        ptx, pty = tx >> shift, ty >> shift
        pp = tile_path(provider, ptx, pty, fz, cache)
        pim = cv2.imread(str(pp)) if pp.exists() else None
        if pim is None or pim.shape[:2] != (TILE, TILE):
            continue
        sub = TILE >> shift
        if sub < 1:
            break
        ox = (tx - (ptx << shift)) * sub
        oy = (ty - (pty << shift)) * sub
        crop = pim[oy:oy + sub, ox:ox + sub]
        return cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    return None


def mosaic_sample(provider: str, z: int, gx: np.ndarray, gy: np.ndarray, cache: Path = CACHE,
                  fill=(110, 120, 100)) -> Tuple[np.ndarray, int]:
    """Bilinearly sample satellite imagery at global pixel coordinates (gx, gy) at zoom z. Returns (RGB uint8, missing_tiles)."""
    import cv2
    tx0, ty0 = int(np.floor(gx.min() / TILE)), int(np.floor(gy.min() / TILE))
    tx1, ty1 = int(np.floor(gx.max() / TILE)), int(np.floor(gy.max() / TILE))
    mos = np.empty(((ty1 - ty0 + 1) * TILE, (tx1 - tx0 + 1) * TILE, 3), np.uint8)
    mos[:] = fill
    miss = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            im = _load_tile_with_fallback(provider, tx, ty, z, cache)
            if im is None:
                miss += 1
                continue
            mos[(ty - ty0) * TILE:(ty - ty0 + 1) * TILE, (tx - tx0) * TILE:(tx - tx0 + 1) * TILE] = im[:, :, ::-1]
    mx = (gx - tx0 * TILE - 0.5).astype(np.float32)
    my = (gy - ty0 * TILE - 0.5).astype(np.float32)
    out = cv2.remap(mos, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, miss


def enu_grid_to_lonlat(frame, X: np.ndarray, Y: np.ndarray, step: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (lon, lat) for an ENU grid (H, W) by exact evaluation on a coarse grid followed by bilinear interpolation."""
    H, W = X.shape
    ri = np.unique(np.r_[np.arange(0, H, step), H - 1])
    ci = np.unique(np.r_[np.arange(0, W, step), W - 1])
    xs, ys = X[np.ix_(ri, ci)], Y[np.ix_(ri, ci)]
    lat, lon, _ = frame.enu_to_geodetic(np.stack([xs, ys, np.zeros_like(xs)], -1))
    lat, lon = np.asarray(lat), np.asarray(lon)
    if len(ri) == H and len(ci) == W:
        return lon, lat
    # bilinear interpolation over exact row/col indices (handles non-uniform edge spacing)
    from scipy.interpolate import RegularGridInterpolator
    rr, cc = np.mgrid[0:H, 0:W]
    pts = np.stack([rr.ravel(), cc.ravel()], 1)
    lo = RegularGridInterpolator((ri, ci), lon - lon.mean())(pts).reshape(H, W) + lon.mean()
    la = RegularGridInterpolator((ri, ci), lat - lat.mean())(pts).reshape(H, W) + lat.mean()
    return lo, la


# ------------------------------------------------------------------ OpenStreetMap
def overpass_query(s: float, w: float, n: float, e: float) -> str:
    bb = f"({s:.6f},{w:.6f},{n:.6f},{e:.6f})"
    return (f"[out:json][timeout:180];(way[building]{bb};relation[building]{bb};"
            f"way[landuse~\"^(forest|orchard)$\"]{bb};relation[landuse=forest]{bb};"
            f"way[natural~\"^(wood|water|scrub)$\"]{bb};relation[natural~\"^(wood|water)$\"]{bb};"
            f"way[waterway=riverbank]{bb};way[water]{bb};way[highway]{bb};way[railway=rail]{bb};);out geom;")


def fetch_osm(s, w, n, e, cache_file: Path, log=print) -> Dict:
    import requests
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    q = overpass_query(s, w, n, e)
    last = ""
    for url in OVERPASS:
        try:
            r = requests.post(url, data={"data": q}, headers={"User-Agent": UA}, timeout=240)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                d = r.json()
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(d))
                log(f"[satmap] OSM from {url}: {len(d.get('elements', []))} elements")
                return d
            last = f"{url}: HTTP {r.status_code}"
        except Exception as ex:                      # try next mirror
            last = f"{url}: {ex}"
        log(f"[satmap] Overpass error ({last}), trying next mirror")
    raise RuntimeError(f"failed to fetch OSM data: {last}")


ROAD_W = {"motorway": 22, "trunk": 18, "primary": 14, "secondary": 11, "tertiary": 9, "unclassified": 6,
          "residential": 6, "service": 4, "track": 3, "path": 1.5, "footway": 1.5, "cycleway": 2}


def _height(tags: Dict[str, str]) -> float:
    for k in ("height", "building:height"):
        try:
            return max(2.5, min(float(tags[k].split()[0].replace(",", ".")), 300.0))
        except (KeyError, ValueError):
            pass
    try:
        return max(2.5, float(tags["building:levels"]) * 3.0 + 1.0)
    except (KeyError, ValueError):
        pass
    b = tags.get("building", "yes")
    return {"apartments": 30.0, "greenhouse": 3.5, "industrial": 9.0, "warehouse": 9.0, "garage": 3.0, "shed": 3.0,
            "church": 12.0, "school": 12.0, "commercial": 12.0, "retail": 8.0, "hut": 3.0}.get(b, 6.0)


def _rings(el: Dict) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    """Return (outer_rings, inner_rings) in (lat, lon). Ways yield one ring; relations group members by role."""
    if el["type"] == "way":
        g = el.get("geometry") or []
        return ([[(p["lat"], p["lon"]) for p in g]] if len(g) >= 3 else []), []
    outer, inner = [], []
    for m in el.get("members", []):
        g = m.get("geometry") or []
        if len(g) >= 3:
            (inner if m.get("role") == "inner" else outer).append([(p["lat"], p["lon"]) for p in g])
    return outer, inner


def osm_features(data: Dict, frame) -> Dict[str, List]:
    """Convert Overpass elements to ENU: buildings [(poly, h)], forest/water [(outer_list, inner_list)], roads [(line, width)]."""
    def enu(pts):
        a = np.asarray(pts, float)
        e = frame.geodetic_to_enu(a[:, 0], a[:, 1], np.zeros(len(a)))
        return e[:, :2]

    out: Dict[str, List] = {"buildings": [], "forest": [], "water": [], "roads": []}
    for el in data.get("elements", []):
        t = el.get("tags", {})
        if "building" in t:
            outer, _ = _rings(el)
            for r in outer:
                out["buildings"].append((enu(r), _height(t)))
        elif t.get("landuse") in ("forest", "orchard") or t.get("natural") in ("wood", "scrub"):
            o, i = _rings(el)
            if o:
                out["forest"].append(([enu(r) for r in o], [enu(r) for r in i]))
        elif t.get("natural") == "water" or t.get("waterway") == "riverbank" or "water" in t:
            o, i = _rings(el)
            if o:
                out["water"].append(([enu(r) for r in o], [enu(r) for r in i]))
        elif "highway" in t or t.get("railway") == "rail":
            g = el.get("geometry") or []
            if len(g) >= 2:
                wdt = 4.0 if "railway" in t else float(ROAD_W.get(t["highway"], 5))
                out["roads"].append((enu([(p["lat"], p["lon"]) for p in g]), wdt))
    return out


def build_layout_osm(spec, feats: Dict[str, List], paths: Iterable[np.ndarray] = ()):
    """Build a sim/terrain_gen Layout from OSM features: forest mask, water, roads, buildings, and 3D trees."""
    import cv2
    from sim import terrain_gen as tg
    n = int(round(2 * spec.half_m / spec.grid_m))
    z = lambda: np.zeros((n, n), np.uint8)  # noqa: E731

    def fill(mask, polys, val):
        for outer, inner in polys:
            cv2.fillPoly(mask, [np.round(tg._to_px(spec, r) * 16).astype(np.int32) for r in outer], val, cv2.LINE_8, 4)
            if inner:
                cv2.fillPoly(mask, [np.round(tg._to_px(spec, r) * 16).astype(np.int32) for r in inner], 0, cv2.LINE_8, 4)

    water, forest, road, pmask = z(), z(), z(), z()
    fill(water, feats["water"], 255)
    fill(forest, feats["forest"], 255)
    for line, wdt in feats["roads"]:
        tg._draw_poly(road, spec, line, wdt)
    paths = list(paths)
    for p in paths:
        tg._draw_poly(pmask, spec, np.asarray(p, float)[:, :2], 2.0)
    lay = tg.Layout(spec, tg._sd(water, spec.grid_m), tg._sd(road, spec.grid_m),
                    np.maximum(tg._sd(pmask, spec.grid_m), 0) if paths else np.full((n, n), 1e6, np.float32),
                    cv2.GaussianBlur(forest.astype(np.float32) / 255, (0, 0), 1.0), np.zeros((n, n), np.float32),
                    np.zeros((0, 2)), np.zeros((0, 4)))
    # OSM buildings within r3d, excluding the BASE facility and scenario roads
    bl = []
    for poly, h in feats["buildings"]:
        c = poly.mean(0)
        if math.hypot(*c) < spec.r3d_m and not lay.in_facility(c[0:1], c[1:2], spec.facility_margin_m)[0] and \
                lay.sample(lay.path_d, c[0:1], c[1:2])[0] > spec.path_clear_m:
            bl.append((poly, h))
    lay.buildings = bl
    tg.place_trees(lay, np.random.default_rng([spec.seed, 78]))
    return lay


# ------------------------------------------------------------------ OSM-to-satellite registration
def registration_offset(gray: np.ndarray, x0: float, y1: float, res: float, polys: Sequence[np.ndarray],
                        search_m: int = 10, max_polys: int = 1500) -> Dict[str, float]:
    """Estimate ENU offset (dx, dy) [m] aligning OSM footprints to roof edges in imagery (maximizing mean |Laplacian|).
    gray: grayscale image where pixel (c, r) maps to ENU (x0 + (c+0.5)*res, y1 - (r+0.5)*res). Prefer low buildings."""
    import cv2
    L = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))
    H, W = L.shape
    polys = list(polys)[:max_polys]

    def score(dx, dy):
        s = []
        for p in polys:
            px = np.stack([(p[:, 0] + dx - x0) / res - 0.5, (y1 - p[:, 1] - dy) / res - 0.5], 1)
            a, b = np.floor(px.min(0)).astype(int) - 3, np.ceil(px.max(0)).astype(int) + 3
            if a[0] < 0 or a[1] < 0 or b[0] >= W or b[1] >= H:
                continue
            m = np.zeros((b[1] - a[1], b[0] - a[0]), np.uint8)
            cv2.polylines(m, [np.round((px - a) * 16).astype(np.int32)], True, 1, 2, cv2.LINE_8, 4)
            if m.sum() >= 8:
                s.append(L[a[1]:b[1], a[0]:b[0]][m > 0].mean())
        return float(np.mean(s)) if s else 0.0

    grid = [(score(dx, dy), dx, dy) for dx in range(-search_m, search_m + 1) for dy in range(-search_m, search_m + 1)]
    best = max(grid)
    return {"dx": float(best[1]), "dy": float(best[2]), "score": best[0], "score0": score(0, 0),
            "median": float(np.median([g[0] for g in grid])), "n": len(polys)}


def shift_features(feats: Dict[str, List], dx: float, dy: float) -> Dict[str, List]:
    d = np.array([dx, dy])
    return {"buildings": [(p + d, h) for p, h in feats["buildings"]],
            "forest": [([r + d for r in o], [r + d for r in i]) for o, i in feats["forest"]],
            "water": [([r + d for r in o], [r + d for r in i]) for o, i in feats["water"]],
            "roads": [(ln + d, w) for ln, w in feats["roads"]]}
