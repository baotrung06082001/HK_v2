"""gui/radar_chart.py -- satellite / procedural terrain chart loader for the radar Chart overlay.

Loads generated ENU tile imagery from sim/gazebo/generated/<terrain>/meshes/tile_{i}_{j}.jpg
(produced by sim/satmap.py or sim/terrain_gen.py) and stitches it into a dimmed tactical QImage
aligned to the exact ENU bounds [-half_m, +half_m] around BASE.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

from PySide6.QtCore import QObject, QProcess, QRect, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap

ROOT = Path(__file__).resolve().parents[1]
GENERATED_DIR = ROOT / "sim" / "gazebo" / "generated"
CHART_TINT = QColor(4, 10, 16, 155)
MAX_CACHED_TILES = 20


def _tint_tile(img: QImage) -> QImage:
    """Apply the tactical dark cool tint to a tile image once when cached."""
    out = img.convertToFormat(QImage.Format_RGBA8888)
    p = QPainter(out)
    p.fillRect(0, 0, out.width(), out.height(), CHART_TINT)
    p.end()
    return out


@dataclass
class RadarChartImage:
    image: QImage
    half_m: float       # ENU extent: E in [-half_m, +half_m], N in [-half_m, +half_m]
    label: str
    meshes_dir: Optional[Path] = None
    tile_m: float = 1000.0
    n_tiles: int = 0
    _tile_cache: "OrderedDict[Tuple[int, int], Optional[QImage]]" = field(default_factory=OrderedDict, repr=False)
    _overview_pixmap: Optional[QPixmap] = field(default=None, init=False, repr=False)
    _tile_pixmaps: "OrderedDict[Tuple[int, int], Optional[QPixmap]]" = field(default_factory=OrderedDict, init=False, repr=False)

    def overview_pixmap(self) -> Optional[QPixmap]:
        """Return a cached QPixmap for the overview image to avoid per-frame image uploads."""
        if self.image.isNull():
            return None
        if self._overview_pixmap is None:
            self._overview_pixmap = QPixmap.fromImage(self.image)
        return self._overview_pixmap

    def get_tile_pixmap(self, i: int, j: int) -> Optional[QPixmap]:
        """Return a cached QPixmap for a full-resolution tile."""
        key = (i, j)
        if key in self._tile_pixmaps:
            self._tile_pixmaps.move_to_end(key)
            return self._tile_pixmaps[key]
        img = self.get_tile(i, j)
        pix = None if img is None else QPixmap.fromImage(img)
        self._tile_pixmaps[key] = pix
        while len(self._tile_pixmaps) > MAX_CACHED_TILES:
            self._tile_pixmaps.popitem(last=False)
        return pix

    @property
    def overview_px_per_m(self) -> float:
        if self.half_m <= 0.0 or self.image.isNull():
            return 0.0
        return float(self.image.width()) / (2.0 * self.half_m)

    def get_tile(self, i: int, j: int) -> Optional[QImage]:
        """Lazily load and LRU-cache a full-resolution tinted ENU tile (i=East, j=North)."""
        if self.meshes_dir is None or i < 0 or j < 0 or i >= self.n_tiles or j >= self.n_tiles:
            return None
        key = (i, j)
        if key in self._tile_cache:
            self._tile_cache.move_to_end(key)
            return self._tile_cache[key]
        fp = self.meshes_dir / f"tile_{i}_{j}.jpg"
        tinted: Optional[QImage] = None
        if fp.exists():
            raw = QImage(str(fp))
            if not raw.isNull():
                tinted = _tint_tile(raw)
        self._tile_cache[key] = tinted
        while len(self._tile_cache) > MAX_CACHED_TILES:
            self._tile_cache.popitem(last=False)
        return tinted


def sat_terrain_dir(provider: str, lat: float, lon: float, root: Path = ROOT) -> Path:
    """Return the canonical generated terrain directory path for a satellite map."""
    return Path(root) / "sim" / "gazebo" / "generated" / f"terrain_sat_{provider}_{lat:.5f}_{lon:.5f}"


def _origin_coord_suffix(root: Path, origin_latlon: Optional[Tuple[float, float]] = None) -> str:
    """Format origin lat/lon as the 5-decimal suffix used in terrain_sat_<src>_<lat>_<lon>."""
    if origin_latlon is not None:
        return f"{float(origin_latlon[0]):.5f}_{float(origin_latlon[1]):.5f}"
    try:
        o = json.loads((root / "configs" / "origin.json").read_text())
        return f"{float(o['lat_deg']):.5f}_{float(o['lon_deg']):.5f}"
    except Exception:
        return ""


def find_terrain_dir(terrain_spec: str = "", root: Path = ROOT,
                     origin_latlon: Optional[Tuple[float, float]] = None) -> Optional[Path]:
    """Resolve the generated terrain directory matching terrain_spec and origin coordinates."""
    gen = root / "sim" / "gazebo" / "generated"
    if not gen.is_dir():
        return None
    dirs = [d for d in gen.iterdir() if d.is_dir() and (d / "terrain.json").exists() and (d / "meshes").is_dir()]
    if not dirs:
        return None
    coord_suffix = _origin_coord_suffix(root, origin_latlon)
    if terrain_spec:
        if terrain_spec.startswith("proc:"):
            seed = terrain_spec.split(":", 1)[1]
            for d in dirs:
                if d.name == f"terrain_proc_s{seed}":
                    return d
        elif terrain_spec.startswith("sat:"):
            parts = terrain_spec.split(":")
            src = parts[1] if len(parts) > 1 else ""
            explicit_coords = len(parts) > 2 and "," in parts[2]
            spec_suffix = coord_suffix
            if explicit_coords:
                try:
                    lat_s, lon_s = parts[2].split(",", 1)
                    spec_suffix = f"{float(lat_s):.5f}_{float(lon_s):.5f}"
                except ValueError:
                    explicit_coords = False
            if spec_suffix:
                exact = [d for d in dirs if d.name == f"terrain_sat_{src}_{spec_suffix}"]
                if exact:
                    return exact[0]
            if explicit_coords:
                return None
            matching = [d for d in dirs if d.name.startswith(f"terrain_sat_{src}_")]
            if matching:
                return max(matching, key=lambda p: p.stat().st_mtime)
    # Prefer satellite imagery matching the active origin, then any satellite imagery, then newest overall
    sat_dirs = [d for d in dirs if d.name.startswith("terrain_sat_")]
    if coord_suffix:
        origin_sat = [d for d in sat_dirs if d.name.endswith(f"_{coord_suffix}")]
        if origin_sat:
            return max(origin_sat, key=lambda p: p.stat().st_mtime)
    if origin_latlon is not None:
        return None
    pool = sat_dirs if sat_dirs else dirs
    return max(pool, key=lambda p: p.stat().st_mtime)


def load_radar_chart(terrain_spec: str = "", root: Path = ROOT, max_px: int = 2048,
                     origin_latlon: Optional[Tuple[float, float]] = None) -> Optional[RadarChartImage]:
    """Stitch ENU tiles from a generated terrain directory into a darkened overview QImage with lazy high-res tile access."""
    tdir = find_terrain_dir(terrain_spec, root=root, origin_latlon=origin_latlon)
    if tdir is None:
        return None
    try:
        meta = json.loads((tdir / "terrain.json").read_text())
        spec = meta.get("spec", {})
        half_m = float(spec.get("half_m", 4000.0))
        tile_m = float(spec.get("tile_m", 1000.0))
    except Exception:
        return None
    n_tiles = max(int(round(2.0 * half_m / tile_m)), 1)
    tile_px = max(max_px // n_tiles, 64)
    size = tile_px * n_tiles

    canvas = QImage(size, size, QImage.Format_RGBA8888)
    canvas.fill(QColor(0, 0, 0, 255))
    p = QPainter(canvas)
    p.setRenderHint(QPainter.SmoothPixmapTransform)

    meshes = tdir / "meshes"
    loaded_any = False
    for i in range(n_tiles):
        for j in range(n_tiles):
            fp = meshes / f"tile_{i}_{j}.jpg"
            if not fp.exists():
                continue
            img = QImage(str(fp))
            if img.isNull():
                continue
            loaded_any = True
            # i = East column (0 = West -> left), j = North row (0 = South -> bottom, n_tiles-1 = North -> top)
            x = i * tile_px
            y = (n_tiles - 1 - j) * tile_px
            p.drawImage(QRect(x, y, tile_px, tile_px), img)

    if not loaded_any:
        p.end()
        return None

    # Darken & cool-tint so crisp NTDS vectors and rings stand out with high contrast
    p.fillRect(0, 0, size, size, CHART_TINT)
    p.end()
    src_label = meta.get("provider") or meta.get("source") or tdir.name
    return RadarChartImage(image=canvas, half_m=half_m, label=str(src_label),
                           meshes_dir=meshes, tile_m=tile_m, n_tiles=n_tiles)


class TerrainAutoLoader(QObject):
    """Non-blocking background downloader for 5 km satellite maps when BASE coordinates change."""

    downloadStarted = Signal(str, float, float)      # (spec, lat, lon)
    downloadFinished = Signal(str, bool, str)        # (spec, ok, message)

    def __init__(self, root: Path = ROOT, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._root = Path(root)
        self._proc: Optional[QProcess] = None
        self._active_key: Optional[Tuple[str, str]] = None
        self._active_spec: str = ""
        self._active_coords: Tuple[float, float] = (0.0, 0.0)
        self._last_err: str = ""

    def _python_bin(self) -> str:
        cand = self._root / "Drone Detection" / ".venv" / "bin" / "python"
        if cand.is_file():
            return str(cand)
        cand2 = self._root / ".venv" / "bin" / "python"
        return str(cand2) if cand2.is_file() else "python3"

    def is_ready(self, lat: float, lon: float, provider: str = "google") -> bool:
        d = sat_terrain_dir(provider, lat, lon, self._root)
        return (d / "model.sdf").is_file() and (d / "terrain.json").is_file()

    def ensure_map(self, spec: str, lat: float, lon: float, provider: str = "google") -> bool:
        """Ensure the 5 km satellite map exists for (lat, lon). Returns True if already cached, else starts background download."""
        if self.is_ready(lat, lon, provider):
            return True
        key = (provider, f"{lat:.5f}_{lon:.5f}")
        if self._proc is not None and self._proc.state() != QProcess.NotRunning:
            if self._active_key == key:
                return False
            self.stop()
        out_dir = sat_terrain_dir(provider, lat, lon, self._root)
        script = self._root / "scripts" / "sim_setup" / "gen_terrain.py"
        if not script.is_file():
            self.downloadFinished.emit(spec, False, f"Terrain generator script not found: {script}")
            return False
        proc = QProcess(self)
        proc.setWorkingDirectory(str(self._root))
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.readyReadStandardOutput.connect(self._on_output)
        proc.finished.connect(self._on_finished)
        self._proc = proc
        self._active_key = key
        self._active_spec = spec
        self._active_coords = (float(lat), float(lon))
        self._last_err = ""
        args = [str(script), "--sat", provider, "--lat", f"{lat:.6f}", "--lon", f"{lon:.6f}", "--out", str(out_dir)]
        self.downloadStarted.emit(spec, float(lat), float(lon))
        proc.start(self._python_bin(), args)
        return False

    def _on_output(self) -> None:
        if self._proc is None:
            return
        text = bytes(self._proc.readAllStandardOutput()).decode("utf-8", errors="replace").strip()
        if text:
            self._last_err = text.splitlines()[-1]

    def _on_finished(self, exit_code: int, _status) -> None:
        spec = self._active_spec
        lat, lon = self._active_coords
        err = self._last_err
        self._proc = None
        self._active_key = None
        if exit_code == 0:
            self.downloadFinished.emit(spec, True, f"5 km satellite map ready for ({lat:.5f}, {lon:.5f})")
        else:
            detail = f": {err}" if err else ""
            self.downloadFinished.emit(spec, False, f"Map download failed (code {exit_code}){detail}")

    def stop(self) -> None:
        if self._proc is not None and self._proc.state() != QProcess.NotRunning:
            self._proc.finished.disconnect()
            self._proc.terminate()
            if not self._proc.waitForFinished(2000):
                self._proc.kill()
                self._proc.waitForFinished(1000)
        self._proc = None
        self._active_key = None
