"""gui/terrain_panel.py -- Advanced -> Ground: Gazebo & radar map configuration around BASE.

  * Flat (default)
  * Satellite-like (procedural), seed N (sim/terrain_gen.py)
  * Real map: Google Satellite (5 km radius, high-res z19/z18 + OSM 3D; sim/satmap.py)
terrain_spec() -> GazeboOptions.terrain ('' | 'proc:N' | 'sat:google' | 'sat:google:LAT,LON').
Changing BASE GPS automatically loads (or downloads in the background) the 5 km map for the new coordinates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QVBoxLayout, QWidget)

ROOT = Path(__file__).resolve().parents[1]
PROC_SEEDS = (1, 2, 3, 4, 5)
PROC_NAMES = {1: "countryside", 2: "low forested hills", 3: "low-rise town", 4: "industrial zone",
              5: "military base"}                     # sim/terrain_themes.SEED_THEMES
SAT_SOURCES = (("google", "Google Satellite (5 km)"),)


def origin_latlon(root: Path = ROOT) -> Tuple[float, float]:
    try:
        o = json.loads((root / "configs" / "origin.json").read_text())
        return float(o["lat_deg"]), float(o["lon_deg"])
    except Exception:
        return 0.0, 0.0


def sat_map_ready(lat: float, lon: float, provider: str = "google", root: Path = ROOT) -> bool:
    """Return True if the generated 5 km satellite terrain directory exists for (lat, lon)."""
    d = root / "sim" / "gazebo" / "generated" / f"terrain_sat_{provider}_{lat:.5f}_{lon:.5f}"
    return (d / "model.sdf").is_file() and (d / "terrain.json").is_file()


class TerrainPanel(QWidget):
    """Advanced -> Ground."""

    terrainChanged = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None, root: Path = ROOT) -> None:
        super().__init__(parent)
        self._root = Path(root)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        g = QGroupBox("Gazebo ground (radius 5 km real map / 4 km procedural around BASE)")
        f = QFormLayout(g)
        f.setContentsMargins(8, 6, 8, 6)
        self.cmb_terrain = QComboBox()
        self.cmb_terrain.addItem("Flat (default)", "")
        for sd in PROC_SEEDS:
            self.cmb_terrain.addItem(f"Procedural {sd}: {PROC_NAMES[sd]}", f"proc:{sd}")
        for src, label in SAT_SOURCES:
            self.cmb_terrain.addItem(f"Real map: {label}", f"sat:{src}")
        self.cmb_terrain.setToolTip(
            "Flat: plain ground as before.\nProcedural: countryside, forested hills (<= 50 m), "
            "low-rise town, industrial zone or military base (scenario ground paths are roads).\nReal map: high-resolution Google Satellite 5 km map "
            "around BASE GPS (0.25 m/px core, 0.50 m/px outer) + OpenStreetMap 3D buildings/forest; automatically "
            "downloaded when coordinates change.\nTrees/buildings/hills are visual only (no collision).")
        f.addRow("Ground", self.cmb_terrain)
        o = origin_latlon(self._root)
        self.sp_lat, self.sp_lon = QDoubleSpinBox(), QDoubleSpinBox()
        for sp, rng, v in ((self.sp_lat, 85.0, o[0]), (self.sp_lon, 180.0, o[1])):
            sp.setDecimals(6)
            sp.setRange(-rng, rng)
            sp.setSingleStep(0.001)
            sp.setKeyboardTracking(False)
            sp.setValue(v)
            sp.setToolTip("BASE GPS for the real map (default = configs/origin.json). Changing coordinates "
                          "automatically loads or downloads the 5 km satellite map for the new location.")
        geo = QHBoxLayout()
        geo.setContentsMargins(0, 0, 0, 0)
        geo.addWidget(QLabel("lat"))
        geo.addWidget(self.sp_lat, 1)
        geo.addWidget(QLabel("lon"))
        geo.addWidget(self.sp_lon, 1)
        self.geo_row = QWidget()
        self.geo_row.setLayout(geo)
        f.addRow("BASE GPS", self.geo_row)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        f.addRow("Map status", self.lbl_status)
        note = QLabel("<small>Applied at the next Start Gazebo (and Radar Chart). If BASE coordinates change to a new "
                      "location, the 5 km Google Satellite map downloads automatically in the background (~2 min); "
                      "cached in sim/gazebo/generated and ~/.cache/drone_chase. Trees and houses are visual only.</small>")
        note.setWordWrap(True)
        f.addRow(note)
        lay.addWidget(g)
        lay.addStretch(1)
        self.cmb_terrain.currentIndexChanged.connect(self._changed)
        self.sp_lat.valueChanged.connect(self._coords_changed)
        self.sp_lon.valueChanged.connect(self._coords_changed)
        self._changed()

    def _refresh_default_status(self) -> None:
        d = self.cmb_terrain.currentData() or ""
        if not d.startswith("sat:"):
            self.lbl_status.setText("<small>Not using satellite imagery.</small>")
            return
        lat, lon = self.sp_lat.value(), self.sp_lon.value()
        if sat_map_ready(lat, lon, "google", self._root):
            self.lbl_status.setText(f"<small>Ready (cached 5 km map at {lat:.5f}, {lon:.5f}).</small>")
        else:
            self.lbl_status.setText(f"<small>Not cached at {lat:.5f}, {lon:.5f} — will download automatically.</small>")

    def set_map_status(self, html_or_text: str) -> None:
        self.lbl_status.setText(html_or_text)

    def _changed(self, *_) -> None:
        d = self.cmb_terrain.currentData() or ""
        is_sat = d.startswith("sat:")
        self.geo_row.setEnabled(is_sat)
        self.sp_lat.setEnabled(is_sat)
        self.sp_lon.setEnabled(is_sat)
        self._refresh_default_status()
        self.terrainChanged.emit(self.terrain_spec())

    def _coords_changed(self, *_) -> None:
        self._refresh_default_status()
        if (self.cmb_terrain.currentData() or "").startswith("sat:"):
            self.terrainChanged.emit(self.terrain_spec())

    def set_base_gps(self, lat: float, lon: float) -> None:
        """Sync BASE GPS spinboxes (e.g. when Origin changes in Setup tab) without firing duplicate signals."""
        for sp, val in ((self.sp_lat, float(lat)), (self.sp_lon, float(lon))):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        self._refresh_default_status()

    def selected_latlon(self) -> Tuple[float, float]:
        return float(self.sp_lat.value()), float(self.sp_lon.value())

    def terrain_spec(self) -> str:
        """'' | 'proc:N' | 'sat:google' (coords == Origin) | 'sat:google:LAT,LON' (custom coords)."""
        d = self.cmb_terrain.currentData() or ""
        if not d.startswith("sat:"):
            return d
        lat_v, lon_v = self.sp_lat.value(), self.sp_lon.value()
        o = origin_latlon(self._root)
        if abs(lat_v - o[0]) < 5e-6 and abs(lon_v - o[1]) < 5e-6:
            return d
        return f"{d}:{lat_v:.5f},{lon_v:.5f}"

    def api_key(self) -> str:
        return ""
