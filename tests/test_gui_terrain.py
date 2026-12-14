"""Procedural terrain tests: GUI 'Ground' -> GazeboOptions.terrain -> `run_chase_sim.sh --terrain` -> world copy."""
from __future__ import annotations

import os
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pytest

from core.geo import GeoFrame

ROOT = Path(__file__).resolve().parents[1]
SCN = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
LINK = ROOT / "configs" / "link_long_range.yaml"
DETECT_PY = ROOT / "Drone Detection" / ".venv" / "bin" / "python"


def _plan(tmp_path, **kw):
    from gui.gazebo_launch import GazeboOptions, build_launch
    from gui.params import GuiSettings
    s = replace(GuiSettings.default(ROOT), closed_loop=False)
    fr = GeoFrame.from_json(ROOT / "configs" / "origin.json")
    return build_launch(ROOT, s, fr, SCN, 0, LINK, (0, 0, 0), GazeboOptions(log_dir=tmp_path, **kw))


def test_build_launch_terrain_flag(tmp_path):
    assert "--terrain" not in _plan(tmp_path).argv                           # default: flat ground
    p = _plan(tmp_path, terrain="proc:2")
    a = p.argv
    assert a[a.index("--terrain") + 1] == "proc:2" and a.index("--terrain") < a.index("--")
    assert any("ground" in n for n in p.notes)
    with pytest.raises(ValueError, match="terrain"):
        _plan(tmp_path, terrain="proc:x")


def _terrain_seg():
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    start = sh.index("# --- terrain")
    end = sh.index("\n# --- ", start + 1)
    return sh[start:end + 1]


@pytest.mark.skipif(not DETECT_PY.exists(), reason="requires Drone Detection/.venv (numpy)")
def test_run_chase_sim_terrain_world_copy(tmp_path):
    model = tmp_path / "terr"
    model.mkdir()
    (model / "model.sdf").write_text("<sdf/>")
    base = f"set -e\nROOT={ROOT}\nWORLD=$ROOT/sim/gazebo/worlds/chase.sdf\nLOG_DIR={tmp_path}\n"
    r = subprocess.run(["bash", "-c", base + f"TERRAIN={model}\n" + _terrain_seg() + 'echo "$WORLD"'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    w = ET.parse(r.stdout.strip().splitlines()[-1]).getroot().find("world")
    g = [m for m in w.findall("model") if m.get("name") == "ground"][0]
    assert g.find("link/visual") is None and g.find("link/collision") is not None
    assert [i.findtext("uri") for i in w.findall("include") if i.findtext("name") == "terrain"] == [f"file://{model}"]
    for t in ("", "none"):                                                    # leaves world unchanged
        r = subprocess.run(["bash", "-c", base + f"TERRAIN={t}\n" + _terrain_seg() + 'echo "$WORLD"'],
                           capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.strip().endswith("worlds/chase.sdf")
    for bad in ("proc:x", str(tmp_path / "missing")):
        r = subprocess.run(["bash", "-c", base + f"TERRAIN={bad}\n" + _terrain_seg()], capture_output=True, text=True)
        assert r.returncode == 2 and "--terrain" in r.stderr


def test_run_chase_sim_parses_terrain_flag():
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    assert '--terrain) TERRAIN="$2"' in sh and 'TERRAIN="${CHASE_TERRAIN:-}"' in sh


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_ground_tab_default_flat(qapp):
    from gui.gazebo_panel import GazeboPanel
    from gui.terrain_panel import TerrainPanel
    assert not hasattr(GazeboPanel(), "cmb_terrain")                       # only under Advanced -> Ground
    p = TerrainPanel()
    assert p.cmb_terrain.currentData() == "" and p.terrain_spec() == "" and p.api_key() == ""
    p.cmb_terrain.setCurrentIndex(p.cmb_terrain.findData("proc:1"))
    assert p.terrain_spec() == "proc:1" and not p.sp_lat.isEnabled()

def test_build_launch_real_map(tmp_path, monkeypatch):
    monkeypatch.delenv("VWORLD_KEY", raising=False)
    p = _plan(tmp_path, terrain="sat:esri")
    assert p.argv[p.argv.index("--terrain") + 1] == "sat:esri" and any("real map" in n for n in p.notes)
    p = _plan(tmp_path, terrain="sat:google:37.5,127.0")
    assert p.argv[p.argv.index("--terrain") + 1] == "sat:google:37.5,127.0"
    for bad in ("sat:osm", "sat:esri:37.5", "sat:esri:a,b"):
        with pytest.raises(ValueError, match="terrain"):
            _plan(tmp_path, terrain=bad)
    with pytest.raises(ValueError, match="API key"):
        _plan(tmp_path, terrain="sat:vworld")
    p = _plan(tmp_path, terrain="sat:vworld", terrain_key="K")
    assert p.env["VWORLD_KEY"] == "K"


def test_run_chase_sim_real_map_resolution(tmp_path):
    """sat:SRC[:LAT,LON] -> $TERRAIN_GEN_DIR/terrain_sat_SRC_LAT_LON (5 decimals); defaults to configs/origin.json."""
    import json
    o = json.loads((ROOT / "configs" / "origin.json").read_text())
    for spec, lat, lon in (("sat:esri", o["lat_deg"], o["lon_deg"]), ("sat:bing:37.5,127.25", 37.5, 127.25)):
        prov = spec.split(":")[1]
        d = tmp_path / f"terrain_sat_{prov}_{lat:.5f}_{lon:.5f}"
        d.mkdir(exist_ok=True)
        (d / "model.sdf").write_text("<sdf/>")
        script = (f"set -e\nROOT={ROOT}\nWORLD=$ROOT/sim/gazebo/worlds/chase.sdf\nLOG_DIR={tmp_path}\n"
                  f"TERRAIN_GEN_DIR={tmp_path}\nTERRAIN={spec}\n" + _terrain_seg() + 'echo "$TERRAIN_DIR"')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip().splitlines()[-1] == str(d)
    for bad in ("sat:osm", "sat:esri:x,1"):
        r = subprocess.run(["bash", "-c", f"ROOT={ROOT}\nWORLD=x\nLOG_DIR={tmp_path}\nTERRAIN={bad}\n" + _terrain_seg()],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "--terrain sat" in r.stderr


def test_ground_tab_real_map_fields(qapp):
    from gui.radar_chart import TerrainAutoLoader, find_terrain_dir
    from gui.terrain_panel import TerrainPanel
    p = TerrainPanel()
    sat_items = [p.cmb_terrain.itemData(i) for i in range(p.cmb_terrain.count())
                 if str(p.cmb_terrain.itemData(i) or "").startswith("sat:")]
    assert sat_items == ["sat:google"]
    assert not hasattr(p, "ed_key") and not hasattr(p, "lbl_key")
    assert p.api_key() == ""

    seen = []
    p.terrainChanged.connect(seen.append)
    p.cmb_terrain.setCurrentIndex(p.cmb_terrain.findData("sat:google"))
    assert p.sp_lat.isEnabled()
    assert p.terrain_spec() == "sat:google"                                   # coords == Origin
    assert seen[-1] == "sat:google"
    p.sp_lat.setValue(37.5)
    p.sp_lon.setValue(127.25)
    assert p.terrain_spec() == "sat:google:37.50000,127.25000"
    assert seen[-1] == "sat:google:37.50000,127.25000"

    # Uncached explicit coordinates return None instead of a mismatched location
    assert find_terrain_dir("sat:google:37.50000,127.25000", ROOT) is None
    loader = TerrainAutoLoader(ROOT)
    assert loader.is_ready(36.721893, 127.495898, "google")
    assert not loader.is_ready(37.5, 127.25, "google")

    before = len(seen)
    p.set_base_gps(36.721893, 127.495898)
    assert len(seen) == before and p.terrain_spec() == "sat:google"


def test_main_window_has_ground_tab_and_passes_options(qapp, monkeypatch):
    src = (ROOT / "gui" / "main_window.py").read_text()
    assert '(self.terrain_panel, "Ground")' in src
    assert "terrain=self.terrain_panel.terrain_spec()" in src and "terrain_key=self.terrain_panel.api_key()" in src
