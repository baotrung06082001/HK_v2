"""Tests for ChaseCamera GUI plugin: math (ChaseCameraMath.hh, compiled with g++) and gui.config generation (chase_gui_config.py)."""
import importlib.util
import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cgc", ROOT / "scripts" / "sim_setup" / "chase_gui_config.py")
cgc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cgc)


@pytest.fixture(scope="module")
def check_bin(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    out = tmp_path_factory.mktemp("cc") / "check"
    subprocess.run(["g++", "-std=c++17", "-O1", "-o", str(out), str(ROOT / "tests" / "chase_camera_math_check.cc")],
                   check=True)
    return out


def run(bin_, mode):
    txt = subprocess.run([str(bin_), mode], check=True, capture_output=True, text=True).stdout
    return np.array([[float(v) for v in ln.split()] for ln in txt.strip().splitlines()])


def test_fast_straight_flight_camera_locked_5m_behind(check_bin):
    a = run(check_bin, "straight")                 # 47 m/s East, body yaw 1.0 rad
    t, yaw, x, y, z, cx, cy, cz = a.T
    late = t > 3.0                                 # filtered yaw tau = 0.35 s: converges from body yaw to flight heading in ~2-3 s
    assert np.allclose(yaw[late], 0.0, atol=1e-3)
    d = np.sqrt((cx - x) ** 2 + (cy - y) ** 2 + (cz - z) ** 2)
    assert np.allclose(d, 5.0, atol=1e-3)          # exact 5 m (error only from 4-decimal printout), no lag even at 47 m/s
    assert np.allclose((x - cx)[late], 5 * math.cos(math.radians(15)), atol=1e-2)   # behind along flight direction
    assert np.allclose((cz - z), 5 * math.sin(math.radians(15)), atol=1e-3)


def test_hover_keeps_body_yaw(check_bin):
    t, yaw, *_ = run(check_bin, "hover").T
    assert np.allclose(yaw, 1.0, atol=1e-12)


def test_turn_converges_smoothly(check_bin):
    t, yaw, *_ = run(check_bin, "turn").T
    assert abs(yaw[np.searchsorted(t, 4.9)]) < 1e-3
    assert abs(yaw[np.searchsorted(t, 7.0)] - math.pi / 2) < 0.02      # completes 90 deg turn in ~2 s
    assert np.max(np.abs(np.diff(yaw))) < 0.08                          # smooth: <= ~4.6 deg/frame at 60 fps


def test_wrap_at_pi_no_spin(check_bin):
    t, yaw, *_ = run(check_bin, "wrap").T
    late = t > 3.0
    assert np.all(np.abs(np.abs(yaw[late]) - math.pi) < 0.02)


def _parse(cfg: str) -> ET.Element:
    body = cfg.split("?>", 1)[1] if cfg.lstrip().startswith("<?xml") else cfg
    return ET.fromstring(f"<root>{body}</root>")


def test_gui_config_appends_plugin_and_keeps_user_config():
    base = cgc.DEFAULT_CONFIG.read_text() if cgc.DEFAULT_CONFIG.exists() else (
        '<?xml version="1.0"?>\n<plugin filename="MinimalScene" name="3D View"/>\n'
        '<plugin filename="CameraTracking" name="Camera Tracking"/>\n')
    assert 'name="KSISR" dist="20"' in cgc.build(base) and 'name="Target" dist="20"' in cgc.build(base)  # default
    out = cgc.build(base, 5, 15, 15)
    assert out.startswith(base.rstrip())
    root = _parse(out)
    pl = [p for p in root.iter("plugin") if p.get("filename") == "ChaseCamera"]
    assert len(pl) == 1
    rules = {r.get("name"): (float(r.get("dist")), float(r.get("elev_deg"))) for r in pl[0].iter("rule")}
    assert rules == {"iris": (5, 15), "KSISR": (5, 15), "Target": (15, 15)}
    with pytest.raises(ValueError):
        cgc.build(out)                                         # already present
    with pytest.raises(ValueError):
        cgc.build('<plugin filename="MinimalScene"/>')         # missing CameraTracking
    for kw in (dict(drone_dist=0.5), dict(target_dist=900), dict(elev_deg=95)):
        with pytest.raises(ValueError):
            cgc.build(base, **kw)


def test_base_config_falls_back(tmp_path):
    bad = tmp_path / "user.config"
    bad.write_text('<plugin filename="MinimalScene"/>')
    good = tmp_path / "default.config"
    good.write_text('<plugin filename="CameraTracking"/>')
    assert "CameraTracking" in cgc.base_config(bad, good)
    assert "CameraTracking" in cgc.base_config(tmp_path / "none", good)
    with pytest.raises(FileNotFoundError):
        cgc.base_config(tmp_path / "none", tmp_path / "none2")


def test_launchers_wire_plugin():
    sitl = (ROOT / "scripts" / "sim_setup" / "run_gz_sitl.sh").read_text()
    assert "chase_gui_config.py" in sitl and "--gui-config" in sitl
    assert "GZ_GUI_PLUGIN_PATH" in (ROOT / "scripts" / "sim_setup" / "env.sh").read_text()
    assert '${CHASE_CAM_DRONE_DIST:-20}' in sitl and '${CHASE_CAM_TARGET_DIST:-20}' in sitl
    assert "libChaseCamera.so" in (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    assert "ChaseCamera" in (ROOT / "sim" / "gazebo" / "plugins" / "CMakeLists.txt").read_text()


def test_gui_follow_check():
    spec = importlib.util.spec_from_file_location("gf", ROOT / "scripts" / "sim_setup" / "gui_follow.py")
    gf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gf)
    assert not gf.is_following(None, (0, 0, 0), 40)
    assert not gf.is_following((-6.0, 0.0, 6.0), (0, 0, 0.2), 40)      # default GUI pose = not following
    assert gf.is_following((-19.3, 0.0, 5.4), (0, 0, 0.2), 40)          # ChaseCamera at 20 m
    assert not gf.is_following((-6.0, 0.0, 6.0), (500, 0, 100), 40)
    sim = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    assert "gui_follow.py" in sim


def test_gui_view_offset_slider(qtbot=None):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from gui.gazebo_launch import VIEW_OFFSET_RANGE_M, GazeboOptions
    from gui.gazebo_panel import GazeboPanel
    p = GazeboPanel()
    try:
        assert (p.sl_view.minimum(), p.sl_view.maximum()) == (1, 50) == tuple(int(x) for x in VIEW_OFFSET_RANGE_M)
        assert p.sl_view.value() == 20 and p.options().view_offset_m == 20.0 and p.lbl_view.text() == "20 m"
        assert GazeboOptions().view_offset_m == 20.0
        p.sl_view.setValue(35)
        assert p.options().view_offset_m == 35.0 and p.lbl_view.text() == "35 m"
        p.set_running(True)
        assert not p.sl_view.isEnabled()
        p.set_running(False)
        assert p.sl_view.isEnabled()
        assert p.cmb_vehicle.currentData() == "ksisr"
    finally:
        p.deleteLater()
        app.processEvents()
