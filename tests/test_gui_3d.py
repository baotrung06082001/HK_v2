import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import gui  # noqa: E402,F401
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.main_window import MainWindow  # noqa: E402
from gui.session import Session  # noqa: E402
from tests.gui_legacy import legacy_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _make(app, dataset):
    s = Session(ROOT, settings=legacy_settings(ROOT))
    w = MainWindow(s)
    w.tick_timer.stop()
    w._loaded(s.load_dataset(ROOT / "data" / dataset))
    w.view_tabs.setCurrentWidget(w.map3d)
    w.show()
    return s, w


def _step(app, s, w, t):
    s.seek(t)
    w._draw(force_ui=True)
    w.map3d.show_snapshot(w._last_snap, force=True)
    app.processEvents()
    w.map3d.canvas.draw()
    app.processEvents()


@pytest.mark.parametrize("ds,umin,umax", [("aircraft_meta.json", 80.0, 270.0), ("bird_meta.json", 15.0, 90.0)])
def test_aerial_datasets_3d(app, ds, umin, umax):
    s, w = _make(app, ds)
    try:
        _step(app, s, w, 45.0)
        snap = w._last_snap
        assert snap.tracking and snap.has_truth
        assert snap.truth_path.shape[1] == 3 and snap.est_pos.shape == (3,)
        assert umin < snap.est_pos[2] < umax                      # EKF altitude follows the truth altitude
        assert abs(snap.est_err_up_now_m) < 5.0
        r = w.map3d.renderer
        # red solid truth path carries the true altitude
        x, y, z = r.ln_red.get_data_3d()
        assert len(z) > 10 and umin < np.nanmax(z) < umax
        # prediction line + uncertainty rings present, drone marker drawn
        assert len(r.ln_pred.get_data_3d()[0]) > 10
        assert any(len(e.get_data_3d()[0]) > 3 for e in r.ells)
        assert len(r.pt_drone.get_data_3d()[0]) == 1
        assert r.ax.get_xlabel().startswith("E") and "Up" in r.ax.get_zlabel()
    finally:
        w.close()


def test_3d_options_and_latlon(app):
    s, w = _make(app, "aircraft_meta.json")
    try:
        _step(app, s, w, 30.0)
        r = w.map3d.renderer
        w.disp_panel.chk["show_compare"].setChecked(True)
        _step(app, s, w, 31.0)
        assert len(r.ln_gtf.get_data_3d()[0]) > 3 and len(r.seg_err.get_data_3d()[0]) > 3
        w.disp_panel.chk["show_shadow"].setChecked(False)
        w.disp_panel.chk["show_drop"].setChecked(False)
        _step(app, s, w, 32.0)
        assert len(r.sh_red.get_data_3d()[0]) == 0 and len(r.drop_drone.get_data_3d()[0]) == 0
        w.disp_panel.chk["latlon"].setChecked(True)
        _step(app, s, w, 33.0)
        assert "Longitude" in r.ax.get_xlabel() and "AMSL" in r.ax.get_zlabel()
        w.disp_panel.zex.setValue(5.0)
        _step(app, s, w, 34.0)
        assert r.z_exag_used == pytest.approx(5.0)
        w.disp_panel.zex.setValue(0.0)
        w.map3d.renderer.set_camera(90, -90)
        w.map3d.refit()
        app.processEvents()
    finally:
        w.close()


def test_3d_hidden_tab_is_not_drawn(app):
    s, w = _make(app, "bird_meta.json")
    try:
        w.view_tabs.setCurrentWidget(w.map)
        app.processEvents()
        w.map3d.renderer._snap = None
        s.seek(10.0)
        w._draw(force_ui=True)
        assert w.map3d.renderer._snap is None              # tab hidden → renderer untouched
        w.view_tabs.setCurrentWidget(w.map3d)
        app.processEvents()
        assert w.map3d.renderer._snap is not None          # switching tab draws the latest frame
    finally:
        w.close()


def test_blit_does_not_full_redraw_every_frame(app):
    s, w = _make(app, "aircraft_meta.json")
    try:
        _step(app, s, w, 20.0)
        n = {"c": 0}
        w.map3d.fig.canvas.mpl_connect("draw_event", lambda e: n.__setitem__("c", n["c"] + 1))
        for i in range(25):
            s.advance(0.2)
            w._draw()
            w.map3d.show_snapshot(w._last_snap, force=True)
            app.processEvents()
        print("full draws", n["c"]); assert n["c"] < 25                                # most frames are blits, not full draws
    finally:
        w.close()


def test_3d_status_text_in_hud_panel(app):
    """3-D view shows mission status in the HUD panel below the plot rather than on the canvas."""
    from gui.canvas import HudPanel
    s = Session(ROOT, settings=legacy_settings(ROOT))
    win = MainWindow(s)
    win.tick_timer.stop()
    win._loaded(s.load_scenario(s.list_scenarios()["s_curve"], 5))
    win.show()
    s.seek(6.0)
    win.lets_go()
    win.pause()
    s.advance(2.0)
    win.view_tabs.setCurrentWidget(win.map3d)
    win.map3d.show_snapshot(s.snapshot(), force=True)
    r = win.map3d.renderer
    assert isinstance(win.map3d.hud, HudPanel) and not win.map3d.hud.isHidden()
    assert not r.txt.get_visible()
    hud = win.map3d.hud.text()
    assert "FLYING" in hud.splitlines()[0] and "drone Up" in hud and "Z exaggeration" in hud
    assert win.map3d.hud.left.text() and win.map3d.hud.right.text()
    app.processEvents()
    hud_h = win.map3d.hud.height()
    for lb in win.map3d.hud.cols:                                         # every line visible (fixed HUD height, ≤ ROWS lines)
        assert lb.text().count("\n") + 1 <= win.map3d.hud.ROWS or not lb.text()
    win.map3d.hud.set_lines(["x"] * 3)                                    # fewer lines: the panel does not resize
    app.processEvents()
    assert win.map3d.hud.height() == hud_h
    assert r.leg.get_frame().get_alpha() == 0.6
    win.map3d.refit()
    assert win.map3d.hud.text() == "\n".join(r.hud_lines)
    win.close()
    s.close()
