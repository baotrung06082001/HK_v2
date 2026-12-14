"""Qt smoke tests (offscreen platform): window startup, tick loop, display options, manual input, file loading, and UDP."""
import json
import math
import os
import socket
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import gui  # noqa: E402,F401  (sets QT_API)
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui.main_window import MainWindow  # noqa: E402
from gui.session import Session  # noqa: E402
from tests.gui_legacy import legacy_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def win(app):
    s = Session(ROOT, settings=legacy_settings(ROOT))
    w = MainWindow(s)
    w.tick_timer.stop()
    w._loaded(s.load_scenario(s.list_scenarios()["s_curve"], 5))
    w.show()
    yield w
    w.close()


def _render(app, w):
    w._draw(force_ui=True)
    app.processEvents()
    w.map.viewport.repaint()
    app.processEvents()


def test_run_loop_blits_without_constant_full_redraw(app, win):
    win.ed_go_dist.setText("")              # disable Auto Launch so legacy stop_at_arrival does not pause before t = 5 s
    win.running = True
    n = 80
    for _ in range(n):
        win._last_wall = time.perf_counter() - 0.08
        win._tick()
        app.processEvents()
    assert win.s.t_now > win.s.t0 + 5
    assert win.map.renderer.last_draw_ms < 50.0
    assert win.pred_model.rowCount() == 120


def test_options_compare_latlon_modes(app, win):
    win.s.seek(18.0)
    win.map.btn_detail.setChecked(True)
    for key in ("show_compare", "latlon", "show_unc", "show_meas"):
        win.disp_panel.chk[key].setChecked(True)
    win.disp_panel.unc_level.setCurrentText("95%")
    for mode in ("follow", "fit", "manual"):
        win.map.set_view_mode(mode)
        _render(app, win)
    r = win.map.renderer
    assert r.opts.show_compare and r.opts.show_unc and r.opts.show_meas
    assert r._snap is not None and r._snap.truth_future is not None
    win.disp_panel.chk["latlon"].setChecked(False)
    assert not r.opts.latlon


def test_colors_and_styles(app, win):
    win.s.seek(15.0)
    _render(app, win)
    r = win.map.renderer
    ids = {t.track_id for t in r.tracks}
    assert "0001" in ids and "KSISR 1" in ids
    assert r.protected_radius_m == pytest.approx(300.0)


def test_manual_form_enu_roundtrip(app, win):
    win.s.use_manual()
    win._loaded("m")
    mp = win.manual_panel
    mp.mode.setCurrentIndex(mp.mode.findData("enu"))
    for i in range(4):
        mp.fill_enu(float(i), 10.0 * i, 5.0, 0.0, 10.0, 0.0, 0.0)
        win.submit_manual()
    est = win.s.estimate()
    assert est is not None and est.p_enu[0] == pytest.approx(30.0, abs=3.0) and est.p_enu[1] == pytest.approx(5.0, abs=3.0)


def test_loading_sources_and_compare_availability(app, win):
    win.s.load_dataset(ROOT / "data" / "stop_and_go_meta.json")
    win._loaded("ds")
    assert win.disp_panel.chk["show_compare"].isEnabled()
    win.s.load_meas_csv(ROOT / "data" / "lane_change_meas.csv")
    win._loaded("csv")
    assert not win.disp_panel.chk["show_compare"].isEnabled()
    win.s.seek(10.0)
    _render(app, win)
    assert any(t.track_id == "0001" for t in win.map.renderer.tracks)


def test_udp_source(app, win):
    msg = win._guard(win.s.use_udp, "127.0.0.1", 0)
    assert msg and "UDP" in msg
    port = win.s.source.port
    o = win.s.frame.origin
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for i in range(3):
        sock.sendto(json.dumps({"t_meas_s": 50.0 + i, "lat_deg": o.lat_deg, "lon_deg": o.lon_deg + 1e-5 * i,
                                "vN_mps": 0.0, "vE_mps": 1.0, "sigN_m": 2, "sigE_m": 2, "x": 1}).encode(), ("127.0.0.1", port))
    deadline = time.time() + 2
    while win.s.n_meas < 3 and time.time() < deadline:
        win.s.advance(0.05)
        time.sleep(0.02)
    assert win.s.n_meas == 3 and win.s.tracker.initialized


def test_scroll_zoom_switches_to_manual_and_keeps_aspect(app, win):
    win.s.seek(10.0)
    _render(app, win)
    r = win.map.renderer
    r0 = r.range_m
    win.map.set_center_mode("FREE")
    r.zoom_about(0.0, 0.0, 0.8)
    win.map._sync_zoom_slider(r.range_m)
    _render(app, win)
    assert r.opts.view_mode == "manual" and win.disp_panel.view.currentData() == "manual"
    assert r.range_m < r0
    win.s.advance(2.0)                      # manual mode keeps view fixed across ticks
    rng_fixed = r.range_m
    win._draw()
    assert r.range_m == pytest.approx(rng_fixed)


def test_lets_go_button_and_setup_tab(app, win):
    assert [win.ctrl_tabs.tabText(i) for i in range(win.ctrl_tabs.count())] == ["Mission", "Display", "Advanced"]
    assert [win.adv_tabs.tabText(i) for i in range(win.adv_tabs.count())] == [
        "Drone Specs", "Ground", "AI Detection", "EKF Tracker", "Manual"
    ]
    assert win.manual_panel.io_box is not None and win.manual_panel.isAncestorOf(win.src_panel)
    _render(app, win)
    assert not win.act_go.isEnabled()                       # EKF not initialized yet
    win.s.seek(6.0)
    _render(app, win)
    assert win.act_go.isEnabled()
    win.lets_go()
    win.pause()
    win.s.advance(2.0)
    _render(app, win)
    assert not win.act_go.isEnabled() and "Flying" in win.act_go.text()
    assert any("EKF frozen" in ln for ln in win.map.renderer.hud_lines)
    # Setup: target start point + v_max -> scenario regenerated; display stays synced
    sp = win.setup_panel
    sp.t_override.setChecked(True)
    sp.t_psi.setValue(90.0)
    sp.t_vmax.setValue(10.0)
    sp._emit_target()
    assert win.s.phase == "tracking" and win.s.settings.target.v_max_mps == 10.0
    assert win.s.truth.speed_mps.max() <= 10.0 + 1e-6
    assert win.src_panel.seed.value() == 5      # s_curve loaded by code (not in combo dropdown)


def test_drone_panel_pitch_sign_negative_h_and_dock_go(app, win):
    dp = win.drone_panel
    spin = {sp.path: sb for sp, sb in dp._rows}
    assert spin["planner.cam_tilt_deg"].value() == -win.s.settings.planner.cam_tilt_deg   # negative pitch = nose-down
    spin["planner.cam_tilt_deg"].setValue(-30.0)
    assert win.s.settings.planner.cam_tilt_deg == 30.0
    spin["planner.cam_tilt_deg"].setValue(10.0)                                             # upward tilt allowed
    assert win.s.settings.planner.cam_tilt_deg == -10.0
    spin["planner.offset_h_m"].setValue(-5.0)
    assert win.s.settings.planner.offset_h_m == -5.0
    from PySide6.QtWidgets import QGroupBox
    titles = [g.title() for g in win.setup_panel.findChildren(QGroupBox)]
    assert not any("Drone start" in t for t in titles) and any("Target" in t for t in titles)
    # dock Let's go button stays in sync with toolbar action
    win.s.seek(6.0)
    _render(app, win)
    assert win.btn_go.isEnabled() == win.act_go.isEnabled() is True
    win.btn_go.click()
    win.pause()
    _render(app, win)
    assert win.s.phase == "go" and not win.btn_go.isEnabled()
    assert "active:" in win.param_panel.lbl_active.text()


def test_setup_target_gps_enu_sync(app, win):
    sp = win.setup_panel
    sp.t_override.setChecked(True)
    sp.t_enu.setChecked(True)
    assert sp.t_e.isEnabled() and not sp.t_lat.isEnabled()
    sp.t_e.setValue(100.0)
    sp.t_n.setValue(50.0)
    e, n, _ = win.s.frame.geodetic_to_enu(sp.t_lat.value(), sp.t_lon.value(), sp.t_alt.value())
    assert (e, n) == pytest.approx((100.0, 50.0), abs=0.05)            # GPS fields update from ENU (7 decimals ~= 1 cm)
    sp._emit_target()
    assert win.s.settings.target.start_frame == "enu"
    assert win.s.truth.pE_m[0] == pytest.approx(100.0, abs=1e-6) and win.s.truth.pN_m[0] == pytest.approx(50.0, abs=1e-6)
    assert sp.t_enu.isChecked() and sp.t_e.value() == pytest.approx(100.0)      # panel reloads state accurately


def test_pyside_does_not_leak_none_refcount(app):
    """Guard against PySide6 void-call None refcount leak (none_dealloc crash on PySide6 6.12.0 + Python 3.10)."""
    import sys
    from PySide6.QtWidgets import QLabel, QProgressBar
    bar, lab = QProgressBar(), QLabel()
    r0 = sys.getrefcount(None)
    for _ in range(3000):
        bar.setValue(5)
        bar.setVisible(True)
        lab.setText("x")
    assert sys.getrefcount(None) - r0 > -100, "PySide6 leaks None references: pin PySide6<6.12 (requirements-gui.txt)"


def test_end_time_spin_and_speed_text(app, win):
    assert win.s.t1 == pytest.approx(win.s.t0 + 120.0)                                       # default 120 s
    for removed in ("act_step", "speed_slider", "time_slider", "end_spin"):
        assert not hasattr(win, removed)
    win.s.seek(10.0)
    _render(app, win)
    assert any("drone speed" in ln for ln in win.map.renderer.hud_lines)



def test_dashboard_isac_then_truth(app, win):
    from gui.dashboard import BLUE, RED
    win.s.seek(6.0)
    _render(app, win)
    d = win.dashboard
    assert d.box_time.value.text() == "--:--.-"
    assert "m/s" in d.box_speed.value.text() and RED in d.box_dist.value.styleSheet()
    assert "BS" in d.box_dist.sub.text() and "ISAC" not in d.box_dist.sub.text()
    snap = win.s.snapshot()
    np.testing.assert_allclose(snap.base_enu, [0.0, 0.0, 15.0])                # base antenna at 15 m above ENU origin
    assert "base station (BS)" in d.box_dist.sub.text()
    assert float(d.box_dist.value.text().split()[0].replace(",", "")) == pytest.approx(
        float(np.hypot(*(snap.meas_pos - snap.base_enu)[:2])), abs=0.06)     # 2D horizontal distance to BS from latest measurement
    win.lets_go()
    win.pause()
    win.s.advance(3.0)
    _render(app, win)
    assert d.box_time.value.text() == "00:03.0" and RED in d.box_time.value.styleSheet()
    assert BLUE in d.box_dist.value.styleSheet() and "TRUE" in d.box_dist.sub.text()
    snap = win.s.snapshot()
    assert float(d.box_speed.value.text().split()[0]) == pytest.approx(float(np.linalg.norm(snap.truth_vel_now)), abs=0.06)


def test_dashboard_time_to_follow_box(app, win):
    win._loaded(win.s.load_scenario(win.s.list_scenarios()["long_circle"], 3))
    win.s.seek(15.0)
    _render(app, win)
    assert win.dashboard.box_arrive.value.text() == "--:--.-"
    win.lets_go()
    win.pause()
    win.s.advance(1.0)
    _render(app, win)
    assert win.dashboard.box_arrive.value.text().endswith(" m")              # approaching: remaining distance
    for _ in range(150):
        win.s.advance(0.1)
    _render(app, win)
    txt = win.dashboard.box_arrive.value.text()
    assert ":" in txt and "reached" in win.dashboard.box_arrive.sub.text()


def test_throttle_spins(app, win):
    spin = {sp.path: sb for sp, sb in win.drone_panel._rows}
    assert spin["planner.cruise_throttle"].value() == pytest.approx(95.0)       # %, FPV preset
    assert spin["planner.plan_margin"].value() == pytest.approx(100.0)
    spin["planner.cruise_throttle"].setValue(80.0)
    assert win.s.settings.planner.cruise_throttle == pytest.approx(0.80)
    spin["planner.v_max_mps"].setValue(30.0)                                     # v_max is an independent cap
    assert win.s.settings.planner.v_max_mps == 30.0 and win.s.settings.planner.cruise_throttle == pytest.approx(0.80)


def test_solver_label(app, win):
    win.s.seek(5.0)
    _render(app, win)
    txt = win.drone_panel.lbl_solver.text()
    assert txt.startswith("SOCP solver: ") and ("CLARABEL" in txt or "MOSEK" in txt)


def test_resume_button_after_arrival(app, win):
    """Stop at the follow point -> Resume buttons appear/enable; clicking keeps following; hidden again afterwards."""
    s = win.s
    s.seek(6.0)
    win.lets_go()
    win.pause()
    for _ in range(400):
        if s.arrived:
            break
        s.advance(0.1)
    assert s.arrived
    _render(app, win)
    from PySide6.QtWidgets import QStatusBar
    assert win.btn_resume.isEnabled() and win.act_resume.isEnabled() and not win.btn_resume.isHidden()
    assert not hasattr(win, "st_left") and win.findChild(QStatusBar) is None
    assert win.mission_bar.chip.state == "arrived"
    t_stop = s.t_now
    win.btn_resume.click()
    assert win.running and not s.arrived
    win.pause()
    s.advance(1.0)
    _render(app, win)
    assert s.t_now == pytest.approx(t_stop + 1.0) and s.phase == "go"
    # while paused (not arrived): Resume remains visible with label "Resume" and resumes playback on click
    assert win.btn_resume.isEnabled() and win.act_resume.isEnabled() and not win.btn_resume.isHidden()
    assert win.btn_resume.text() == "Resume"
    win.btn_resume.click()
    assert win.running
    _render(app, win)
    assert not win.btn_resume.isEnabled() and not win.act_resume.isEnabled() and win.btn_resume.isHidden()


def test_branding_header_icons_and_about(app, win):
    """Logos are packaged and shown (header, About, splash); toolbar uses SVG icons instead of emoji; Help > About works."""
    from gui import branding
    for name in ("ion_logo.png", "lab_logo.png", "ion_mark.png"):
        assert branding.asset(name).exists()
    for name in ("play", "pause", "step", "reset", "drone", "resume", "info", "settings", "stop"):
        assert not branding.icon(name).isNull() and not branding.icon(name, white=True).isNull()
    assert not win.windowIcon().isNull() and branding.APP_NAME in win.windowTitle()
    hdr = win.header
    assert not hdr.isVisible() and not win.act_header.isChecked()               # hidden by default to maximize view area
    assert not hdr.left_logo.pixmap().isNull() and not hdr.right_logo.pixmap().isNull()
    assert "v0." not in hdr.subtitle.text() and not hdr.subtitle.isVisible()      # no version / tagline in the header
    win.act_header.setChecked(True)
    assert hdr.isVisible()
    win.act_header.setChecked(False)
    assert not hdr.isVisible()
    for a in (win.act_settings, win.act_start, win.act_pause, win.act_reset, win.act_go, win.act_resume, win.act_stop_gz):
        assert not a.icon().isNull()
        assert not any(ord(ch) > 0x2000 and ch not in "…" for ch in a.text()), a.text()       # no emoji / symbol glyphs
    assert not win.btn_go.icon().isNull() and not win.btn_resume.icon().isNull()
    dlg = win.about_dialog()
    assert branding.APP_NAME in dlg.text.text() and branding.LAB_NAME.replace("&", "&") in dlg.text.text()
    assert "Planner solver" in dlg.text.text()
    dlg.close()
    sp = branding.make_splash()
    assert not sp.pixmap().isNull() and sp.pixmap().width() == 620
    branding.splash_message(sp, "test")
    sp.close()


def test_map_layout_hud_scalebar_north_and_drone_icon(app, win):
    """Tactical 2-D PPI radar layout: dark theme, 300 m protected ring, NTDS tracks, overlays, zoom slider."""
    s = win.s
    s.seek(6.0)
    win.lets_go()
    win.pause()
    for _ in range(4):
        s.advance(0.25)
    win.resize(1500, 900)
    app.processEvents()
    _render(app, win)
    r = win.map.renderer
    assert r.protected_radius_m == pytest.approx(300.0)
    assert "Position:" in win.map.lbl_info.text() and "Course:" in win.map.lbl_info.text()
    assert not win.map.btn_detail.isChecked()
    assert any("EKF frozen" in ln for ln in r.hud_lines)
    assert any("drone speed" in ln for ln in r.hud_lines)
    assert any(t.track_id == "0001" for t in r.tracks)
    assert any(t.is_ksisr for t in r.tracks)


def test_theme_and_mission_bar(app, win):
    """One light theme (palette, font, stylesheet) and the mission status chip + phase timeline through a whole run."""
    from gui import theme
    from gui.snapshot import mission_state, phase_segments
    assert app.property("drone_chase_theme")
    assert app.font().family() == theme.ui_font_family() and "QTabBar::tab" in app.styleSheet()
    assert "QSpinBox" not in app.styleSheet()                         # native arrows kept
    bar = win.mission_bar
    s = win.s
    s.seek(5.0)
    _render(app, win)
    assert bar.chip.state == "tracking" and "TRACKING" in bar.chip.text()
    assert [k for *_x, k in bar.timeline.segments] == ["tracking"]
    win.lets_go()
    win.pause()
    s.advance(1.0)
    _render(app, win)
    assert bar.chip.state == "flying" and theme.STATES["flying"].color in bar.chip.styleSheet()
    segs = phase_segments(win._last_snap)
    assert [k for *_x, k in segs] == ["tracking", "flying"] and segs[1][0] == pytest.approx(s._go_at)
    for _ in range(400):
        if s.arrived:
            break
        s.advance(0.1)
    _render(app, win)
    assert bar.chip.state == "arrived" and "stopped" in bar.chip.text()
    assert [k for *_x, k in bar.timeline.segments] == ["tracking", "flying", "arrived"]
    win.resume_following()
    win.pause()
    s.advance(0.5)
    _render(app, win)
    assert bar.chip.state == "arrived" and "following" in bar.chip.text()
    s._enter_hover()                                                   # prediction exhausted -> hover
    s.advance(0.5)
    _render(app, win)
    assert mission_state(win._last_snap) == "hover" and bar.chip.state == "hover"
    assert [k for *_x, k in bar.timeline.segments][-1] == "hover"
    bar.timeline.repaint()                                             # paints without error
    win.reset()
    _render(app, win)
    assert bar.chip.state == "tracking"


def test_source_panel_gazebo_target_selector(app, win):
    """Source tab: selects Gazebo target model (iris | vtol | plane | car), defaults to iris."""
    from sim.gazebo_targets import TARGETS
    sp = win.src_panel
    assert sp.target_model() == "iris" and [sp.cmb_target.itemData(i) for i in range(sp.cmb_target.count())] == list(TARGETS)
    sp.set_target_model("car")
    assert sp.target_model() == "car" and "Car" in sp.cmb_target.currentText()
    with pytest.raises(ValueError):
        sp.set_target_model("boat")
    sp.set_target_model("iris")


def test_scenario_combo_straight_long_and_air(app, win):
    """Scenario dropdown exposes straight_long, baseline air scenarios, and agile 3D maneuvering scenarios."""
    cmb = win.src_panel.cmb
    assert [cmb.itemText(i) for i in range(cmb.count())] == [
        "straight_long", "air_approach_glide", "air_intercept_final", "air_weave_in", "air_flyover_orbit",
        "air_flyover_uturn", "air_glide_weave_goaround", "air_glide_speed_change",
        "air_spiral_dive", "air_popup_dive", "air_slalom_3d"]
    for name in ("air_spiral_dive", "air_popup_dive", "air_slalom_3d"):
        idx = cmb.findText(name)
        assert idx >= 0 and not cmb.itemIcon(idx).isNull()


def test_drone_tab_vehicle_presets(app, win):
    """Drone tab: exposes iris and KSISR (SITL) presets without the legacy bold limits label."""
    from PySide6.QtWidgets import QPushButton
    texts = [b.text() for b in win.drone_panel.findChildren(QPushButton) if b.text().startswith("Preset")]
    assert texts == ["Preset: iris (SITL)", "Preset: KSISR (SITL)"]
    assert not hasattr(win.drone_panel, "lbl_limits")
    win.apply_preset("ksisr")
    assert win.s.settings.planner.tilt_max_deg > 70.0


def test_drone_tab_approach_algorithm_selector(app, win):
    """Settings -> Mission (directly below Target): Algorithms selector exposes DI_v1, DnB, UtI, DnBR, UtR;
    mode-specific spinboxes & Zoom bar toggle cleanly, Follow offset is hidden, Launch options live inside Mission."""
    from PySide6.QtWidgets import QGroupBox
    from gui.gazebo_launch import gazebo_planner_params, planner_overrides
    dp = win.drone_panel
    mission_layout = win.mission_tab.widget().layout()
    mission_widgets = [mission_layout.itemAt(i).widget() for i in range(mission_layout.count())
                       if mission_layout.itemAt(i).widget() is not None]
    assert mission_widgets.index(dp.approach_box) == mission_widgets.index(win.setup_panel) + 1
    assert mission_widgets.index(win.launch_opts_box) == mission_widgets.index(dp.approach_box) + 1
    assert dp.approach_box.title() == "Algorithms"
    assert dp.approach_box.layout().labelForField(dp.cmb_approach).text() == "control algorithm"
    assert not any(g.title() == "Algorithms" for g in dp.findChildren(QGroupBox))
    assert dp.follow_offset_box is not None and dp.follow_offset_box.isHidden()
    assert "Follow offset" not in dp.quick_box.toggle.text()
    assert not hasattr(win, "cb_behavior")
    assert win.mission_tab.isAncestorOf(win.ed_go_dist)
    assert win.mission_tab.isAncestorOf(win.chk_autopause)
    assert win.mission_tab.isAncestorOf(win.chk_autohide)
    assert [g.title() for g in win.algo_panel.findChildren(QGroupBox)] == ["YOLO Weight"]
    assert [dp.cmb_approach.itemData(i) for i in range(dp.cmb_approach.count())] == [
        "direct_intcptv_1", "dnb", "uti", "dnbr", "utr"
    ]
    assert dp.cmb_approach.itemText(0) == "DI_v1 (Direct Intercept v1)"
    # Switch to DI_v1: direct PN spinboxes enabled, behind_spin disabled, Zoom bar hidden
    dp.cmb_approach.setCurrentIndex(dp.cmb_approach.findData("direct_intcptv_1"))
    dp.approachChanged.emit("direct_intcptv_1")
    assert win.s.settings.planner.effective_approach_mode == "direct_intcptv_1"
    assert not win.s.settings.planner.approach_from_behind and not dp.behind_spin.isEnabled()
    assert dp.direct_miss_spin.isEnabled() and dp.direct_npn_spin.isEnabled()
    assert win.zoom_bar.isHidden()
    dp.direct_miss_spin.setValue(0.6)
    dp.direct_npn_spin.setValue(4.0)
    ov_di = planner_overrides(gazebo_planner_params(win.s.settings.planner, True, "ksisr"))
    assert ov_di["approach_mode"] == "direct_intcptv_1" and ov_di["direct_miss_lost_s"] == 0.6 and ov_di["direct_n_pn"] == 4.0
    # DnB: no mode spin, zoom hidden, no pause
    dp.cmb_approach.setCurrentIndex(dp.cmb_approach.findData("dnb"))
    assert win.s.settings.planner.effective_approach_mode == "dnb"
    assert not win.s.settings.planner.approach_from_behind
    assert not dp.behind_spin.isEnabled() and not dp.direct_miss_spin.isEnabled() and not dp.direct_npn_spin.isEnabled()
    assert not win.chk_autopause.isEnabled() and not win.chk_autopause.isChecked()
    assert win.zoom_bar.isHidden()
    ov_dnb = planner_overrides(gazebo_planner_params(win.s.settings.planner, True, "ksisr"))
    assert ov_dnb["approach_mode"] == "dnb"
    # UtI: From behind (no-brake) + LAST_PHASE (behind_spin enabled, zoom hidden, no pause)
    dp.cmb_approach.setCurrentIndex(dp.cmb_approach.findData("uti"))
    assert win.s.settings.planner.effective_approach_mode == "uti" and win.s.settings.planner.approach_from_behind
    assert dp.behind_spin.isEnabled()
    dp.behind_spin.setValue(3.0)
    assert win.s.settings.planner.behind_window_s == 3.0
    ov_uti = planner_overrides(gazebo_planner_params(win.s.settings.planner, True, "ksisr"))
    assert ov_uti["approach_from_behind"] is True and ov_uti["approach_mode"] == "uti" and ov_uti["behind_window_s"] == 3.0
    assert not win.chk_autopause.isEnabled() and not win.chk_autopause.isChecked() and win.zoom_bar.isHidden()
    # DnBR: Direct min-time + Follow & film (no mode spin, zoom visible, no pause)
    dp.cmb_approach.setCurrentIndex(dp.cmb_approach.findData("dnbr"))
    assert win.s.settings.planner.effective_approach_mode == "dnbr" and not win.s.settings.planner.approach_from_behind
    assert not dp.behind_spin.isEnabled()
    assert not win.chk_autopause.isEnabled() and not win.chk_autopause.isChecked() and not win.zoom_bar.isHidden()
    # UtR: From behind + Follow & film (behind_spin enabled, zoom visible, no pause)
    dp.cmb_approach.setCurrentIndex(dp.cmb_approach.findData("utr"))
    assert win.s.settings.planner.effective_approach_mode == "utr" and win.s.settings.planner.approach_from_behind
    assert dp.behind_spin.isEnabled()
    assert not win.chk_autopause.isEnabled() and not win.chk_autopause.isChecked() and not win.zoom_bar.isHidden()
