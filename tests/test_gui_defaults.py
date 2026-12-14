"""GUI start-up defaults: target at ENU (1200, 0, 100) m with max speed 14 m/s; drone follows
30 m behind at the car's height (dx = -30, h = 0, min clearance 0), v_max 40 m/s, a_max 5.5 m/s^2, camera pitch 0 deg.
Also verifies no "ISAC" appears in user-visible GUI text (neutral "BS")."""
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest
from dataclasses import replace

from gui.params import GuiSettings
from gui.session import Session

ROOT = Path(__file__).resolve().parents[1]


def test_default_settings_values():
    s = GuiSettings.default(ROOT)
    tg, p = s.target, s.planner
    assert tg.override_start and tg.start_frame == "enu" and (tg.e_m, tg.n_m, tg.u_m) == (1200.0, 0.0, 100.0)
    assert tg.v_max_mps == 14.0 and tg.psi_deg == 180.0 and not tg.speed_from_scenario
    assert (p.offset_dx_m, p.offset_h_m, p.min_clear_over_car_m) == (-30.0, 0.0, 0.0)
    assert (p.v_max_mps, p.a_max_mps2) == (40.0, 5.5)
    # pitch gimbal enabled by default: co-altitude follow -> horizontal optical axis (0 deg) regardless of body pitch
    from core.planner_api import auto_cam_tilt_deg
    assert p.cam_gimbal and s.auto_cam_tilt and p.cam_tilt_deg == auto_cam_tilt_deg(14.0, p) == 0.0
    # fixed camera (gimbal disabled): FPV c_d 0.006, 14 m/s -> pitched up 6.8 deg to compensate body pitch
    assert auto_cam_tilt_deg(14.0, replace(p, cam_gimbal=False)) == pytest.approx(-6.8, abs=0.05)
    assert p.tilt_max_deg == 70.0 and p.tau_link_s == 0.0 and p.tau_dyn_s == 0.0     # rest of the FPV preset kept


def test_startup_scenario_uses_the_defaults():
    """Start-up scenario straight_long: car starts at (1200, 0, 100) m heading West (towards the BS), never above 14 m/s."""
    from gui.app import DEFAULT_SCENARIO
    assert DEFAULT_SCENARIO == "straight_long"
    s = Session(ROOT)
    try:
        s.load_scenario(s.list_scenarios()[DEFAULT_SCENARIO], 7)
        assert s.settings.target.v_max_mps == 14.0
        assert (s.truth.pE_m[0], s.truth.pN_m[0], s.truth.pU_m[0]) == pytest.approx((1200.0, 0.0, 100.0), abs=1e-6)
        assert s.truth.speed_mps.max() <= 14.0 + 1e-6
        assert s.truth.pE_m[200] < s.truth.pE_m[0] - 1.0 and abs(s.truth.pN_m[200]) < 1.0      # heading West (ψ = 180°)
    finally:
        s.close()


def test_max_speed_is_kept_for_every_scenario():
    """Choosing another scenario no longer resets the target max speed to the scenario's design speed."""
    s = Session(ROOT)
    try:
        for name in ("long_circle", "s_curve", "straight_long"):
            s.load_scenario(s.list_scenarios()[name], 3)
            assert s.settings.target.v_max_mps == 14.0 and s.truth.speed_mps.max() <= 14.0 + 1e-6
        s.set_target(v_max_mps=9.0)
        s.load_scenario(s.list_scenarios()["long_oval"], 3)
        assert s.settings.target.v_max_mps == 9.0 and s.truth.speed_mps.max() <= 9.0 + 1e-6
    finally:
        s.close()


def test_legacy_speed_from_scenario_still_available():
    from dataclasses import replace
    from tests.gui_legacy import legacy_settings
    s = Session(ROOT, settings=legacy_settings(ROOT))
    try:
        s.load_scenario(s.list_scenarios()["straight_long"], 7)
        assert s.settings.target.v_max_mps == pytest.approx(Session.design_speed(
            __import__("sim.scenario", fromlist=["Scenario"]).Scenario.from_file(s.list_scenarios()["straight_long"])))
    finally:
        s.close()


def test_drone_panel_shows_the_defaults():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    import gui  # noqa: F401
    from PySide6.QtWidgets import QApplication
    from gui.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    s = Session(ROOT)
    w = MainWindow(s)
    try:
        w.tick_timer.stop()
        w._loaded(s.load_scenario(s.list_scenarios()["straight_long"], 7))
        spin = {sp.path: sb for sp, sb in w.drone_panel._rows}
        assert spin["planner.offset_dx_m"].value() == -30.0 and spin["planner.offset_h_m"].value() == 0.0
        assert spin["planner.min_clear_over_car_m"].value() == 0.0
        assert spin["planner.v_max_mps"].value() == 40.0 and spin["planner.a_max_mps2"].value() == 5.5
        assert spin["planner.cam_tilt_deg"].value() == 0.0                               # auto + gimbal: horizontal
        assert w.drone_panel.cb_gimbal.isChecked()
        w.drone_panel.cb_gimbal.setChecked(False)                                       # disable gimbal -> fixed camera
        assert not w.s.settings.planner.cam_gimbal
        assert spin["planner.cam_tilt_deg"].value() == pytest.approx(6.8, abs=0.05)      # auto body-pitch compensation: up 6.8 deg
        w.drone_panel.cb_gimbal.setChecked(True)
        assert w.s.settings.planner.cam_gimbal and spin["planner.cam_tilt_deg"].value() == 0.0
        # Mission options defaults: DI_v1 algorithm, Zoom bar hidden, Auto-pause unchecked, Auto-hide checked, no After approach combo
        assert not hasattr(w, "cb_behavior")
        assert w.drone_panel.cmb_approach.currentData() == "direct_intcptv_1"
        assert w.s.settings.planner.effective_approach_mode == "direct_intcptv_1"
        assert w.zoom_bar.isHidden()
        assert not w.chk_autopause.isChecked() and not w.s.settings.stop_at_arrival
        assert w.chk_autohide.isChecked()
        assert w.ed_go_dist.text() == "900" and w.auto_go_dist() == 900.0
        w.chk_autopause.setChecked(True)
        assert w.s.settings.stop_at_arrival
        w.chk_autopause.setChecked(False)
        assert not w.s.settings.stop_at_arrival
        assert w.drone_panel.cb_auto_cam.isChecked() and w.drone_panel.cam_spin.isReadOnly()
        sp = w.setup_panel
        assert sp.t_override.isChecked() and sp.t_enu.isChecked()
        assert (sp.t_e.value(), sp.t_u.value(), sp.t_vmax.value()) == (1200.0, 100.0, 14.0)
        assert sp.t_psi.value() == 180.0 and w.src_panel.cmb.currentText() == "straight_long"
    finally:
        w.close()
        s.close()


def test_no_isac_in_visible_gui_text():
    """User-visible strings (not comments/docstrings) say "BS" / "base station", never "ISAC"."""
    for f in sorted((ROOT / "gui").glob("*.py")):
        code = f.read_text(encoding="utf-8")
        code = re.sub(r'"""[\s\S]*?"""', "", code)                       # docstrings
        code = "\n".join(ln.split("#")[0] for ln in code.splitlines())  # comments (no '#' inside these strings)
        hits = [m.group(0) for m in re.finditer(r'"[^"\n]*ISAC[^"\n]*"|\'[^\'\n]*ISAC[^\'\n]*\'', code)]
        assert not hits, (f.name, hits)
