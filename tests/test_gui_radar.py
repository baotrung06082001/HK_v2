"""tests/test_gui_radar.py -- unit tests for the GPU-accelerated NTDS radar C2 console."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from gui import theme  # noqa: E402
from gui.main_window import MainWindow  # noqa: E402
from gui.radar_chart import find_terrain_dir, load_radar_chart  # noqa: E402
from gui.radar_tracks import (PROTECTED_ZONE_RADIUS_M, bearing_deg, cpa_tcpa,
                              extract_tactical_state, format_latlon_dm, format_mmss)  # noqa: E402
from gui.session import Session  # noqa: E402
from gui.snapshot import FrameSnapshot, estimate_throttle_pct  # noqa: E402
from tests.gui_legacy import legacy_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_bearing_cpa_and_formatters():
    assert bearing_deg(0.0, 100.0) == pytest.approx(0.0)
    assert bearing_deg(100.0, 0.0) == pytest.approx(90.0)
    assert bearing_deg(0.0, -100.0) == pytest.approx(180.0)
    assert bearing_deg(-100.0, 0.0) == pytest.approx(270.0)
    cpa_m, tcpa_s = cpa_tcpa(np.array([1000.0, 100.0]), np.array([-20.0, 0.0]))
    assert cpa_m == pytest.approx(100.0, abs=1e-6)
    assert tcpa_s == pytest.approx(50.0, abs=1e-6)
    assert format_mmss(75.0) == "01:15"
    assert format_mmss(math.nan) == "--:--"
    s = format_latlon_dm(36.6372, 127.4897)
    assert "36°" in s and "N" in s and "127°" in s and "E" in s


def test_throttle_estimate_and_tactical_extraction():
    assert estimate_throttle_pct(np.array([0.0, 0.0, 0.0]), np.zeros(3)) == pytest.approx(0.0)
    thr_hover = estimate_throttle_pct(np.array([0.0, 0.0, 40.0]), np.zeros(3))
    thr_fast = estimate_throttle_pct(np.array([0.0, 0.0, 80.0]), np.array([30.0, 0.0, 3.0]))
    assert 40.0 <= thr_hover <= 55.0
    assert thr_fast > thr_hover and thr_fast <= 100.0

    snap = FrameSnapshot(
        t_now_s=20.0, t0_s=0.0, source_name="sim:air_approach_glide",
        tracking=True, phase="go", t_go_s=10.0,
        est_pos=np.array([1000.0, 0.0, 80.0]), est_vel=np.array([-20.0, 0.0, 0.0]),
        drone_pos=np.array([200.0, 0.0, 50.0]), drone_vel=np.array([30.0, 0.0, 0.0]),
        base_enu=np.zeros(3),
    )
    tracks, queue = extract_tactical_state(snap)
    assert len(tracks) == 2
    t0 = tracks[0]
    assert t0.track_id == "0001" and t0.category == "AIR" and t0.affiliation == "HOSTILE"
    assert t0.range_m == pytest.approx(1000.0) and t0.speed_kmh == pytest.approx(72.0)
    assert len(queue) == 1
    q = queue[0]
    assert q.track_id == "0001" and q.wpn == "KSISR 1" and q.qty == 1 and q.status == "FLY"
    assert q.target_range_m == pytest.approx(1000.0) and q.target_speed_kmh == pytest.approx(72.0)
    assert q.ksisr_flight_s == pytest.approx(10.0) and q.ksisr_speed_kmh == pytest.approx(108.0)
    assert q.ksisr_range_m == pytest.approx(800.0)


def test_tactical_radar_console_end_to_end(app):
    s = Session(ROOT, settings=legacy_settings(ROOT))
    w = MainWindow(s)
    w.tick_timer.stop()
    w.cam_timer.stop()
    try:
        w.resize(1500, 900)
        w.show()
        w.load_scenario("air_approach_glide", 1)
        s.seek(12.0)
        w._draw(force_ui=True)

        # 0. Toolbar Start delegates to start_gazebo; Launch button replaces "Let's go"
        assert w.act_go.text() == "Launch" and w.btn_go.text() == "Launch"
        called = []
        orig_start_gz = w.start_gazebo
        w.start_gazebo = lambda opts: called.append(opts)
        try:
            w.act_start.trigger()
        finally:
            w.start_gazebo = orig_start_gz
        assert len(called) == 1

        w.lets_go()
        w.pause()
        s.advance(5.0)
        w._draw(force_ui=True)
        app.processEvents()

        # 1. Protected zone 300m, dark theme, default clean radar (SHOW DETAIL off)
        assert w.map.renderer.protected_radius_m == pytest.approx(PROTECTED_ZONE_RADIUS_M)
        assert not w.map.btn_detail.isChecked()
        assert theme.BG.startswith("#0")

        # 2. SHOW DETAIL, Sweep, Grid, Trails, Chart toggles work cleanly without paint error
        w.map.btn_detail.setChecked(True)
        w.map.btn_sweep.setChecked(True)
        w.map.btn_grid.setChecked(True)
        w.map.btn_trails.setChecked(True)
        w.map.viewport.repaint()
        app.processEvents()
        assert w.map.renderer.show_detail and w.map.renderer.show_sweep
        w.map.btn_sweep.setChecked(False)

        # 3. Chart loader works when generated terrain exists
        if find_terrain_dir("", ROOT) is not None:
            ch = load_radar_chart("", ROOT, max_px=512)
            assert ch is not None and not ch.image.isNull() and ch.half_m > 0

        # 4. RADAR <-> 3D switching
        w.map.btn_3d.click()
        app.processEvents()
        assert w.view_tabs.currentWidget() is w.map3d
        w.map3d.modeRadarRequested.emit()
        app.processEvents()
        assert w.view_tabs.currentWidget() is w.map

        # 5. TABLES button switches right-bottom between Camera and Tables
        w.map.btn_tables.setChecked(True)
        app.processEvents()
        assert w.right_stack.currentIndex() == 1
        w.map.btn_tables.setChecked(False)
        app.processEvents()
        assert w.right_stack.currentIndex() == 0

        # 6. Center mode cycling BASE -> TRK -> FREE
        w.map.set_center_mode("BASE")
        w.map.btn_center.click()
        assert w.map.renderer.center_mode == "TRK"
        w.map.btn_center.click()
        assert w.map.renderer.center_mode == "FREE"
        w.map.btn_center.click()
        assert w.map.renderer.center_mode == "BASE"

        # 7. Zoom slider adjusts range_m
        r_before = w.map.renderer.range_m
        w.map.zoom_slider.setValue(900)
        assert w.map.renderer.range_m < r_before

        # 8. TRACKS table, TARGET QUEUE click, Callout box, COMMS log
        tp = w.tactical_top
        assert tp.tbl_tracks.rowCount() == 2
        assert tp.tbl_queue.rowCount() == 1
        tp._on_queue_row_clicked(0, 0)
        assert tp.callout.val_ksisr_idx.text() == "1"
        assert tp.callout.val_ksisr_flt.text() == "00:05"
        assert tp.callout.val_tgt_spd.text() != "---"
        assert tp.callout.val_ksisr_spd.text() != "---"
        assert "KSISR 1 launched" in tp.comms.toPlainText()

        # 9. Camera HUD populated with AGL altitude, speed, acceleration (G + direction), throttle, LAT/LON
        hud = w.camera._hud
        assert hud.ksisr_index == 1
        assert math.isfinite(hud.alt_agl_m) and math.isfinite(hud.vel_kmh)
        assert math.isfinite(hud.acc_g) and hud.acc_g >= 0.0
        assert math.isfinite(hud.acc_fwd_g) and math.isfinite(hud.acc_right_g)
        assert math.isfinite(hud.throttle_pct) and math.isfinite(hud.lat_deg) and math.isfinite(hud.lon_deg)
        w.camera.repaint()
        app.processEvents()
    finally:
        w.close()


def test_radar_chart_origin_matching_and_hires_tiles(app, tmp_path):
    import json
    from PySide6.QtGui import QColor, QImage

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "origin.json").write_text(
        json.dumps({"lat_deg": 36.721893, "lon_deg": 127.495898, "alt_m": 60.0}) + "\n"
    )
    gen = tmp_path / "sim" / "gazebo" / "generated"
    for name in ("terrain_sat_google_36.63720_127.48970", "terrain_sat_google_36.72189_127.49590"):
        d = gen / name
        m = d / "meshes"
        m.mkdir(parents=True)
        (d / "terrain.json").write_text(json.dumps({
            "spec": {"half_m": 1000.0, "tile_m": 1000.0},
            "provider": "google",
        }))
        for i in range(2):
            for j in range(2):
                img = QImage(256, 256, QImage.Format_RGB32)
                img.fill(QColor(40 + 60 * i, 80 + 60 * j, 120))
                assert img.save(str(m / f"tile_{i}_{j}.jpg"))

    assert find_terrain_dir("", tmp_path).name == "terrain_sat_google_36.72189_127.49590"
    assert find_terrain_dir("sat:google", tmp_path).name == "terrain_sat_google_36.72189_127.49590"
    assert find_terrain_dir("sat:google:36.63720,127.48970", tmp_path).name == "terrain_sat_google_36.63720_127.48970"

    ch = load_radar_chart("", tmp_path, max_px=256)
    assert ch is not None and ch.half_m == pytest.approx(1000.0) and ch.n_tiles == 2
    t00 = ch.get_tile(0, 0)
    assert t00 is not None and t00.width() == 256 and t00.height() == 256
    assert ch.get_tile(0, 0) is t00  # cached instance
    assert ch.get_tile(-1, 0) is None and ch.get_tile(2, 0) is None


def test_radar_uses_live_scans_not_ekf_and_drops_after_impact():
    from core.geo import GeoFrame, Origin
    from core.io_schema import Measurement
    from core.planner_api import PlannerParams
    from gui.radar_tracks import RADAR_IMPACT_TIMEOUT_S, RADAR_TRACK_TIMEOUT_S
    from gui.ros_live import LiveState
    from ros2_nodes.codec import measurement_to_json

    # 1. Radar track uses live scanned radar_pos, ignoring drifted EKF est_pos
    snap = FrameSnapshot(
        t_now_s=25.0, t0_s=0.0, source_name="Gazebo · air_approach_glide",
        has_truth=True, tracking=True, phase="go", t_go_s=10.0,
        est_pos=np.array([999.0, 999.0, 80.0]), est_vel=np.array([-25.0, 0.0, 0.0]),
        radar_pos=np.array([500.0, 0.0, 75.0]), radar_vel=np.array([-10.0, 0.0, -2.0]),
        radar_t_s=24.9,
        drone_pos=np.array([200.0, 0.0, 50.0]), drone_vel=np.array([20.0, 0.0, 0.0]),
        base_enu=np.zeros(3),
    )
    tracks, queue = extract_tactical_state(snap)
    tgt = [t for t in tracks if t.is_target]
    assert len(tgt) == 1
    assert np.allclose(tgt[0].pos_enu, [500.0, 0.0, 75.0])
    assert tgt[0].range_m == pytest.approx(500.0)
    assert len(queue) == 1

    # 2. After impact + ground contact (no fresh scans), both Track 0001 and KSISR 1 are absent from radar
    snap_hit = FrameSnapshot(
        t_now_s=25.0 + RADAR_IMPACT_TIMEOUT_S + 0.2, t0_s=0.0, source_name="Gazebo · air_approach_glide",
        has_truth=True, tracking=True, phase="hover", t_go_s=10.0,
        est_pos=np.array([1500.0, 1500.0, 80.0]), est_vel=np.array([-25.0, 0.0, 0.0]),
        radar_pos=np.array([500.0, 0.0, 5.0]), radar_vel=np.array([0.0, 0.0, -10.0]),
        radar_t_s=25.0, target_impacted=True,
        drone_pos=np.array([500.0, 0.0, 0.2]), drone_vel=np.zeros(3),
        base_enu=np.zeros(3),
    )
    tracks_hit, queue_hit = extract_tactical_state(snap_hit)
    assert not any(t.is_target for t in tracks_hit)
    assert not any(t.is_ksisr for t in tracks_hit)
    assert queue_hit == []

    # 3. Normal radar loss (outside range > RADAR_TRACK_TIMEOUT_S) also drops track without drifting along EKF
    snap_lost = FrameSnapshot(
        t_now_s=30.0 + RADAR_TRACK_TIMEOUT_S + 0.5, t0_s=0.0, source_name="Gazebo · air_approach_glide",
        has_truth=True, tracking=True, phase="go", t_go_s=10.0,
        est_pos=np.array([2000.0, 0.0, 80.0]), est_vel=np.array([-20.0, 0.0, 0.0]),
        radar_pos=np.array([1000.0, 0.0, 80.0]), radar_vel=np.array([-20.0, 0.0, 0.0]),
        radar_t_s=30.0,
        base_enu=np.zeros(3),
    )
    tracks_lost, _ = extract_tactical_state(snap_lost)
    assert not any(t.is_target for t in tracks_lost)

    # 4. LiveState exposes live post-Launch radar scans even in open-loop mode and records impact
    fr = GeoFrame(Origin(36.721893, 127.495898, 60.0))
    ls = LiveState(fr, PlannerParams(), "air_approach_glide")
    ls.on_status('{"phase":"go","t_go":10.0,"closed_loop":false,"tracking":true}')
    lat, lon, alt = fr.enu_to_geodetic([300.0, 400.0, 70.0])
    m = Measurement(t_meas_s=15.0, t_rx_s=15.0, lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
                    vN_mps=0.0, vE_mps=-15.0, vD_mps=0.0, sigN_m=1.0, sigE_m=1.0, sigD_m=1.0, clock="SIM")
    ls.on_measurement(measurement_to_json(m), 15.0)
    ls.on_estimate(15.0, (900.0, 900.0, 80.0), (-20.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    s_live = ls.snapshot()
    assert s_live.radar_pos is not None and np.allclose(s_live.radar_pos[:2], [300.0, 400.0], atol=0.5)
    assert s_live.radar_t_s == pytest.approx(15.0)
    assert not s_live.target_impacted
    ls.on_impact('{"hit":true}', 16.0)
    s_after = ls.snapshot()
    assert s_after.target_impacted is True


def test_camera_hud_acceleration_live_and_paint(app):
    from core.geo import GeoFrame, Origin
    from core.planner_api import PlannerParams
    from gui.camera_view import CameraHudData, CameraView
    from gui.ros_live import LiveState

    fr = GeoFrame(Origin(36.721893, 127.495898, 60.0))
    ls = LiveState(fr, PlannerParams(), "air_approach_glide")
    ls.on_drone(1.0, (0.0, 0.0, 20.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    s0 = ls.snapshot()
    assert s0.drone_acc is not None and np.allclose(s0.drone_acc, [0.0, 0.0, 0.0])

    # Velocity change of (3, 4, 0) m/s over dt=0.1 s -> a_raw = (30, 40, 0), |a| = 50 m/s^2
    ls.on_drone(1.1, (0.15, 0.2, 20.0), (3.0, 4.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    s1 = ls.snapshot()
    assert s1.drone_acc is not None
    assert np.allclose(s1.drone_acc, [30.0, 40.0, 0.0], atol=1e-6)
    assert float(np.linalg.norm(s1.drone_acc)) == pytest.approx(50.0, rel=1e-6)

    cam = CameraView()
    try:
        cam.resize(280, 200)
        cam.show()
        # Low-G forward-right, mid-G braking-left, and high-G saturated (> 2.5 G) states
        for ag, af, ar in ((0.85, 0.6, 0.5), (1.80, -1.5, -0.9), (3.40, 3.0, 1.5)):
            cam.set_hud(CameraHudData(
                ksisr_index=1, alt_agl_m=45.0, vel_kmh=120.0,
                acc_g=ag, acc_fwd_g=af, acc_right_g=ar,
                throttle_pct=82.0, roll_deg=10.0, pitch_deg=-5.0,
                lat_deg=36.72189, lon_deg=127.49590,
            ))
            cam.repaint()
            app.processEvents()
        # Also verify NaN fallback rendering ("--- G" + centered neutral dot)
        cam.set_hud(CameraHudData())
        cam.repaint()
        app.processEvents()
    finally:
        cam.close()


def test_continuous_simulation_auto_go_never_fires_duplicate_go(app):
    """Regression test: after Run 1 finishes, starting Run 2 must not re-fire lets_go()
    while waiting for the 2 Hz /chase/status transition from 'tracking' to 'go'."""
    from gui.main_window import MainWindow
    from gui.session import Session

    s = Session(ROOT, settings=legacy_settings(ROOT))
    w = MainWindow(s)
    w.tick_timer.stop()
    w.cam_timer.stop()
    try:
        # Verify heading-frame acceleration projection in _update_camera_hud (facing North: yaw=+pi/2)
        g0 = 9.80665
        snap_acc = FrameSnapshot(
            t_now_s=1.0, t0_s=0.0, source_name="Gazebo", has_truth=True, tracking=True,
            phase="go", drone_pos=np.array([0.0, 0.0, 50.0]), drone_vel=np.array([0.0, 10.0, 0.0]),
            drone_acc=np.array([g0, 2.0 * g0, 0.0]), drone_yaw=math.pi / 2.0,
        )
        w._update_camera_hud(snap_acc)
        # Facing North: +N is forward (+2 G), +E is right (+1 G)
        assert w.camera._hud.acc_fwd_g == pytest.approx(2.0, abs=1e-6)
        assert w.camera._hud.acc_right_g == pytest.approx(1.0, abs=1e-6)
        assert w.camera._hud.acc_g == pytest.approx(math.hypot(2.0, 1.0), abs=1e-6)

        # Simulate Run 1 having gone -> stopped -> Run 2 starting
        w.ed_go_dist.setText("2000")
        w._auto_go_done = True
        w._auto_go_went = True
        w._gz_finish("Run 1 stopped")
        assert w._auto_go_done is False and w._auto_go_went is False

        calls = []

        class _DummyLink:
            def go(self):
                calls.append(1)
                if len(calls) > 1:
                    raise RuntimeError("already in Go phase")
                return "Go t=10.0"

        class _DummyState:
            status = {"phase": "tracking"}

        w.gz_link = _DummyLink()
        w.gz_state = _DummyState()

        # Multiple ticks arrive while /chase/status still reports phase='tracking' (2 Hz lag)
        snap_trk = FrameSnapshot(
            t_now_s=10.0, t0_s=0.0, source_name="Gazebo", has_truth=True, tracking=True,
            phase="tracking", est_pos=np.array([1200.0, 0.0, 80.0]), base_enu=np.zeros(3),
        )
        for _ in range(5):
            w._auto_go_step(snap_trk)
        assert len(calls) == 1

        # Even if lets_go() is invoked again manually before status updates, no modal error is raised
        w.lets_go()
        assert len(calls) == 2
    finally:
        w.gz_link = w.gz_state = None
        w.close()


def test_post_impact_ksisr_drop_fov_cut_and_mission_accomplished(app):
    """End-to-end verification of post-impact flow:
    1) On impact: KSISR 1 drops immediately from radar and its camera FOV cuts to SIGNAL LOST.
    2) Target 0001 remains visible on radar while falling, then drops after ground contact.
    3) 5 s after Target 0001 disappears from radar: MISSION ACCOMPLISHED triggers & auto-stops Gazebo,
       preserving the accomplished UI screen until reset/next run.
    """
    from core.geo import GeoFrame, Origin
    from core.io_schema import Measurement
    from core.planner_api import PlannerParams
    from gui.radar_tracks import RADAR_IMPACT_TIMEOUT_S
    from gui.ros_live import LiveState
    from gui.snapshot import MISSION_CONFIRM_DELAY_S, mission_state
    from ros2_nodes.codec import measurement_to_json

    fr = GeoFrame(Origin(36.721893, 127.495898, 60.0))
    ls = LiveState(fr, PlannerParams(), "air_approach_glide")
    ls.on_status('{"phase":"go","t_go":10.0,"closed_loop":false,"tracking":true}')

    def _push_scan(t_s: float, e: float, n: float, u: float, vz: float = 0.0):
        lat, lon, alt = fr.enu_to_geodetic([e, n, u])
        m = Measurement(t_meas_s=t_s, t_rx_s=t_s, lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
                        vN_mps=0.0, vE_mps=-10.0, vD_mps=-vz, sigN_m=1.0, sigE_m=1.0, sigD_m=1.0, clock="SIM")
        ls.on_measurement(measurement_to_json(m), t_s)

    # Pre-impact: both target and KSISR on radar, live camera frame active
    ls.on_drone(15.0, (480.0, 0.0, 70.0), (25.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    ls.on_truth(15.0, (500.0, 0.0, 70.0), (-10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    _push_scan(15.0, 500.0, 0.0, 70.0)
    rgb = np.full((64, 80, 3), 120, dtype=np.uint8)
    ls.on_image(15.0, rgb)
    assert ls.latest_image()[0] is not None
    tracks_pre, queue_pre = extract_tactical_state(ls.snapshot())
    assert {t.track_id for t in tracks_pre} == {"0001", "KSISR 1"}
    assert len(queue_pre) == 1 and queue_pre[0].status == "FLY"

    # Impact at t = 16.0: KSISR 1 drops from radar & camera FOV is immediately severed
    _push_scan(16.0, 490.0, 0.0, 68.0, vz=-2.0)
    ls.on_impact('{"hit":true}', 16.0)
    assert ls.fov_disconnected is True
    assert ls.latest_image()[0] is None
    # Late Gazebo frames/detections after impact must be ignored
    ls.on_image(16.1, rgb)
    assert ls.latest_image()[0] is None

    # Target still falling at t = 16.5 (live radar scan arriving): only Track 0001 on radar
    ls.on_truth(16.5, (485.0, 0.0, 45.0), (-5.0, 0.0, -15.0), (0.0, 0.0, 0.0, 1.0))
    _push_scan(16.5, 485.0, 0.0, 45.0, vz=-15.0)
    snap_fall = ls.snapshot()
    assert snap_fall.target_impacted and not snap_fall.mission_accomplished
    assert math.isnan(snap_fall.t_target_lost_s)
    tracks_fall, queue_fall = extract_tactical_state(snap_fall)
    assert [t.track_id for t in tracks_fall] == ["0001"]
    assert len(queue_fall) == 1 and queue_fall[0].status == "HIT"

    # Target hits ground -> scans stop after t = 16.5 -> disappears after RADAR_IMPACT_TIMEOUT_S (0.8 s)
    t_lost = 16.5 + RADAR_IMPACT_TIMEOUT_S + 0.1
    ls.on_truth(t_lost, (480.0, 0.0, 0.2), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    snap_lost = ls.snapshot()
    tracks_lost, queue_lost = extract_tactical_state(snap_lost)
    assert tracks_lost == [] and queue_lost == []
    assert snap_lost.t_target_lost_s == pytest.approx(t_lost)
    assert not snap_lost.mission_accomplished

    # 3.0 s after target disappeared: still confirming (not yet accomplished)
    ls.on_truth(t_lost + 3.0, (480.0, 0.0, 0.2), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    snap_wait = ls.snapshot()
    assert not snap_wait.mission_accomplished

    # 5.0 s after target disappeared: MISSION ACCOMPLISHED
    t_done = t_lost + MISSION_CONFIRM_DELAY_S
    ls.on_truth(t_done, (480.0, 0.0, 0.2), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    snap_done = ls.snapshot()
    assert snap_done.mission_accomplished is True
    assert snap_done.t_accomplished_s == pytest.approx(t_done)
    assert mission_state(snap_done) == "accomplished"

    # Verify MainWindow UI widgets (CameraView SIGNAL LOST, Radar banner, MissionBar, COMMS, auto-stop Gazebo)
    s = Session(ROOT, settings=legacy_settings(ROOT))
    w = MainWindow(s)
    w.tick_timer.stop()
    w.cam_timer.stop()
    stop_calls = []

    class _DummyProc:
        lines = []
        def running(self):
            return True

    class _DummyLink:
        def close(self):
            pass

    try:
        w.resize(1500, 900)
        w.show()
        w.gz_state = ls
        w.gz_link = _DummyLink()
        w.gz_proc = _DummyProc()
        orig_stop = w.stop_gazebo
        w.stop_gazebo = lambda: stop_calls.append(1)

        # Render countdown state first, then accomplished state
        w._gz_tick()
        app.processEvents()
        assert len(stop_calls) == 1
        assert w.camera.signal_lost is True
        assert w.camera.has_image is False
        assert w.mission_bar.chip.state == "accomplished"
        assert "MISSION ACCOMPLISHED" in w.mission_bar.chip.text()
        assert "MISSION ACCOMPLISHED" in w.tactical_top.comms.toPlainText()
        w.map.viewport.repaint()
        w.camera.repaint()
        app.processEvents()

        # After Gazebo finishes stopping, accomplished screen stays preserved until reset()
        w.stop_gazebo = orig_stop
        w._gz_finish("Gazebo stopped (exit 0)")
        app.processEvents()
        assert w.gz_state is None
        assert w.camera.signal_lost is True
        assert w.mission_bar.chip.state == "accomplished"
        assert w._last_snap is not None and w._last_snap.mission_accomplished is True
        assert "Gazebo disconnected" in w.tactical_top.comms.toPlainText()

        # Reset clears accomplished state cleanly for next run
        w.reset()
        assert w.camera.signal_lost is False
        assert w._mission_accomplished_snap is None
    finally:
        w.gz_state = w.gz_link = w.gz_proc = None
        w.close()


def test_internal_session_post_impact_fall_and_5s_confirmation():
    """Internal GUI Session simulates ballistic target fall -> radar loss -> 5 s confirmation -> MISSION ACCOMPLISHED."""
    from gui.radar_tracks import RADAR_IMPACT_TIMEOUT_S
    from gui.snapshot import MISSION_CONFIRM_DELAY_S

    s = Session(ROOT, settings=legacy_settings(ROOT))
    s.load_scenario(s.list_scenarios()["air_approach_glide"], 1)
    s.seek(5.0)
    # Trigger impact at 50 m altitude
    s._begin_post_impact(s.t_now, np.array([500.0, 0.0, 50.0]), np.array([-15.0, 0.0, 0.0]))
    snap0 = s.snapshot()
    assert snap0.target_impacted and not snap0.mission_accomplished and not s.finished

    # Step 0.5 s: target still airborne & visible on radar, KSISR 1 already dropped
    s.advance(0.5)
    snap_air = s.snapshot()
    tracks_air, _ = extract_tactical_state(snap_air)
    assert [t.track_id for t in tracks_air] == ["0001"]
    assert not snap_air.mission_accomplished

    # Advance until ground contact + radar timeout + 5 s confirmation (well under 15 s total from 50 m)
    for _ in range(150):
        s.advance(0.1)
        if s.finished:
            break
    snap_end = s.snapshot()
    assert snap_end.mission_accomplished is True
    assert s.finished is True
    assert math.isfinite(snap_end.t_target_lost_s)
    assert snap_end.t_accomplished_s - snap_end.t_target_lost_s >= MISSION_CONFIRM_DELAY_S - 1e-6
    assert snap_end.t_target_lost_s - snap_end.t_impact_s >= RADAR_IMPACT_TIMEOUT_S
    tracks_end, queue_end = extract_tactical_state(snap_end)
    assert tracks_end == [] and queue_end == []
