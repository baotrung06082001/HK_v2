"""Tests for GUI Gazebo mode: pure logic (launch command, camera model, LiveState) and offscreen camera/panel widgets."""
from __future__ import annotations

import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.geo import GeoFrame
from core.planner_api import PlannerParams

ROOT = Path(__file__).resolve().parents[1]


def frame() -> GeoFrame:
    return GeoFrame.from_json(ROOT / "configs" / "origin.json")


# ---------------------------------------------------------------- camera model
def test_camera_model_copy_follows_planner_camera(tmp_path):
    from sim.gazebo_model import camera_image_size, write_camera_model
    d = write_camera_model(tmp_path, cam_tilt_deg=10.0, fov_h_deg=80.0, fov_v_deg=50.0, width=800, rate_hz=12)
    root = ET.parse(d / "model.sdf").getroot()
    link = root.find("./model/link[@name='cam_link']")
    pose = [float(x) for x in link.find("pose").text.split()]
    assert pose[4] == pytest.approx(10.0) and pose[:3] == [0.12, 0.0, -0.03]
    cam = link.find("./sensor/camera")
    hfov = float(cam.find("horizontal_fov").text)
    w, h = int(cam.find("image/width").text), int(cam.find("image/height").text)
    assert math.degrees(hfov) == pytest.approx(80.0, abs=1e-4) and w == 800
    assert math.degrees(2 * math.atan(math.tan(hfov / 2) * h / w)) == pytest.approx(50.0, abs=0.2)
    assert float(link.find("./sensor/update_rate").text) == 12
    assert (d / "model.config").exists()
    assert camera_image_size(90, 60, 960) == (960, 554)
    with pytest.raises(ValueError):
        camera_image_size(90, 175)


# ---------------------------------------------------------------- launch builder
def _settings():
    from gui.params import GuiSettings
    return GuiSettings.default(ROOT)


def test_build_launch_maps_gui_settings(tmp_path):
    from gui.gazebo_launch import GazeboOptions, build_launch
    s = _settings()
    scn = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
    plan = build_launch(ROOT, s, frame(), scn, 3, ROOT / "configs" / "link_long_range.yaml", (1000.0, 0.0, 200.0),
                        GazeboOptions(log_dir=tmp_path))
    a = plan.argv
    assert a[1].endswith("run_chase_sim.sh") and "--headless" in a and "--rviz" not in a and "--open-loop" in a and "--closed-loop" not in a
    assert a[a.index("--go-after") + 1] == "-1" and a[a.index("--scenario") + 1] == str(scn)
    scn_p = [a[i + 1] for i, x in enumerate(a) if x == "--scn-param"]
    assert "seed:=3" in scn_p and "start_enu:=[1000.0,0.0,200.0]" in scn_p and "psi_deg:=180.0" in scn_p
    assert f"v_max_mps:={s.target.v_max_mps!r}" in scn_p and "override_start:=true" in scn_p
    vi = a[a.index("--vi-param") + 1]
    assert vi == "hold_enu:=[5.0,5.0,5.0]"
    chase = a[a.index("--") + 1:]
    # SITL-safe: "standard" dynamics and measured tau; offset and camera follow GUI
    std = PlannerParams()
    assert plan.planner.v_max_mps == std.v_max_mps and plan.planner.tilt_max_deg == std.tilt_max_deg
    assert plan.planner.tau_dyn_s == 0.0 and plan.planner.tau_link_s == std.tau_link_s > 0      # SITL measured: lag ~= tau_link
    assert plan.planner.offset_dx_m == s.planner.offset_dx_m
    # Auto camera tilt: recomputed at Start for Gazebo iris drag (standard preset), not GUI ideal drone
    from core.planner_api import auto_cam_tilt_deg
    assert s.auto_cam_tilt and plan.planner.cam_tilt_deg == auto_cam_tilt_deg(s.target.v_max_mps, plan.planner)
    assert any("camera pitch auto" in n for n in plan.notes)
    assert plan.planner.u_min_m == 3.0                                                    # Gazebo ground at U = 0
    # Flying target (U = 200 m): preserve GUI offset_h / min_clear
    assert plan.planner.offset_h_m == s.planner.offset_h_m and plan.planner.min_clear_over_car_m == s.planner.min_clear_over_car_m
    assert f"planner.offset_dx_m:={s.planner.offset_dx_m!r}" in chase and "planner.v_max_mps:=20.0" not in chase
    assert f"planner.cam_tilt_deg:={plan.planner.cam_tilt_deg!r}" in chase
    assert plan.warnings == []
    # Camera model and tracker YAML written and round-trip cleanly
    from core.ekf import TrackerConfig
    assert TrackerConfig.from_yaml(tmp_path / "tracker_gui.yaml") == s.tracker
    pitch = float(ET.parse(tmp_path / "models" / "iris_fixed_cam" / "model.sdf").getroot()
                  .find("./model/link[@name='cam_link']/pose").text.split()[4])
    assert pitch == pytest.approx(plan.planner.cam_tilt_deg)
    assert plan.env["LOG_DIR"] == str(tmp_path)


def test_build_launch_options_and_guards(tmp_path):
    from gui.gazebo_launch import GazeboOptions, build_launch
    s = replace(_settings(), closed_loop=False)
    scn = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
    link = ROOT / "configs" / "link_long_range.yaml"
    plan = build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0),
                        GazeboOptions(show_gazebo=True, rviz=True, sitl_safe_dynamics=False, log_dir=tmp_path))
    assert "--headless" not in plan.argv and "--rviz" in plan.argv and "--open-loop" in plan.argv
    assert plan.planner.v_max_mps == s.planner.v_max_mps and plan.warnings        # FPV 40 m/s > iris SITL
    assert plan.env["CHASE_CAM_DRONE_DIST"] == plan.env["CHASE_CAM_TARGET_DIST"] == "20"   # default View offset
    e = build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, view_offset_m=35.0)).env
    assert e["CHASE_CAM_DRONE_DIST"] == e["CHASE_CAM_TARGET_DIST"] == "35"
    for bad in (0.5, 51.0):
        with pytest.raises(ValueError, match="view_offset_m"):
            build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, view_offset_m=bad))
    from core.geo import Origin
    other = GeoFrame(replace(frame().origin, lat_deg=36.7))
    with pytest.raises(ValueError, match="origin.json"):
        build_launch(ROOT, s, other, scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path))
    # Spawn directly beneath the drone start point (Drone tab), even far from Origin
    far = replace(s, drone=replace(s.drone, e_m=500.0, n_m=-250.0, u_m=30.0))
    a = build_launch(ROOT, far, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path)).argv
    assert a[a.index("--spawn") + 1] == "500.00,-250.00" and "hold_enu:=[500.0,-250.0,30.0]" in a
    off = replace(s, drone=replace(s.drone, e_m=3500.0))
    with pytest.raises(ValueError, match="outside the chase world ground"):
        build_launch(ROOT, off, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path))
    # Drone detector: GPU enabled by default (--detect gpu); empty omits flag; unknown value raises
    a = build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path)).argv
    assert a[a.index("--detect") + 1] == "gpu" and a.index("--detect") < a.index("--")
    assert "--detect" not in build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, detect="")).argv
    with pytest.raises(ValueError, match="detect"):
        build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, detect="tpu"))
    # Gazebo target model: defaults to iris; high-altitude car or car+detector adds notes; unknown raises
    p = build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path))
    assert p.argv[p.argv.index("--target") + 1] == "iris" and p.argv.index("--target") < p.argv.index("--")
    for t in ("vtol", "plane", "wing", "car"):
        p = build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 100), GazeboOptions(log_dir=tmp_path, target=t))
        assert p.argv[p.argv.index("--target") + 1] == t
        assert any("flying" in n for n in p.notes) == (t == "car")
        assert any("trained on drones" in n for n in p.notes) == (t == "car")
    p = build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, target="car"))
    assert not any("flying" in n for n in p.notes)
    with pytest.raises(ValueError, match="target"):
        build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, target="boat"))


def test_run_chase_sim_moves_spawn(tmp_path):
    """--spawn substitution snippet in run_chase_sim.sh moves drone pose in world copy."""
    import subprocess
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    seg = sh[sh.index('SPAWN_E="${SPAWN%%,*}"'):sh.index('case "$TARGET" in')]
    for spawn, z in (("500.00,-250.00", "0.195"), ("-12,7.5", "0.195")):
        script = f'set -e\nWORLD={ROOT}/sim/gazebo/worlds/chase.sdf\nLOG_DIR={tmp_path}\nSPAWN={spawn}\n' + seg + 'echo "$WORLD"'
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        w = ET.parse(r.stdout.strip()).getroot()
        e, n = spawn.split(",")
        pose = [i.find("pose").text.split() for i in w.iter("include") if i.find("name").text == "iris"][0]
        assert pose[:3] == [e, n, z]
    r = subprocess.run(["bash", "-c", f'set -e\nWORLD=x\nLOG_DIR={tmp_path}\nSPAWN=5,5\n' + seg + 'echo "$WORLD"'],
                       capture_output=True, text=True)
    assert r.stdout.strip() == "x"                                  # default: original world untouched
    r = subprocess.run(["bash", "-c", f'set -e\nWORLD=x\nLOG_DIR={tmp_path}\nSPAWN=abc\n' + seg], capture_output=True, text=True)
    assert r.returncode == 2


def test_ros_value_formats():
    from gui.gazebo_launch import ros_value
    assert ros_value(1.0) == "1.0" and ros_value(3) == "3" and ros_value(True) == "true"
    assert ros_value(1e-5) == "1e-05" and ros_value(math.inf) == ".inf" and ros_value([1, 2.5]) == "[1.0,2.5]"


# ---------------------------------------------------------------- LiveState
def _pred_json(fr: GeoFrame, t_ref: float) -> str:
    from core.io_schema import COLUMNS
    from core.predictor import ENUPrediction, TrajectoryPredictor
    n = 120
    t = t_ref + 0.5 * np.arange(1, n + 1)
    p = np.column_stack([100 - 8 * (t - t_ref), np.zeros(n), np.zeros(n)])
    v = np.tile([-8.0, 0.0, 0.0], (n, 1))
    sp = np.tile([1.0, 2.0, 0.5], (n, 1))
    pred = ENUPrediction(t_ref_s=t_ref, t_s=t, p_enu=p, v_enu=v, sigma_p_enu=sp, sigma_v_enu=0.1 * sp,
                         cov_pv_en=np.zeros((n, 4, 4)), psi_rad=np.full(n, math.pi), model="CV", clock="SIM")
    table = TrajectoryPredictor().to_table(pred, fr)
    from ros2_nodes.codec import prediction_to_json
    return prediction_to_json(table)


def test_live_state_snapshot_and_metrics():
    from gui.ros_live import LiveState, prediction_from_json
    from gui.snapshot import dashboard_values, mission_state
    fr = frame()
    prm = replace(PlannerParams(), offset_dx_m=-12.0, offset_dy_m=0.0, offset_h_m=15.0, cam_tilt_deg=45.0)
    st = LiveState(fr, prm, "straight_long")
    q_w = (0.0, 0.0, 1.0, 0.0)                       # psi = 180 deg (heading West)
    st.on_status(json.dumps(dict(phase="tracking", tracking=True, t_go=None, model="CV", plan_status=None)))
    st.on_truth(10.0, (100.0, 0.0, 0.0), (-8.0, 0.0, 0.0), q_w)
    st.on_drone(10.0, (5.0, 5.0, 10.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    s = st.snapshot()
    assert s.phase == "tracking" and s.tracking and mission_state(s) == "tracking"
    assert not math.isfinite(s.d_true_now_m) and s.truth_now[0] == 100.0
    # Prediction table JSON -> ENU conversion and diagonal covariance from sigma
    tab, pred = prediction_from_json(_pred_json(fr, 10.0), fr)
    assert len(pred) == 120 and pred.p_enu[0, 0] == pytest.approx(96.0, abs=0.01)
    assert pred.cov_pv_en[0, 0, 0] == pytest.approx(1.0, rel=1e-3) and pred.cov_pv_en[0, 1, 1] == pytest.approx(4.0, rel=1e-3)
    assert pred.psi_rad[0] == pytest.approx(math.pi)
    st.on_prediction(_pred_json(fr, 10.0))
    # Go: drone at exact follow point (car + R(psi) * [-12, 0] + 15 m), matched velocity, facing target, 45 deg tilt sees target
    st.on_status(json.dumps(dict(phase="go", tracking=True, t_go=10.0, model="CV", plan_status="follow",
                                 arrived=True, t_arrive_s=1.0)))           # ARRIVED reported by chase_node
    st.on_estimate(11.0, (92.0, 0.0, 0.0), (-8.0, 0.0, 0.0), (0, 0, 0, 1))
    # Body rotated psi = 180 deg (body +x facing West toward target)
    st.on_drone(11.0, (104.0, 0.0, 15.0), (-8.0, 0.0, 0.0), q_w)
    st.on_truth(11.0, (92.0, 0.0, 0.0), (-8.0, 0.0, 0.0), q_w)
    s = st.snapshot()
    assert s.phase == "go" and s.t_go_s == 10.0
    assert s.t_arrive_true_s == pytest.approx(1.0) and s.t_arrive_pred_s == pytest.approx(1.0)
    assert s.in_fov_now is True and s.fov_fraction == 1.0
    assert s.d_true_now_m == pytest.approx(math.hypot(12, 15))
    assert s.pred is not None and len(s.truth_path) == 2 and len(s.drone_path) == 2
    assert dashboard_values(s)["source"] == "truth"
    # Drone facing away -> target outside FOV
    st.on_drone(12.0, (104.0, 0.0, 15.0), (-8.0, 0.0, 0.0), (0, 0, 0, 1))
    st.on_truth(12.0, (92.0, 0.0, 0.0), (-8.0, 0.0, 0.0), q_w)
    s = st.snapshot()
    assert s.in_fov_now is False and s.fov_fraction == pytest.approx(0.5)
    # Malformed messages do not corrupt state
    st.on_prediction("{bad")
    st.on_measurement("{bad", 12.0)
    assert len(st.errors) == 2 and st.snapshot().pred is not None


def test_live_state_shows_preview_before_go_then_flight_plan():
    """Before Go, GUI displays preview plan (/chase/plan/preview); once flight plan (/chase/plan) arrives,
    flight plan takes precedence and late previews are ignored."""
    from core.planner_api import PlanTable
    from gui.ros_live import LiveState
    from ros2_nodes.codec import plan_to_json

    def plan(t0, e):
        n = 5
        return PlanTable(t_s=t0 + 0.1 * np.arange(n), p_enu=np.column_stack([np.full(n, e), np.zeros(n), np.zeros(n)]),
                         v_enu=np.zeros((n, 3)), a_enu=np.zeros((n, 3)), yaw_rad=np.zeros(n), phase=np.zeros(n, int),
                         t_ref_s=t0, planner="x", info=dict(status="ok"))
    st = LiveState(frame(), PlannerParams())
    assert st.snapshot().plan is None
    st.on_preview(plan_to_json(plan(1.0, 7.0)))
    s = st.snapshot()
    assert s.plan is not None and s.plan.p_enu[0, 0] == 7.0 and s.plan_version == 1
    st.on_plan(plan_to_json(plan(2.0, 9.0)))
    st.on_preview(plan_to_json(plan(2.1, 7.0)))                # late preview after Go: ignored
    s = st.snapshot()
    assert s.plan.p_enu[0, 0] == 9.0 and s.plan_version == 2
    st.on_preview("{bad")
    assert len(st.errors) == 1


def test_live_state_detection_and_camera_overlay():
    """detector_node bboxes render on CameraView: image-to-widget coordinate transform and stale-bbox hiding."""
    from PySide6.QtCore import QRectF
    from PySide6.QtWidgets import QApplication
    from gui.camera_view import DET_STALE_S, CameraView, bbox_to_widget
    from gui.ros_live import LiveState
    from ros2_nodes.codec import detection_to_json
    app = QApplication.instance() or QApplication([])
    st = LiveState(frame(), PlannerParams())
    assert st.latest_detection() is None
    st.on_detection(detection_to_json(dict(t=10.0, state="TRACK", track_id=2, conf=0.7, bbox=[624, 360, 648, 372],
                                           width=1248, height=720, pipeline_ms=50.0, n=1)))
    d = st.latest_detection()
    assert d["bbox"] == [624.0, 360.0, 648.0, 372.0] and st.n_detections == 1
    st.on_detection("{bad")
    assert st.latest_detection() is d and len(st.errors) == 1
    r = bbox_to_widget(d["bbox"], 1248, 720, QRectF(10, 20, 624, 360))       # rendered at 1/2 scale, offset (10, 20)
    assert (r.left(), r.top(), r.width(), r.height()) == (322.0, 200.0, 12.0, 6.0)
    r2 = bbox_to_widget([0, 0, 624, 360], 1248, 720, QRectF(0, 0, 1248, 720), 624, 360)   # detector ran on downscaled image
    assert (r2.width(), r2.height()) == (1248.0, 720.0)
    cam = CameraView()
    cam.resize(640, 400)
    cam.set_frame(np.zeros((720, 1248, 3), np.uint8), 10.2, 1)
    cam.set_detection(d)
    assert cam.visible_bbox() == d["bbox"]
    cam.grab()                                                                 # paintEvent runs with overlay
    cam.set_frame(np.zeros((720, 1248, 3), np.uint8), 10.0 + DET_STALE_S + 0.1, 2)
    assert cam.visible_bbox() is None                                          # stale bbox: hidden
    cam.set_detection(dict(d, t=10.7, bbox=None, state="SEARCH", n=2))
    assert cam.visible_bbox() is None
    cam.grab()
    cam.clear()
    assert cam.visible_bbox() is None


def test_live_state_measurement_and_image():
    from core.io_schema import Measurement
    from gui.ros_live import LiveState
    from ros2_nodes.codec import measurement_to_json
    fr = frame()
    st = LiveState(fr, PlannerParams())
    lat, lon, alt = fr.enu_to_geodetic([200.0, 50.0, 0.0])
    m = Measurement(t_meas_s=4.8, t_rx_s=5.0, lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
                    vN_mps=0.0, vE_mps=-8.0, vD_mps=0.0, clock="SIM")
    st.on_measurement(measurement_to_json(m), 5.0)
    s = st.snapshot()
    assert s.meas_pos[:2] == pytest.approx([200.0, 50.0], abs=0.01) and s.meas_vel[0] == pytest.approx(-8.0, abs=0.01)
    assert len(s.recent_events) == 1 and s.recent_events[0].delay_s == pytest.approx(0.2)
    assert s.log_version == 1
    img = np.zeros((4, 6, 3), np.uint8)
    st.on_image(5.1, img)
    a, t, ver = st.latest_image()
    assert a is img and t == 5.1 and ver == 1


# ---------------------------------------------------------------- widget (offscreen)
@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_camera_view_is_default_and_tables_toggle(qapp):
    from gui.main_window import MainWindow
    from gui.session import Session
    w = MainWindow(Session(ROOT))
    try:
        assert w.right_stack.currentWidget().isAncestorOf(w.camera) and not w.camera.has_image
        assert w.ctrl_tabs.tabText(0) == "Mission" and w.mission_tab.isAncestorOf(w.gz_panel)
        w.btn_tables.setChecked(True)
        assert w.right_stack.currentWidget() is w.tables_tabs
        w.btn_tables.setChecked(False)
        assert w.right_stack.currentWidget().isAncestorOf(w.camera)
        rgb = np.zeros((90, 160, 3), np.uint8)
        rgb[40:50, 70:90, 0] = 220
        w.camera.set_frame(rgb, 3.0, 1)
        assert w.camera.has_image
        img = w.camera.grab().toImage()
        assert img.width() > 0
        w.camera.clear()
        assert not w.camera.has_image
        assert not w.gz_mode
    finally:
        w.close()


@pytest.mark.skipif(os.environ.get("DRONE_CHASE_E2E") != "1", reason="Live E2E (Gazebo + SITL, ~3 min): set DRONE_CHASE_E2E=1")
def test_e2e_gui_drives_gazebo(qapp, tmp_path):
    """GUI launches headless Gazebo with its scenario/params, receives camera frames, triggers Let's go, and reaches follow point."""
    from ros2_nodes.codec import T_CAM_IMAGE  # noqa: F401  (requires sourced ROS)
    from gui.gazebo_launch import GazeboOptions
    from gui.main_window import MainWindow
    from gui.session import Session
    from PySide6.QtCore import QCoreApplication
    import time as _t
    s = Session(ROOT)
    s.load_scenario(s.list_scenarios()["straight_long"], 1)
    s.set_target(e_m=400.0, n_m=0.0, u_m=0.0, psi_deg=180.0, v_max_mps=8.0)
    s.set_param("planner.offset_h_m", 10.0)          # ground target: follow 10 m above, camera tilt 20 deg (!= 45 deg default)
    s.set_param("planner.cam_tilt_deg", 20.0)
    w = MainWindow(s)

    def pump(cond, timeout):
        t_end = _t.monotonic() + timeout
        while _t.monotonic() < t_end:
            QCoreApplication.processEvents()
            w._tick()
            if cond():
                return True
            _t.sleep(0.03)
        return False
    try:
        w.start_gazebo(GazeboOptions(log_dir=tmp_path))
        assert w.gz_mode
        assert pump(lambda: w.camera.has_image, 120), "no camera image"
        assert w.gz_state.image.shape[1] == 960, "Gazebo used the repo model, not the GUI-generated camera"
        # car starts only after the drone is READY at its hold point -> EKF tracking -> "Let's go" enabled
        assert pump(lambda: w.act_go.isEnabled(), 240), "EKF never initialised"
        pump(lambda: False, 3)
        w.lets_go()
        assert pump(lambda: w._last_snap.phase == "go", 10), "Let's go not accepted"
        assert pump(lambda: math.isfinite(w._last_snap.t_arrive_true_s), 120), "drone never reached the follow point"
        pump(lambda: False, 15)
        snap = w._last_snap
        assert snap.drone_pos[2] > 5.0, f"drone too low: U = {snap.drone_pos[2]:.1f} m"
        assert snap.d_true_now_m < 60.0, f"drone lost the car: {snap.d_true_now_m:.0f} m"
        assert snap.fov_fraction > 0.7
        w.grab().save(str(tmp_path / "gui_gazebo.png"))
    finally:
        w.stop_gazebo()
        pump(lambda: not w.gz_mode, 60)
        w.close()
    # chase_monitor (same camera params) detects red car in rendered frames matching geometric FOV
    cam = json.loads((tmp_path / "chase_summary.json").read_text())["camera"]
    assert cam["n_img_after_arrive"] > 50 and cam["visible_ratio_after_arrive"] > 0.9, cam


# ------------------------------------------------------------------ one-command launch (gui/app.py --gazebo ..., scripts/run_all.sh)
def test_cli_target_and_param_parsing():
    from gui.app import build_parser, parse_param, parse_target
    kw = parse_target("400,0,0,180,8")
    assert kw == dict(override_start=True, start_frame="enu", e_m=400.0, n_m=0.0, u_m=0.0, psi_deg=180.0, v_max_mps=8.0)
    assert "psi_deg" not in parse_target("1,2,3")
    with pytest.raises(ValueError):
        parse_target("1,2")
    assert parse_param("planner.offset_h_m=10") == ("planner.offset_h_m", 10.0)
    assert parse_param("closed_loop=false") == ("closed_loop", False)
    with pytest.raises(ValueError):
        parse_param("planner.offset_h_m")
    a = build_parser().parse_args(["--gazebo", "--gz-go-after", "3", "--param", "a=1", "--param", "b=2",
                                   "--seed", "1", "--seed", "4"])
    assert a.gazebo and a.gz_go_after == 3.0 and a.param == ["a=1", "b=2"] and a.seed == 4   # later flag wins


def test_cli_params_reach_session(tmp_path):
    from gui.app import parse_param, parse_target
    from gui.session import Session
    s = Session(ROOT)
    s.load_scenario(s.list_scenarios()["straight_long"], 1)
    s.set_target(**parse_target("400,0,0,180,8"))
    s.set_param(*parse_param("planner.offset_h_m=10"))
    assert s.settings.target.u_m == 0.0 and s.settings.planner.offset_h_m == 10.0
    assert np.allclose(s.target_start_enu()[:2], [400.0, 0.0], atol=1e-6)


def test_gz_auto_go_and_stop(qapp, monkeypatch):
    """Auto-triggers Let's go after go_after seconds from ready, and Stop after stop_after seconds from Go."""
    from gui.main_window import MainWindow
    from gui.session import Session
    w = MainWindow(Session(ROOT))
    calls = []
    monkeypatch.setattr(w, "lets_go", lambda: calls.append("go"))
    monkeypatch.setattr(w, "stop_gazebo", lambda: calls.append("stop"))
    try:
        w.gz_auto(go_after_s=3.0, stop_after_s=10.0)
        w.act_go.setEnabled(False)
        w._gz_auto_step(0.0)
        w.act_go.setEnabled(True)
        w._gz_auto_step(1.0)
        w._gz_auto_step(3.5)
        assert calls == []
        w._gz_auto_step(4.1)
        assert calls == ["go"]
        w._gz_auto_step(10.0)
        assert calls == ["go"]
        w._gz_auto_step(14.2)
        assert calls == ["go", "stop"]
        w.gz_auto()                          # default: no auto trigger
        w._gz_go_t = w._gz_ready_t = None
        for t in (0.0, 100.0):
            w._gz_auto_step(t)
        assert calls == ["go", "stop"]
    finally:
        w.close()


def test_run_all_script_syntax():
    import subprocess
    r = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "run_all.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_gz_pause_at_arrival_resume_then_finish(qapp, monkeypatch):
    """Arrival pauses Gazebo; Resume runs for GZ_RESUME_EXTRA_S (10 s) then pauses again."""
    from gui.main_window import MainWindow
    from gui.session import Session
    w = MainWindow(Session(ROOT))
    calls = []
    monkeypatch.setattr(w, "_gz_world_pause", lambda pause: calls.append(pause))

    class St:                                   # minimal LiveState stub
        status = {"phase": "go"}
        t_arr_pred = math.nan
        t_now = 100.0
    st = St()
    w.gz_state = st
    w.s.set_param("stop_at_arrival", True)      # test arrival auto-pause behavior explicitly
    w.GZ_RESUME_EXTRA_S = 10.0                  # override default 0 (= continuous follow)
    try:
        w._gz_reset_hold()
        w._gz_hold_step(0.0)
        assert calls == [] and w._gz_hold is None
        st.t_arr_pred = 12.0                    # reached follow point
        w._gz_hold_step(1.0)
        assert calls == [True] and w._gz_hold == "arrival"
        w._gz_hold_step(50.0)                   # wait for Resume (no auto-resume)
        assert calls == [True]
        w.resume_following()
        assert calls == [True, False] and w._gz_hold is None and w._gz_resume_sim_t == 100.0
        st.t_now = 109.9
        w._gz_hold_step(60.0)
        assert calls == [True, False]
        st.t_now = 110.0
        w._gz_hold_step(61.0)
        assert calls == [True, False, True] and w._gz_hold == "finished"
        w._gz_hold_step(70.0)
        w.resume_following()                    # post-timer Resume: continues indefinitely
        assert calls == [True, False, True, False] and w._gz_hold is None
        st.t_now = 500.0
        w._gz_hold_step(80.0)
        assert w._gz_hold is None
        # Auto-resume after 3 s (CLI --gz-resume-after)
        w._gz_reset_hold()
        w._gz_resume_after = 3.0
        calls.clear()
        w._gz_hold_step(0.0)
        w._gz_hold_step(2.0)
        assert calls == [True]
        w._gz_hold_step(3.1)
        assert calls == [True, False] and w._gz_released
    finally:
        w.gz_state = None
        w.close()


def test_auto_go_when_car_within_distance_of_base(qapp, monkeypatch):
    """Auto-launch distance field: blank = manual only; numeric D triggers Go once when EKF target enters D m of Base."""
    from gui.main_window import MainWindow
    from gui.session import Session
    from gui.snapshot import FrameSnapshot
    w = MainWindow(Session(ROOT))
    calls = []
    monkeypatch.setattr(w, "lets_go", lambda: calls.append("go"))
    try:
        snap = FrameSnapshot(phase="tracking", tracking=True, est_pos=np.array([350.0, 0.0, 0.0]), base_enu=np.zeros(3))
        w.ed_go_dist.setText("")
        assert w.auto_go_dist() is None
        w._auto_go_step(snap)
        assert calls == []
        w.ed_go_dist.setText("300")
        assert w.auto_go_dist() == 300.0
        w._auto_go_step(snap)
        assert calls == []                                       # 350 m > 300 m
        snap.est_pos = np.array([200.0, 200.0, 0.0])             # 282.8 m
        w._auto_go_step(snap)
        assert calls == ["go"]
        w._auto_go_step(snap)
        assert calls == ["go"]                                   # once per run
        snap.phase = "go"
        w._auto_go_step(snap)
        snap.phase = "tracking"                                  # Reset / seek back re-arms trigger
        w._auto_go_step(snap)
        assert calls == ["go", "go"]
        snap2 = FrameSnapshot(phase="tracking", tracking=False, est_pos=np.zeros(3), base_enu=np.zeros(3))
        w._auto_go_done = False
        w._auto_go_step(snap2)                                   # EKF not tracking -> no Go
        assert calls == ["go", "go"]
    finally:
        w.close()


def test_cli_presets_gazebo_tab_without_starting(qapp, monkeypatch):
    """Default run_all.sh (without --auto): GUI applies --vehicle/--gz-window/--go-dist without auto-starting."""
    import gui.app as app
    from gui.main_window import MainWindow
    started = []
    monkeypatch.setattr(MainWindow, "start_gazebo", lambda self, o: started.append(o))
    monkeypatch.setattr(app, "_close_on_sigint", lambda win: None)
    import gui.main_window as mw
    made = []

    class Rec(mw.MainWindow):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)
    monkeypatch.setattr(mw, "MainWindow", Rec)
    from PySide6.QtWidgets import QApplication
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    assert app.main(["--no-splash", "--vehicle", "ksisr", "--gz-window", "--go-dist", "250"]) == 0
    w = made[-1]
    try:
        assert started == [] and w.gz_panel.options().vehicle == "ksisr" and w.gz_panel.options().show_gazebo
        assert w.auto_go_dist() == 250.0
    finally:
        w.close()


def test_setup_edits_applied_on_start_and_tabs_show_lock(qapp, monkeypatch):
    """Pending Setup edits are auto-applied on Gazebo start; running mode marks Advanced tab as locked."""
    from gui.main_window import MainWindow
    from gui.session import Session
    s = Session(ROOT)
    s.load_scenario(s.list_scenarios()["straight_long"], 1)
    w = MainWindow(s)
    w._loaded("loaded")
    try:
        sp = w.setup_panel
        assert sp.pending_changes() == []
        sp.t_override.setChecked(True)
        sp.t_enu.setChecked(True)
        sp.t_e.setValue(321.0)
        sp.t_vmax.setValue(12.0)
        assert {"e_m", "v_max_mps"} <= set(sp.pending_changes())
        assert w._apply_pending_setup()
        assert s.settings.target.e_m == 321.0 and s.settings.target.v_max_mps == 12.0
        assert sp.pending_changes() == []
        assert abs(s.target_start_enu()[0] - 321.0) < 1e-6
        w._set_gz_locked(True)
        names = [w.ctrl_tabs.tabText(i) for i in range(w.ctrl_tabs.count())]
        assert "Advanced (locked)" in names and "Mission" in names and not sp.isEnabled()
        assert w.act_stop_gz.isVisible() and not w.act_reset.isVisible()
        w._set_gz_locked(False)
        assert "Advanced" in [w.ctrl_tabs.tabText(i) for i in range(w.ctrl_tabs.count())] and sp.isEnabled()
        assert not w.act_stop_gz.isVisible() and w.act_reset.isVisible()

        # Verify auto-hide settings dock, single-frame ENU/GPS toggle, and context-aware Zoom bar
        w.show()
        assert w.dock.isVisible() and w.chk_autohide.isChecked()
        w.start()
        assert not w.dock.isVisible()
        w.pause()
        w.act_settings.trigger()
        assert w.dock.isVisible()
        sp.t_enu.setChecked(True)
        assert not sp.t_e.isHidden() and sp.t_lat.isHidden()
        sp.t_gps.setChecked(True)
        assert not sp.t_lat.isHidden() and sp.t_e.isHidden()
        w._param("planner.approach_mode", "direct_intcptv_1")
        assert w.zoom_bar.isHidden()
        w._param("planner.approach_mode", "dnb")
        assert w.zoom_bar.isHidden()
        w._param("planner.approach_mode", "dnbr")
        assert not w.zoom_bar.isHidden()

        # Verify hover preview popup on TargetPreviewCombo (drone model & scenario trajectory)
        cmb = w.src_panel.cmb_target
        assert not cmb.preview_popup.isVisible()
        idx_136 = cmb.findData("shahed136")
        assert idx_136 >= 0 and not cmb.itemIcon(idx_136).isNull()
        cmb.setCurrentIndex(idx_136)
        assert not cmb.preview_popup.isVisible()
        cmb.showPopup()
        cmb._on_highlighted(idx_136)
        assert cmb.preview_popup.isVisible() and cmb.preview_popup.current_key == "shahed136"
        assert not cmb.preview_popup.img_lbl.pixmap().isNull()
        cmb.hidePopup()
        assert not cmb.preview_popup.isVisible()

        scn_cmb = w.src_panel.cmb
        assert not scn_cmb.preview_popup.isVisible()
        idx_orbit = scn_cmb.findText("air_flyover_orbit")
        assert idx_orbit >= 0 and not scn_cmb.itemIcon(idx_orbit).isNull()
        scn_cmb.setCurrentIndex(idx_orbit)
        assert not scn_cmb.preview_popup.isVisible()
        scn_cmb.showPopup()
        scn_cmb._on_highlighted(idx_orbit)
        assert scn_cmb.preview_popup.isVisible() and scn_cmb.preview_popup.current_key == "air_flyover_orbit"
        assert not scn_cmb.preview_popup.img_lbl.pixmap().isNull()
        scn_cmb.hidePopup()
        assert not scn_cmb.preview_popup.isVisible()
    finally:
        w.close()


def test_go_dist_field_replaces_on_focus(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from gui.main_window import MainWindow
    from gui.session import Session
    w = MainWindow(Session(ROOT))
    try:
        w.show()
        QTest.qWait(20)
        e = w.ed_go_dist
        e.setText("250")
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QFocusEvent
        from PySide6.QtWidgets import QApplication
        QApplication.sendEvent(e, QFocusEvent(QEvent.FocusIn, Qt.MouseFocusReason))   # offscreen: no active window
        QTest.qWait(20)
        assert e.selectedText() == "250"
        QTest.keyClicks(e, "50")
        assert e.text() == "50" and w.auto_go_dist() == 50.0
    finally:
        w.close()


def test_ground_car_raises_follow_height_feasibly():
    """Ground target: Gazebo raises both offset_h and min_clear to >= 3 m so the follow point remains feasible."""
    from core.planner_api import PlannerParams
    from gui.gazebo_launch import gazebo_planner_params
    g = replace(PlannerParams(), offset_h_m=0.0, min_clear_over_car_m=0.0)
    p = gazebo_planner_params(g, True, "iris", car_u_m=0.0)
    assert p.offset_h_m == 3.0 and p.min_clear_over_car_m == 3.0 and p.u_min_m == 3.0
    assert gazebo_planner_params(g, True, "iris", car_u_m=None).offset_h_m == 3.0
    p = gazebo_planner_params(replace(g, offset_h_m=10.0), True, "iris", car_u_m=0.0)
    assert p.offset_h_m == 10.0
    p = gazebo_planner_params(g, True, "ksisr", car_u_m=100.0)                   # airborne target: unchanged
    assert p.offset_h_m == 0.0 and p.min_clear_over_car_m == 0.0


def test_build_launch_ground_car_warning(tmp_path):
    from gui.gazebo_launch import GazeboOptions, build_launch
    s = _settings()
    s = replace(s, planner=replace(s.planner, offset_h_m=0.0))
    scn = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
    plan = build_launch(ROOT, s, frame(), scn, 1, ROOT / "configs" / "link_long_range.yaml", (400.0, 0.0, 0.0),
                        GazeboOptions(log_dir=tmp_path))
    assert plan.planner.offset_h_m == 3.0 and len(plan.warnings) == 1 and "near the ground" in plan.warnings[0]
    chase = plan.argv[plan.argv.index("--") + 1:]
    assert any(a.startswith("planner.offset_h_m:=3.0") for a in chase)


def test_gui_arrival_comes_from_chase_node_status():
    """Arrival is decided solely by chase_node status (t_arrive_s via core/mission.ArrivalDetector); GUI does not
    self-trigger arrival even when at the follow point, and preserves the first t_arrive_s (plus steady offset)."""
    from core.planner_api import PlannerParams
    from gui.ros_live import LiveState, follow_point
    prm = replace(PlannerParams(), offset_dx_m=-30.0, offset_dy_m=0.0, offset_h_m=0.0)
    st = LiveState(frame(), prm, "t")
    st.on_status(json.dumps({"t_go": 10.0, "phase": "go", "arrived": False, "t_arrive_s": None}))
    q = (0.0, 0.0, 1.0, 0.0)                                   # psi = 180 deg
    v = np.array([-14.0, 0.0, 0.0])
    for k in range(50):
        t = 10.0 + 0.1 * k
        car = np.array([1000.0 - 14.0 * (t - 10.0), 0.0, 100.0])
        st.on_estimate(t, car, v, q)
        st.on_drone(t, follow_point(car, math.pi, prm), v, (0.0, 0.0, 0.0, 1.0))
        st.on_truth(t, car, v, q)
    assert math.isnan(st.t_arr_pred) and st.d_follow_pred == pytest.approx(0.0, abs=1e-6)
    st.on_status(json.dumps({"t_go": 10.0, "phase": "go", "arrived": True, "t_arrive_s": 21.3, "arrive_mode": "steady",
                             "arrive_d_m": 3.2}))
    assert st.t_arr_pred == 21.3 and st.arr_steady_offset_m == 3.2
    st.on_status(json.dumps({"t_go": 10.0, "phase": "go", "arrived": True, "t_arrive_s": 25.0}))
    assert st.t_arr_pred == 21.3                                # first arrival timestamp preserved


def test_auto_cam_tilt_follows_user_changes_only(tmp_path):
    """Auto camera tilt updates only on parameter changes (target speed, offset, preset); manual edit disables auto.
    Gazebo KSISR following 30 m behind at 14 m/s co-altitude pitches camera up 24.7 deg (CdA 0.10) in generated SDF."""
    import xml.etree.ElementTree as ET
    from core.planner_api import auto_cam_tilt_deg
    from gui.gazebo_launch import GazeboOptions, build_launch
    from gui.session import Session
    from core.planner_stub import StraightLineStubPlanner
    s = Session(ROOT, planner=StraightLineStubPlanner())
    assert s.settings.planner.cam_gimbal and s.settings.planner.cam_tilt_deg == 0.0       # default: gimbal, horizontal
    s.set_param("planner.cam_gimbal", False)                                          # below: fixed camera mode
    g14 = s.settings.planner.cam_tilt_deg
    assert s.settings.auto_cam_tilt and g14 == auto_cam_tilt_deg(14.0, s.settings.planner) < 0
    s.set_target(v_max_mps=25.0)
    g25 = s.settings.planner.cam_tilt_deg
    assert g25 < g14 and g25 == auto_cam_tilt_deg(25.0, s.settings.planner)          # faster -> more upward tilt
    s.set_param("planner.offset_h_m", 10.0)                                           # higher than target -> tilt down more
    assert s.settings.planner.cam_tilt_deg > g25
    s.apply_pending()
    for _ in range(30):                                                               # running: tilt stays constant
        s.advance(0.1)
    assert s.settings.planner.cam_tilt_deg == auto_cam_tilt_deg(25.0, s.settings.planner)
    s.set_param("planner.offset_h_m", 0.0)
    s.set_target(v_max_mps=14.0)
    st = s.settings
    plan = build_launch(ROOT, st, frame(), ROOT / "configs" / "scenarios_long" / "straight_long.yaml", 1,
                        ROOT / "configs" / "link_long_range.yaml", (1000.0, 0.0, 100.0),
                        GazeboOptions(log_dir=tmp_path, vehicle="ksisr"))
    from sim.gazebo_vehicle import MEASURED                                          # CdA 0.10: drag 4.52 m/s^2 -> -24.7 deg
    g_exp = -math.degrees(math.atan((MEASURED["drag_lin_per_s"] + MEASURED["drag_quad_per_m"] * 14.0) * 14.0 / 9.80665))
    assert plan.planner.cam_tilt_deg == pytest.approx(g_exp, abs=0.05)
    pitch = float(ET.parse(tmp_path / "models" / "ksisr_fixed_cam" / "model.sdf").getroot()
                  .find(".//link[@name='cam_link']/pose").text.split()[4])
    assert pitch == pytest.approx(g_exp, abs=0.05)
    # Manual edit disables auto; value persists across speed changes and is forwarded to Gazebo
    s.set_param("planner.cam_tilt_deg", -15.0)
    assert not s.settings.auto_cam_tilt
    s.set_target(v_max_mps=20.0)
    assert s.settings.planner.cam_tilt_deg == -15.0
    plan = build_launch(ROOT, s.settings, frame(), ROOT / "configs" / "scenarios_long" / "straight_long.yaml", 1,
                        ROOT / "configs" / "link_long_range.yaml", (1000.0, 0.0, 100.0),
                        GazeboOptions(log_dir=tmp_path / "m", vehicle="ksisr"))
    assert plan.planner.cam_tilt_deg == -15.0 and not any("camera pitch auto" in n for n in plan.notes)
    s.set_param("auto_cam_tilt", True)                                                # re-enable -> recomputes immediately
    assert s.settings.planner.cam_tilt_deg == auto_cam_tilt_deg(20.0, s.settings.planner)


def test_gazebo_camera_is_1440x1080_at_60hz(tmp_path):
    """Gazebo camera sensor is 1440x1080 @ 60.3 fps (global shutter) with vertical FOV derived from 4:3 aspect ratio."""
    from sim.gazebo_model import CAMERA_HEIGHT, CAMERA_RATE_HZ, CAMERA_WIDTH, sensor_vfov_deg
    from gui.gazebo_launch import GazeboOptions, build_launch
    assert (CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_RATE_HZ) == (1440, 1080, 60.3)
    assert sensor_vfov_deg(90.0) == pytest.approx(73.74, abs=0.01) == PlannerParams().fov_v_deg
    s = _settings()
    for veh in ("iris", "ksisr"):
        s2 = replace(s, planner=replace(s.planner, fov_h_deg=80.0))       # different HFOV -> VFOV recomputed
        plan = build_launch(ROOT, s2, frame(), ROOT / "configs" / "scenarios_long" / "straight_long.yaml", 1,
                            ROOT / "configs" / "link_long_range.yaml", (1000.0, 0.0, 100.0),
                            GazeboOptions(log_dir=tmp_path / veh, vehicle=veh))
        cam = ET.parse(tmp_path / veh / "models" / f"{veh}_fixed_cam" / "model.sdf").getroot().find(".//sensor[@type='camera']")
        assert (int(cam.find("camera/image/width").text), int(cam.find("camera/image/height").text)) == (1440, 1080)
        assert float(cam.find("update_rate").text) == 60.3
        assert plan.planner.fov_v_deg == pytest.approx(sensor_vfov_deg(80.0), abs=0.01)
        assert any("1440×1080 @ 60.3 Hz" in n for n in plan.notes) and any("FOV vertical" in n for n in plan.notes)
    for name in ("iris_fixed_cam", "ksisr_fixed_cam"):                   # repo models also 1440x1080 @ 60.3
        cam = ET.parse(ROOT / "sim" / "gazebo" / "models" / name / "model.sdf").getroot().find(".//sensor[@type='camera']")
        assert cam.find("camera/image/width").text == "1440" and cam.find("update_rate").text == "60.3"


@pytest.mark.parametrize("closed_loop", [False, True])
def test_live_state_hides_measurements_received_after_go_in_open_loop(closed_loop):
    """In open-loop mode, measurements received after t_go are excluded from plot and latest-measurement display;
    in closed-loop mode, all measurements remain visible."""
    from core.io_schema import Measurement
    from gui.ros_live import LiveState
    from ros2_nodes.codec import measurement_to_json, status_to_json
    fr = frame()
    st = LiveState(fr, PlannerParams())

    def meas(t, e):
        lat, lon, alt = fr.enu_to_geodetic(np.array([e, 0.0, 0.0]))
        return measurement_to_json(Measurement(t_meas_s=t, t_rx_s=t, lat_deg=float(lat), lon_deg=float(lon),
                                               alt_amsl_m=float(alt), vN_mps=0.0, vE_mps=-10.0, vD_mps=0.0, clock="SIM"))

    for k in range(10):                                         # t_rx 10.0 ... 10.9, E = 300 ... 291
        st.on_measurement(meas(10.0 + 0.1 * k, 300.0 - k), 10.0 + 0.1 * k)
    st.on_status(status_to_json(dict(phase="tracking", closed_loop=closed_loop)))
    assert len(st.snapshot().meas_xy) == 10
    for k in range(10, 20):                                     # after Go (t_go = 10.95) before status arrives
        st.on_measurement(meas(10.0 + 0.1 * k, 300.0 - k), 10.0 + 0.1 * k)
    st.on_status(status_to_json(dict(phase="go", closed_loop=closed_loop, t_go=10.95)))
    s = st.snapshot()
    if closed_loop:
        assert len(s.meas_xy) == 20 and s.meas_pos[0] == pytest.approx(281.0, abs=0.01)
    else:
        assert len(s.meas_xy) == 10 and s.meas_xy[:, 0].min() == pytest.approx(291.0, abs=0.01)
        assert s.meas_pos[0] == pytest.approx(291.0, abs=0.01)
        for k in range(20, 80):                                 # 6 s after Go: stays frozen
            st.on_measurement(meas(10.0 + 0.1 * k, 300.0 - k), 10.0 + 0.1 * k)
        s = st.snapshot()
        assert len(s.meas_xy) == 10 and s.meas_pos[0] == pytest.approx(291.0, abs=0.01)


def test_zoom_slider_default_and_sends_only_when_moved(qapp):
    """Zoom slider defaults to 10%, disabled outside Gazebo; in Gazebo, sends target height fraction (0-1) only
    after slider movement settles; Stop resets to default and disables it."""
    from gui.main_window import MainWindow
    from gui.session import Session

    class FakeLink:
        def __init__(self):
            self.sent = []

        def set_zoom(self, frac):
            self.sent.append(frac)

    w = MainWindow(Session(ROOT))
    w.tick_timer.stop()
    w.cam_timer.stop()
    assert w.zoom_slider.value() == 10 and not w.zoom_slider.isEnabled()
    link = FakeLink()
    w.gz_link = link
    w._zoom_reset(True)
    assert w.zoom_slider.isEnabled() and link.sent == []                  # Gazebo started: nothing sent yet
    w.zoom_slider.setValue(35)
    assert w.zoom_val.text() == "35 %" and link.sent == []                 # debounced 0.3 s after drag stops
    w._send_zoom()
    assert link.sent == [pytest.approx(0.35)]
    w._zoom_reset(False)
    assert w.zoom_slider.value() == 10 and not w.zoom_slider.isEnabled()
    w.close()


def test_gz_default_no_auto_stop_and_user_pause_resume(qapp, monkeypatch):
    """Default GZ_RESUME_EXTRA_S = 0: follows indefinitely after Resume; Pause/Start/Resume toggle Gazebo world pause."""
    from gui.main_window import MainWindow
    from gui.session import Session
    assert MainWindow.GZ_RESUME_EXTRA_S == 0.0
    w = MainWindow(Session(ROOT))
    calls = []
    monkeypatch.setattr(w, "_gz_world_pause", lambda pause: calls.append(pause))

    class St:
        status = {"phase": "tracking"}
        t_arr_pred = math.nan
        t_now = 50.0
    st = St()
    w.gz_state = st
    w.s.set_param("stop_at_arrival", True)      # test arrival auto-pause behavior explicitly
    try:
        w._gz_reset_hold()
        w.pause()                               # pause before Let's go
        assert calls == [True] and w._gz_hold == "user"
        w.pause()                               # repeated pause is a no-op
        assert calls == [True]
        st.status = {"phase": "go"}
        st.t_arr_pred = 5.0
        w._gz_hold_step(1.0)                    # user-paused: do not overwrite with "arrival"
        assert w._gz_hold == "user"
        w.start()                               # Start resumes Gazebo world
        assert calls == [True, False] and w._gz_hold is None
        w._gz_hold_step(2.0)                    # now triggers arrival hold
        assert calls == [True, False, True] and w._gz_hold == "arrival"
        w.pause()                               # already held at arrival: Pause is a no-op
        assert w._gz_hold == "arrival"
        w.resume_following()
        assert calls[-1] is False and w._gz_hold is None and w._gz_released
        st.t_now = 1e6                          # long after resume: no auto-stop
        w._gz_hold_step(3.0)
        assert w._gz_hold is None
        w.pause()
        assert w._gz_hold == "user" and calls[-1] is True
        w.resume_following()                    # Resume also clears user pause
        assert w._gz_hold is None and calls[-1] is False
    finally:
        w.gz_state = None
        w.close()


def test_gimbal_default_writes_gimbal_camera_model(tmp_path):
    """Pitch gimbal enabled by default: generated Gazebo camera uses revolute joint + GimbalLevel plugin holding
    optical axis at 0 deg; disabling gimbal writes a fixed joint with pitch = cam_tilt_deg."""
    import xml.etree.ElementTree as ET
    from gui.gazebo_launch import GazeboOptions, build_launch
    from gui.session import Session
    from core.planner_stub import StraightLineStubPlanner
    s = Session(ROOT, planner=StraightLineStubPlanner())
    for veh in ("iris", "ksisr"):
        plan = build_launch(ROOT, s.settings, frame(), ROOT / "configs" / "scenarios_long" / "straight_long.yaml", 1,
                            ROOT / "configs" / "link_long_range.yaml", (1000.0, 0.0, 100.0),
                            GazeboOptions(log_dir=tmp_path / veh, vehicle=veh))
        assert plan.planner.cam_gimbal and plan.planner.cam_tilt_deg == 0.0
        assert any("gimbal" in n for n in plan.notes)
        root = ET.parse(tmp_path / veh / "models" / f"{veh}_fixed_cam" / "model.sdf").getroot()
        j = root.find(".//joint[@name='cam_joint']")
        assert j.get("type") == "revolute" and j.find("axis/xyz").text.split() == ["0", "1", "0"]
        assert float(root.find(".//link[@name='cam_link']/pose").text.split()[4]) == 0.0
        pl = root.find(".//plugin[@name='drone_chase::GimbalLevel']")
        assert pl is not None and float(pl.find("pitch_deg").text) == 0.0 and pl.find("joint").text == "cam_joint"
    s.set_param("planner.cam_gimbal", False)
    s.set_param("planner.cam_tilt_deg", 20.0)
    plan = build_launch(ROOT, s.settings, frame(), ROOT / "configs" / "scenarios_long" / "straight_long.yaml", 1,
                        ROOT / "configs" / "link_long_range.yaml", (1000.0, 0.0, 100.0),
                        GazeboOptions(log_dir=tmp_path / "fixed", vehicle="iris"))
    root = ET.parse(tmp_path / "fixed" / "models" / "iris_fixed_cam" / "model.sdf").getroot()
    assert root.find(".//joint[@name='cam_joint']").get("type") == "fixed"
    assert root.find(".//plugin[@name='drone_chase::GimbalLevel']") is None
    assert float(root.find(".//link[@name='cam_link']/pose").text.split()[4]) == 20.0
    assert "planner.cam_gimbal:=false" in " ".join(plan.argv)
