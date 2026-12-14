"""Pure-Python tests for the ROS layer (no rclpy required): core/pipeline.py, ros2_nodes/codec.py, vehicle_core.py, eval_core.py."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from core.ekf import TrackerConfig
from core.geo import GeoFrame, Origin
from core.io_schema import COLUMNS, Measurement
from core.mission import PHASE_GO, PHASE_HOVER, PHASE_TRACKING
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner_api import DroneState, PlannerParams, PlanTable
from core.planner_stub import StraightLineStubPlanner
from ros2_nodes import codec
from ros2_nodes.eval_core import ChaseMetrics, follow_point_true, fov_margin_deg, quat_to_R
from ros2_nodes.vehicle_core import MASK_POS_VEL_ACC_YAW, MASK_POS_YAW, GeoidOffset, VehicleCore

FRAME = GeoFrame(Origin(36.6372, 127.4897, 60.0))


def gps_meas(t, e, n, ve, vn, sig=0.5, sigv=0.2, rng=None) -> Measurement:
    rng = rng or np.random.default_rng(0)
    lat, lon, alt = FRAME.enu_to_geodetic(np.array([e + sig * rng.standard_normal(), n + sig * rng.standard_normal(), 0.0]))
    return Measurement(t_meas_s=t, t_rx_s=t + 0.05, lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
                       vN_mps=vn + sigv * rng.standard_normal(), vE_mps=ve + sigv * rng.standard_normal(), vD_mps=0.0,
                       sigN_m=sig, sigE_m=sig, sigD_m=1.0, sigvN_mps=sigv, sigvE_mps=sigv, sigvD_mps=0.3, clock="SIM")


def car_stream(t0, t1, e0=300.0, v=-8.0, rate=10.0, seed=0):
    rng = np.random.default_rng(seed)
    return [gps_meas(t, e0 + v * (t - t0), 0.0, v, 0.0, rng=rng) for t in np.arange(t0, t1, 1.0 / rate)]


def make_pipe(closed_loop=False):
    cfg = PipelineConfig(closed_loop=closed_loop, plan_period_s=0.5)
    return ChasePipeline(FRAME, TrackerConfig(model="cv"), PlannerParams(), planner=StraightLineStubPlanner(),
                         cfg=cfg, clock="SIM")


def drone_at(t, p=(5.0, 5.0, 10.0), v=(0.0, 0.0, 0.0)):
    return DroneState(t_s=t, p_enu=np.array(p, float), v_enu=np.array(v, float), yaw_rad=0.0)


# ------------------------------------------------------------------ pipeline
def test_pipeline_tracking_go_follow_open_loop_past_table():
    pipe = make_pipe()
    assert not pipe.can_go
    for m in car_stream(100.0, 105.0):
        pipe.ingest(m)
    pipe.step(105.0, drone_at(105.0))
    assert pipe.phase == PHASE_TRACKING and pipe.pred is not None and pipe.plan is None
    assert len(pipe.pred) == 120 and pipe.table().t_ref_s == pytest.approx(105.0)
    pipe.go(105.0, drone_at(105.0))
    assert pipe.phase == PHASE_GO and pipe.plan is not None and pipe.plan.t_s[0] == pytest.approx(105.0)
    est = pipe.estimate(105.0)
    assert abs(est.p_enu[0] - 260.0) < 3.0 and abs(est.v_enu[0] + 8.0) < 1.0
    n_before = pipe.count.n_meas
    for m in car_stream(105.0, 106.0):
        assert pipe.ingest(m) is None                        # open loop: ignore measurements after Go
    assert pipe.count.n_meas == n_before and pipe.count.n_ignored == 10
    v0 = pipe.plan_version
    pipe.step(105.2, drone_at(105.2))
    assert pipe.plan_version == v0                           # before next replan period
    pipe.step(105.6, drone_at(105.6))
    assert pipe.plan_version == v0 + 1
    pipe.step(105.0 + 60.0, drone_at(165.0))                 # frozen table exhausted: keep following (do not hover)
    assert pipe.phase == PHASE_GO and pipe.plan.info.get("status") != "hover"
    assert pipe.plan.t_s[0] == pytest.approx(165.0) and any("60 s prediction used up" in s for s in pipe.notes)
    st = json.loads(codec.status_to_json(pipe.status()))
    assert st["phase"] == "go" and st["n_ignored"] == 10


def test_preview_plan_before_go_is_separate_from_flight_plan():
    """Before Go, preview plans populate pipe.preview periodically without touching pipe.plan (flown by vehicle_interface).
    Go clears preview; preview_plan=False disables it completely."""
    pipe = make_pipe()
    for m in car_stream(100.0, 105.0):
        pipe.ingest(m)
    pipe.step(105.0, drone_at(105.0))
    assert pipe.plan is None and pipe.preview is not None and pipe.preview_version == 1
    assert pipe.preview.t_s[0] == pytest.approx(105.0)
    pipe.step(105.2, drone_at(105.2))
    assert pipe.preview_version == 1                           # before next replan period (0.5 s)
    pipe.step(105.6, drone_at(105.6))
    assert pipe.preview_version == 2
    assert json.loads(codec.status_to_json(pipe.status()))["preview_version"] == 2
    pipe.go(105.7, drone_at(105.7))
    assert pipe.preview is None and pipe.plan is not None
    off = ChasePipeline(FRAME, TrackerConfig(model="cv"), PlannerParams(), planner=StraightLineStubPlanner(),
                        cfg=PipelineConfig(plan_period_s=0.5, preview_plan=False), clock="SIM")
    for m in car_stream(100.0, 105.0):
        off.ingest(m)
    off.step(105.0, drone_at(105.0))
    assert off.preview is None and off.plan is None


def test_pipeline_closed_loop_keeps_tracking():
    pipe = make_pipe(closed_loop=True)
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    n = pipe.count.n_meas
    for m in car_stream(5.0, 6.0):
        assert pipe.ingest(m) is not None
    assert pipe.count.n_meas == n + 10
    pipe.step(70.0, drone_at(70.0))                          # closed-loop never exhausts the prediction table
    assert pipe.phase == PHASE_GO


def test_go_requires_initialised_tracker():
    with pytest.raises(ValueError):
        make_pipe().go(0.0, drone_at(0.0))


def test_start_state_uses_reference_when_close_else_measured():
    pipe = make_pipe()
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    p_ref, v_ref, _ = pipe.plan.at(5.4)
    near = pipe._start_state(drone_at(5.4, p=p_ref + 0.5, v=v_ref))
    assert np.allclose(near.p_enu, p_ref) and near.a_enu is not None
    far = pipe._start_state(drone_at(5.4, p=p_ref + 10.0, v=v_ref))
    assert np.allclose(far.p_enu, p_ref + 10.0)


def test_mixed_clock_measurement_is_dropped():
    pipe = make_pipe()
    m = gps_meas(0.0, 0.0, 0.0, 1.0, 0.0)
    pipe.ingest(m)
    bad = Measurement(**{**m.__dict__, "clock": "GPST", "t_meas_s": 0.1})
    assert pipe.ingest(bad) is None and pipe.count.n_dropped == 1


# ------------------------------------------------------------------ codec
def test_measurement_json_roundtrip_with_missing_parts():
    m = Measurement(t_meas_s=12.5, t_rx_s=12.6, lat_deg=36.6, lon_deg=127.5, vN_mps=1.0, vE_mps=-2.0,
                    sigN_m=0.5, sigE_m=0.7, rho_NE=0.3, sigvN_mps=0.1, sigvE_mps=0.1, clock="SIM", seq=7)
    assert codec.measurement_from_json(codec.measurement_to_json(m)) == m
    with pytest.raises(ValueError):
        codec.measurement_from_json(json.dumps({"t_meas_s": 1.0, "bogus": 1}))


def test_plan_json_roundtrip():
    n = 5
    t = 10.0 + 0.1 * np.arange(n)
    plan = PlanTable(t_s=t, p_enu=np.random.rand(n, 3), v_enu=np.random.rand(n, 3), a_enu=np.random.rand(n, 3),
                     yaw_rad=np.linspace(-3, 3, n), phase=np.array([0, 0, 1, 1, 1]), t_ref_s=10.0, planner="x",
                     info=dict(status="ok", T_c_s=float("nan"), arr=[1, 2]))
    back = codec.plan_from_json(codec.plan_to_json(plan))
    for k in ("t_s", "p_enu", "v_enu", "a_enu", "yaw_rad", "phase"):
        assert np.array_equal(getattr(back, k), getattr(plan, k))
    assert back.info == {"status": "ok", "T_c_s": None}        # NaN -> null, non-serializable values dropped


def test_prediction_json_has_schema_columns():
    pipe = make_pipe()
    for m in car_stream(0.0, 3.0):
        pipe.ingest(m)
    pipe.step(3.0, drone_at(3.0))
    s = codec.prediction_to_json(pipe.table())
    rows = codec.prediction_rows(s)
    assert rows.shape == (120, len(COLUMNS)) and json.loads(s)["alt_datum"] == "AMSL"
    assert np.all(rows[:, COLUMNS.index("sigN_m")] > 0)       # predictions always include uncertainty


# ------------------------------------------------------------------ vehicle_core
def test_geoid_offset_median_and_requires_consistency():
    g = GeoidOffset(n_needed=5, max_spread_m=0.5)
    for d in (25.0, 25.1, 25.05, 40.0, 25.1):                 # outlier sample prevents lock-in
        g.add(60.0 + d, 60.0)
    assert not g.ready
    for d in (25.1, 25.1, 25.12, 25.08, 25.1):
        g.add(60.0 + d, 60.0)
    assert g.ready and g.value == pytest.approx(25.1)


def test_vehicle_core_position_and_setpoints():
    vc = VehicleCore(FRAME, (5.0, 5.0, 10.0))
    with pytest.raises(RuntimeError):
        vc.position_enu(36.6372, 127.4897, 85.0)
    for _ in range(20):
        vc.geoid.add(85.1, 60.0)
    p = np.array([120.0, -40.0, 15.0])
    lat, lon, alt = FRAME.enu_to_geodetic(p)
    assert np.allclose(vc.position_enu(float(lat), float(lon), float(alt) + 25.1), p, atol=1e-6)

    hold = vc.setpoint_at(0.0)
    assert hold.type_mask == MASK_POS_YAW and np.allclose(hold.p_enu, (5, 5, 10))
    t = np.array([0.0, 1.0, 2.0])
    vc.set_plan(PlanTable(t_s=t, p_enu=np.array([[0, 0, 10], [10, 0, 10], [20, 0, 10.0]]),
                          v_enu=np.array([[10.0, 0, 0]] * 3), a_enu=np.zeros((3, 3)), yaw_rad=np.zeros(3),
                          phase=np.zeros(3, int)))
    sp = vc.setpoint_at(0.5)
    assert sp.type_mask == MASK_POS_VEL_ACC_YAW and np.allclose(sp.p_enu, (5, 0, 10))
    lat, lon, alt = FRAME.enu_to_geodetic(np.array([5.0, 0.0, 10.0]))
    assert (sp.lat_deg, sp.lon_deg) == pytest.approx((float(lat), float(lon))) and sp.alt_amsl_m == pytest.approx(70.0, abs=1e-3)
    assert sp.vel_enu_local == pytest.approx([10.0, 0.0, 0.0], abs=1e-3)      # local ENU at drone ~= Origin ENU (5 m away)
    late = vc.setpoint_at(3.0)                                                 # past plan end -> hold final point
    assert late.type_mask == MASK_POS_YAW and np.allclose(late.p_enu, (20, 0, 10))


def test_ekf_origin_and_local_setpoints():
    """LOCAL_NED: EKF origin inferred from stationary (GPS, local) pairs; local setpoints match ArduPilot flat-earth formula."""
    from ros2_nodes.vehicle_core import AP_DEG_TO_M, EkfOrigin, ap_offset_ne
    # Synthetic EKF origin offset from project Origin (30 m East, -12 m North, +2.5 m Up), drone stationary at local (1.2, -0.7, 0.05)
    lat_o, lon_o, alt_o = (float(x) for x in FRAME.enu_to_geodetic(np.array([30.0, -12.0, 2.5])))
    n0, e0 = 0.0, 0.0
    lat_d = lat_o + (-0.7) / AP_DEG_TO_M
    lon_d = lon_o + 1.2 / (AP_DEG_TO_M * math.cos(math.radians(0.5 * (lat_o + lat_d))))
    eo = EkfOrigin(n_needed=5)
    with pytest.raises(RuntimeError):
        eo.local_enu(lat_d, lon_d, alt_o)
    for _ in range(5):
        eo.add(lat_d, lon_d, alt_o + 0.05, (1.2, -0.7, 0.05))
    assert eo.ready
    assert eo.value[0] == pytest.approx(lat_o, abs=1e-9) and eo.value[1] == pytest.approx(lon_o, abs=1e-9)
    assert eo.value[2] == pytest.approx(alt_o, abs=1e-9)
    assert np.allclose(eo.local_enu(lat_d, lon_d, alt_o + 0.05), (1.2, -0.7, 0.05), atol=1e-6)
    # inconsistent samples (drifting drone) -> do not lock in
    bad = EkfOrigin(n_needed=5)
    for k in range(5):
        bad.add(lat_d, lon_d, alt_o, (1.2 + k, -0.7, 0.0))
    assert not bad.ready
    # VehicleCore: setpoint p_local_enu matches FCU local frame; 2 km from EKF origin stays within 0.5 m of tangent ENU
    vc = VehicleCore(FRAME, (5.0, 5.0, 10.0))
    for _ in range(20):
        vc.geoid.add(85.1, 60.0)
    assert vc.setpoint_at(0.0).p_local_enu is None
    vc.ekf_origin = eo
    hold = vc.setpoint_at(0.0)
    lat, lon, alt = (float(x) for x in FRAME.enu_to_geodetic(np.array([5.0, 5.0, 10.0])))
    n, e = ap_offset_ne(lat_o, lon_o, lat, lon)
    assert np.allclose(hold.p_local_enu, (e, n, alt - alt_o), atol=1e-6)
    # ArduPilot spherical flat-earth (111,319 m/deg) differs ~0.3% North from WGS84 ENU, which cancels when FCU inverts it:
    # FCU local -> (lat, lon) must match setpoint (lat, lon)
    far = vc._make(np.array([2000.0, 500.0, 50.0]), np.zeros(3), np.zeros(3), 0.0, MASK_POS_YAW)
    for sp in (hold, far):
        e_l, n_l, u_l = sp.p_local_enu
        lat_b = lat_o + n_l / AP_DEG_TO_M
        lon_b = lon_o + e_l / (AP_DEG_TO_M * math.cos(math.radians(0.5 * (lat_o + lat_b))))
        assert lat_b == pytest.approx(sp.lat_deg, abs=1e-10) and lon_b == pytest.approx(sp.lon_deg, abs=1e-9)
        assert u_l == pytest.approx(sp.alt_amsl_m - alt_o, abs=1e-6)
    d_enu = np.array([2000.0, 500.0, 50.0]) - (30.0, -12.0, 2.5)
    assert np.allclose(far.p_local_enu[:2], d_enu[:2], rtol=4e-3)
    assert ap_offset_ne(0.0, 179.9999, 0.0, -179.9999)[1] == pytest.approx(2 * 1e-4 * AP_DEG_TO_M)   # across 180 deg antimeridian
    del n0, e0


def test_velocity_rotation_meridian_convergence():
    vc = VehicleCore(FRAME, (0, 0, 0))
    lat, lon, _ = FRAME.enu_to_geodetic(np.array([5000.0, 0.0, 0.0]))
    v = vc.velocity_enu(np.array([0.0, 10.0, 0.0]), float(lat), float(lon))   # local North 5 km East of Origin
    gamma = math.radians(float(lon) - FRAME.origin.lon_deg) * math.sin(math.radians(FRAME.origin.lat_deg))
    assert np.linalg.norm(v) == pytest.approx(10.0) and v[0] == pytest.approx(-10.0 * math.sin(gamma), abs=2e-4)


# ------------------------------------------------------------------ eval_core
def test_fov_margin_and_follow_point():
    prm = PlannerParams(cam_tilt_deg=0.0, fov_h_deg=90.0, fov_v_deg=60.0, offset_dx_m=-12.0, offset_h_m=15.0)
    R = quat_to_R(0.0, 0.0, 0.0, 1.0)                            # nose facing East
    assert fov_margin_deg(np.zeros(3), R, np.array([20.0, 0.0, 0.0]), prm) == pytest.approx(30.0)
    assert fov_margin_deg(np.zeros(3), R, np.array([-20.0, 0.0, 0.0]), prm) == -90.0
    R_n = quat_to_R(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))   # yaw 90 deg: nose facing North
    assert R_n[:, 0] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert np.allclose(follow_point_true(np.array([100.0, 0, 0]), math.pi, prm), (112.0, 0.0, 15.0))


def test_chase_metrics_arrival_and_summary():
    prm = PlannerParams(offset_dx_m=-12.0, offset_h_m=15.0)
    m = ChaseMetrics(prm)
    m.t_go = 0.0
    R = quat_to_R(0, 0, 0, 1)
    car_v = np.array([8.0, 0.0, 0.0])
    for k, t in enumerate(np.arange(0.0, 10.0, 0.1)):
        car = np.array([8.0 * t, 0.0, 0.0])
        T = follow_point_true(car, 0.0, prm)
        p = T + (np.array([20.0, 0, 0]) if t < 5.0 else np.zeros(3))
        m.add(t, p, car_v, R, car, car_v, 0.0)
    s = m.summary()
    assert s["t_arrive_s"] == pytest.approx(5.0) and s["follow_err_median_m"] == pytest.approx(0.0)
    assert 0.0 <= s["in_fov_frac"] <= 1.0 and s["d_min_car_m"] == pytest.approx(math.hypot(8, 15))   # before arrival: drone at T + 20 m East


def test_detect_red_blob_on_synthetic_image():
    from ros2_nodes.eval_core import detect_red_blob
    img = np.zeros((72, 128, 3), np.uint8)
    img[:36] = (191, 209, 230)           # sky (scene background 0.75 0.82 0.9)
    img[36:] = (115, 128, 107)           # grass
    img[50:56] = (64, 64, 69)            # road
    assert detect_red_blob(img) is None
    img[40:46, 80:90] = (217, 26, 26)    # sunlit car body
    img[46:48, 80:90] = (90, 12, 12)     # shadowed car body still detected
    b = detect_red_blob(img)
    assert b["n_px"] == 80 and b["bbox"] == (80, 40, 89, 47)
    assert b["u"] == pytest.approx(84.5) and b["v"] == pytest.approx(43.5)
    with pytest.raises(ValueError):
        detect_red_blob(img[..., 0])


def test_detection_json_roundtrip_and_validation():
    d = dict(t=12.5, state="TRACK", track_id=3, conf=0.61, bbox=(100, 50, 120.5, 64), width=1248, height=720,
             pipeline_ms=51.7, latency_ms=60.0, n=7, extra="ignored")
    back = codec.detection_from_json(codec.detection_to_json(d))
    assert back["bbox"] == [100.0, 50.0, 120.5, 64.0] and back["track_id"] == 3 and back["state"] == "TRACK"
    assert "extra" not in back and back["width"] == 1248
    none = codec.detection_from_json(codec.detection_to_json(dict(t=1.0, state="SEARCH", bbox=None, conf=float("nan"))))
    assert none["bbox"] is None and none["conf"] is None                  # NaN -> null
    for bad in ('{"state": "TRACK"}', '{"t": 1, "state": "TRACK", "bbox": [5, 5, 1, 1]}', "[1]"):
        with pytest.raises(ValueError):
            codec.detection_from_json(bad)


def test_detector_core_converts_image_and_packs_result():
    from types import SimpleNamespace
    from ros2_nodes.detector_core import DetectorCore, image_to_bgr
    w, h, step = 4, 2, 4 * 3 + 2                                            # row with 2 padding bytes
    raw = np.zeros((h, step), np.uint8)
    raw[:, 0:3] = [10, 20, 30]                                              # pixel (0, 0) RGB
    bgr = image_to_bgr(raw.tobytes(), w, h, step, "rgb8")
    assert bgr.shape == (2, 4, 3) and list(bgr[0, 0]) == [30, 20, 10] and bgr.flags["C_CONTIGUOUS"]
    assert list(image_to_bgr(raw.tobytes(), w, h, step, "bgr8")[0, 0]) == [10, 20, 30]
    with pytest.raises(ValueError):
        image_to_bgr(raw.tobytes(), w, h, step, "mono8")
    seen = []

    class Fake:
        def step(self, frame, t):
            seen.append((frame.shape, t))
            box = (1.0, 0.0, 3.0, 2.0) if t > 1.0 else None
            return SimpleNamespace(state="TRACK" if box else "SEARCH", track_id=1 if box else None, conf=0.5 if box else None,
                                   bbox=box, pipeline_ms=40.0)
    core = DetectorCore(Fake())
    a = core.process(bgr, 1.0, now=1.05)
    b = core.process(bgr, 2.0)
    assert seen == [((2, 4, 3), 1.0), ((2, 4, 3), 2.0)]
    assert a["bbox"] is None and a["state"] == "SEARCH" and a["latency_ms"] == pytest.approx(50.0) and a["n"] == 1
    assert b["bbox"] == [1.0, 0.0, 3.0, 2.0] and b["width"] == 4 and b["height"] == 2 and b["latency_ms"] is None
    assert core.n_track == 1
    json.loads(codec.detection_to_json(b))


def test_detection_stats_against_geometric_fov():
    from ros2_nodes.eval_core import DetectionStats
    st = DetectionStats()
    tr = dict(bbox=[0, 0, 1, 1], conf=0.6, pipeline_ms=50.0)
    no = dict(bbox=None, conf=None, pipeline_ms=50.0)
    for d, g in ((tr, True), (tr, True), (no, True), (no, False), (tr, False), (tr, None)):
        st.add(d, g)
    s = st.summary()
    assert (s["n"], s["n_track"], s["n_geom_in"], s["n_track_geom_out"]) == (6, 4, 3, 1)
    assert s["recall_geom_in"] == pytest.approx(2 / 3) and s["conf_median"] == 0.6 and s["pipeline_ms_median"] == 50.0
    assert DetectionStats().summary()["track_frac"] is None


def test_detector_resolve_model(tmp_path):
    """DETECT_MODEL: empty = default; relative resolved from detector_dir; missing file raises (no silent fallback)."""
    from ros2_nodes.detector_core import resolve_model
    assert resolve_model("", tmp_path) is None and resolve_model(None, tmp_path) is None
    w = tmp_path / "outputs" / "train" / "r" / "weights" / "best.pt"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"x")
    assert resolve_model("outputs/train/r/weights/best.pt", tmp_path) == w.resolve()
    assert resolve_model(str(w), tmp_path / "other") == w.resolve()
    with pytest.raises(FileNotFoundError):
        resolve_model("outputs/missing.pt", tmp_path)


def test_run_chase_sim_passes_detect_model():
    from pathlib import Path
    sh = (Path(__file__).resolve().parents[1] / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    assert 'DET_P=(-p model:="$DETECT_MODEL")' in sh and '"${DET_P[@]}"' in sh


def test_run_chase_sim_default_detect_model_is_all_v1():
    """Simulation default: unset DETECT_MODEL -> all_v1; empty -> original weights; explicit path preserved."""
    import subprocess
    from pathlib import Path
    sh = (Path(__file__).resolve().parents[1] / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    line = next(l for l in sh.splitlines() if l.startswith("DETECT_MODEL="))

    def run(env_prefix: str) -> str:
        return subprocess.run(["bash", "-c", f'{env_prefix}\n{line}\nprintf "%s" "$DETECT_MODEL"'],
                              capture_output=True, text=True, check=True, env={"PATH": "/usr/bin:/bin"}).stdout
    assert run("unset DETECT_MODEL") == "outputs/train/all_v1/weights/best.pt"
    assert run('DETECT_MODEL=""') == ""
    assert run("DETECT_MODEL=/x/y.pt") == "/x/y.pt"
    p = Path(__file__).resolve().parents[1] / "Drone Detection" / "outputs" / "train" / "all_v1" / "weights" / "best.pt"
    if not p.is_file():
        pytest.skip(f"missing {p} (outputs/ not tracked in git)")


def test_vf_overrides_from_env_for_gazebo_ab_tests():
    """DRONE_CHASE_VF (A/B testing only): overrides VisualFollowConfig fields for chase_node; unknown field raises; empty -> {}."""
    import pytest
    from ros2_nodes.codec import vf_overrides_from_env
    assert vf_overrides_from_env({}) == {}
    assert vf_overrides_from_env({"DRONE_CHASE_VF": "k_rate=0.5, vertical=false,h0_n=3"}) == \
        {"k_rate": 0.5, "vertical": False, "h0_n": 3}
    with pytest.raises(ValueError):
        vf_overrides_from_env({"DRONE_CHASE_VF": "no_such_field=1"})


def test_drop_windows_from_env_for_hold_tests():
    import pytest
    from ros2_nodes.codec import drop_windows_from_env
    assert drop_windows_from_env({}) == []
    assert drop_windows_from_env({"DRONE_CHASE_DROP_DET": "20:23, 50:51.5"}) == [(20.0, 23.0), (50.0, 51.5)]
    with pytest.raises(ValueError):
        drop_windows_from_env({"DRONE_CHASE_DROP_DET": "5:5"})


def test_vehicle_core_dead_reckons_late_gps_fix():
    """vehicle_interface publishes state at 20 Hz stamped at publish time: pos = fix + v * (t - t_fix), capped at 2 s."""
    p = VehicleCore.dead_reckon(np.array([10.0, 0.0, 5.0]), 1.0, np.array([-14.0, 1.0, 0.0]), 2.6)
    assert np.allclose(p, [10.0 - 14.0 * 1.6, 1.6, 5.0])
    assert np.allclose(VehicleCore.dead_reckon(np.zeros(3), 0.0, np.array([1.0, 0, 0]), 9.0), [2.0, 0.0, 0.0])
    assert np.allclose(VehicleCore.dead_reckon(np.zeros(3), 1.0, np.array([1.0, 0, 0]), 0.5), 0.0)   # backward clock: unchanged


def test_follow_factory_from_env():
    from user_behaviors.simple_follow import SimpleFollow, make_simple_follow_accel
    assert codec.follow_factory_from_env({}) is None
    f = codec.follow_factory_from_env({"DRONE_CHASE_FOLLOW_IMPL": "user_behaviors.simple_follow:make_simple_follow_accel"})
    assert f is make_simple_follow_accel and isinstance(f(), SimpleFollow) and f().cfg.accel
    with pytest.raises(ValueError):
        codec.follow_factory_from_env({"DRONE_CHASE_FOLLOW_IMPL": "user_behaviors.simple_follow"})


def test_ballistic_crash_momentum_and_free_fall():
    from ros2_nodes.eval_core import BallisticCrash
    crash = BallisticCrash(
        p0=np.array([500.0, 0.0, 100.0]),
        v_target=np.array([-14.0, 0.0, 0.0]),
        v_drone=np.array([-32.0, 0.0, 0.0]),
        yaw0=math.pi,
        t0=80.0,
    )
    # Inelastic momentum: (3.5*(-32) + 1.5*(-14)) / 5.0 = -26.6 m/s (carries target forward, no bounce-back)
    assert crash.v[0] == pytest.approx(-26.6)
    assert crash.v[2] < 0.0
    for k in range(1, 11):
        p1, v1, q1 = crash.step(80.0 + 0.05 * k)
    assert p1[0] < 490.0 and p1[2] < 99.0 and v1[2] < -4.0
    assert math.isclose(sum(c * c for c in q1), 1.0, rel_tol=1e-6)
    for k in range(11, 200):
        p_end, v_end, _ = crash.step(80.0 + 0.05 * k)
    assert crash.on_ground and p_end[2] == pytest.approx(crash.ground_z_m) and np.allclose(v_end, 0.0)


def test_hold_height_raised_when_drone_stands_high():
    """Drone on control tower roof (U ~= 12.7 m): 5 m hold height is raised; on ground it stays unchanged."""
    from ros2_nodes.vehicle_core import VehicleCore
    f = GeoFrame(Origin(36.0, 127.0, 50.0))
    hold = np.array([5.0, 5.0, 5.0])
    ground, roof = VehicleCore(f, hold), VehicleCore(f, hold)
    assert not ground.raise_hold_above(0.2) and ground.hold_enu[2] == 5.0
    assert roof.raise_hold_above(12.7) and roof.hold_enu[2] == pytest.approx(17.7)
    assert not roof.raise_hold_above(12.7) and hold[2] == 5.0          # caller's array is not mutated
