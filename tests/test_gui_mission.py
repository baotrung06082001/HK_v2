import json
import math
from pathlib import Path

import numpy as np
import pytest

from core.mission import PHASE_GO, PHASE_HOVER, PHASE_TRACKING
from gui.session import Session
from gui.snapshot import mission_lines
from tests.gui_legacy import legacy_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def sess():
    s = Session(ROOT, settings=legacy_settings(ROOT))
    s.set_param("stop_at_arrival", False)          # these tests cover the whole mission (follow -> table ends -> hover)
    s.load_scenario(s.list_scenarios()["constant_turn"], 7)
    yield s
    s.close()


def run_to(s, t, dt=0.1):
    while s.t_now < t - 1e-9:
        s.advance(min(dt, t - s.t_now))


def test_drone_waits_until_lets_go(sess):
    d0 = sess.drone.p_enu.copy()
    run_to(sess, 8.0)
    assert sess.phase == PHASE_TRACKING and sess.plan is not None        # preview plan exists while drone stays stationary
    np.testing.assert_array_equal(sess.drone.p_enu, d0)
    assert len(sess.snapshot().drone_path) == 1


def test_lets_go_requires_initialised_ekf(sess):
    with pytest.raises(ValueError):
        sess.lets_go()


def test_lets_go_freezes_ekf_and_flies(sess):
    run_to(sess, 8.0)
    sess.lets_go()
    assert sess.phase == PHASE_GO
    n_meas, t_ekf, pv = sess.n_meas, sess.tracker.ekf.t, sess.pred_version
    frozen_pred = sess.pred
    d0 = sess.drone.p_enu.copy()
    run_to(sess, 20.0)
    assert sess.n_meas == n_meas and sess.tracker.ekf.t == t_ekf          # EKF stops ingesting measurements
    assert sess.n_ignored > 50 and sess.pred_version == pv and sess.pred is frozen_pred
    assert np.linalg.norm(sess.drone.p_enu - d0) > 20.0                     # drone has moved
    est = sess.estimate()                                                    # predicted state at t_now
    k = int(np.argmin(np.abs(frozen_pred.t_s - 20.0)))
    np.testing.assert_allclose(est.p_enu, frozen_pred.p_enu[k], atol=1e-6)
    snap = sess.snapshot()
    assert snap.phase == PHASE_GO and snap.t_go_s == pytest.approx(8.0)
    assert np.isfinite(snap.d_true_now_m) and snap.d_true_min_m <= snap.d_true_now_m
    assert snap.in_fov_now is not None and 0.0 <= snap.fov_fraction <= 1.0
    with pytest.raises(ValueError):
        sess.lets_go()


def test_safe_distance_to_predicted_target_after_go(sess):
    """Planner maintains safe_dist from the predicted target along the flown trajectory."""
    run_to(sess, 8.0)
    sess.lets_go()
    prm = sess.settings.planner
    worst = math.inf
    while sess.t_now < 30.0:
        sess.advance(0.1)
        worst = min(worst, float(np.linalg.norm(sess.drone.p_enu - sess.estimate().p_enu)))
    assert worst >= prm.safe_dist_m - 0.5


def test_keeps_following_after_prediction_table_ends(sess):
    """After the 60 s prediction table ends, the drone keeps following via constant-velocity extrapolation instead of hovering."""
    sess.load_scenario(sess.list_scenarios()["long_oval"], 3)                # 240 s scenario exceeds 60 s prediction horizon
    run_to(sess, 5.0)
    sess.lets_go()
    t_end = sess.frozen.t_end_s
    assert t_end == pytest.approx(5.0 + 59.0)
    run_to(sess, t_end + 15.0, dt=0.25)
    assert sess.phase == PHASE_GO and sess.plan.info.get("status") != "hover"
    assert any("60 s prediction used up" in n for n in sess.messages)
    assert np.linalg.norm(sess.drone.v_enu[:2]) > 1.0                       # still flying toward extrapolated target
    tgt = sess._target()
    assert tgt is not None and tgt[0].t_s[-1] > sess.t_now + 30.0
    assert "used up" in mission_lines(sess.snapshot())[0]


def test_seek_replays_lets_go_and_reset_clears_it(sess):
    run_to(sess, 8.0)
    sess.lets_go()
    run_to(sess, 11.5)                                                        # before arrival breakpoint (~12.1 s): approach locked
    p_cont = sess.drone.p_enu.copy()
    sess.seek(11.5)                                                           # replays from start with Let's go at t = 8
    assert sess.phase == PHASE_GO and sess.snapshot().t_go_s == pytest.approx(8.0)
    assert np.linalg.norm(sess.drone.p_enu - p_cont) < 15.0                   # coarse seek steps produce small deviation
    sess.seek(18.0)                     # after breakpoint: visual follow is active
    assert sess.phase == PHASE_GO and sess.behavior.visual_follow_running
    sess.reset()
    assert sess.phase == PHASE_TRACKING
    run_to(sess, 12.0)
    assert sess.phase == PHASE_TRACKING


def test_tracker_params_locked_after_go(sess):
    run_to(sess, 8.0)
    sess.lets_go()
    t_ekf = sess.tracker.ekf.t
    sess.set_param("tracker.ekf.r_pos_scale", 3.0)
    sess.apply_pending()
    assert sess.tracker.ekf.t == t_ekf and sess.phase == PHASE_GO
    assert any("frozen" in m for m in sess.messages)


def test_target_override_start_and_speed_limit(sess):
    o = sess.frame.origin
    lat, lon = o.lat_deg + 0.001, o.lon_deg - 0.001                          # ~111 m North, 89 m West
    sess.set_target(override_start=True, lat_deg=lat, lon_deg=lon, alt_amsl_m=o.alt_m + 5.0, psi_deg=90.0, v_max_mps=8.0)
    tr = sess.truth
    e, n, u = sess.frame.geodetic_to_enu(lat, lon, o.alt_m + 5.0)
    assert tr.pE_m[0] == pytest.approx(e, abs=0.01) and tr.pN_m[0] == pytest.approx(n, abs=0.01)
    assert tr.pU_m[0] == pytest.approx(u, abs=0.01)
    assert tr.psi_rad[0] == pytest.approx(math.pi / 2, abs=1e-6)               # psi = 90 deg (North)
    assert tr.speed_mps.max() <= 8.0 + 1e-6
    assert sess.predictor.v_max_mps == 8.0
    sess.set_target(override_start=False, v_max_mps=40.0)
    assert sess.truth.pE_m[0] == pytest.approx(0.0, abs=1e-6)                 # reverts to scenario file start


def test_drone_start_geodetic_and_origin_change(sess, tmp_path):
    o = sess.frame.origin
    sess.set_drone_start_geodetic(o.lat_deg - 0.0005, o.lon_deg + 0.0005, o.alt_m + 30.0)
    lat, lon, alt = sess.drone_start_geodetic()
    assert (lat, lon) == pytest.approx((o.lat_deg - 0.0005, o.lon_deg + 0.0005), abs=1e-9)
    assert alt == pytest.approx(o.alt_m + 30.0, abs=1e-6)
    d = sess.settings.drone                                                  # U approx 30 - d^2/(2R) (~0.4 mm curvature)
    np.testing.assert_allclose(sess.drone.p_enu, [d.e_m, d.n_m, d.u_m], atol=1e-9)
    assert d.u_m == pytest.approx(30.0, abs=1e-3)
    sess.set_origin(o.lat_deg + 0.01, o.lon_deg, o.alt_m)                     # shift origin ~1.1 km North
    assert sess.drone_start_geodetic() == pytest.approx((lat, lon, alt), abs=1e-6)   # drone preserves geodetic position
    assert sess.settings.drone.n_m < -1000.0
    assert sess.source is not None and sess.truth is not None                # scenario regenerated
    p = sess.save_origin(tmp_path / "origin.json")
    d = json.loads(p.read_text())
    assert d["lat_deg"] == pytest.approx(o.lat_deg + 0.01) and d["alt_datum"] == "AMSL"


def test_plan_drawn_to_display_horizon(sess):
    run_to(sess, 8.0)
    sess.display_horizon_s = 30.0                                   # beyond planner horizon (15 s): extends follow path
    s = sess.snapshot()
    assert s.plan_t_end_s == pytest.approx(s.pred.t_ref_s + 30.0)
    assert s.plan_ext is not None and len(s.plan_ext) > 10
    np.testing.assert_allclose(s.plan_ext[0], sess.plan.p_enu[-1])
    sess.display_horizon_s = 5.0                                    # shorter horizon trims plan without extension
    s = sess.snapshot()
    from gui.snapshot import plan_visible
    P, _ = plan_visible(s)
    assert s.plan_ext is None and len(P) < len(sess.plan) and sess.plan.t_s[len(P) - 1] <= s.plan_t_end_s + 1e-9
    sess.lets_go()
    run_to(sess, 20.0)
    sess.display_horizon_s = 30.0
    s = sess.snapshot()
    assert s.pred.t_ref_s == pytest.approx(20.0)                    # after Go: draws remaining prediction from t_now
    assert s.plan_t_end_s == pytest.approx(50.0) and s.plan_ext is not None


def test_target_speed_follows_scenario_and_applies_per_run(sess):
    sc = sess.list_scenarios()
    sess.load_scenario(sc["straight"], 7)                       # design speed 20 m/s
    assert sess.settings.target.v_max_mps == pytest.approx(20.0)
    assert sess.truth.speed_mps.max() == pytest.approx(20.0, abs=0.2)
    sess.set_target(v_max_mps=8.0)                              # override for current run
    assert sess.truth.speed_mps.max() <= 8.0 + 1e-6 and sess.predictor.v_max_mps == 8.0
    o = sess.frame.origin
    sess.set_origin(o.lat_deg, o.lon_deg + 0.001, o.alt_m)      # reloading same scenario keeps 8 m/s override
    assert sess.settings.target.v_max_mps == 8.0 and sess.truth.speed_mps.max() <= 8.0 + 1e-6
    sess.load_scenario(sc["constant_turn"], 7)                  # another scenario resets to its 12 m/s design speed
    assert sess.settings.target.v_max_mps == pytest.approx(12.0)
    assert sess.truth.speed_mps.max() == pytest.approx(12.0, abs=0.2)


def test_target_start_in_enu_or_gps(sess):
    sess.set_target(override_start=True, start_frame="enu", e_m=150.0, n_m=-40.0, u_m=2.0, psi_deg=180.0)
    assert sess.truth.pE_m[0] == pytest.approx(150.0, abs=1e-6) and sess.truth.pN_m[0] == pytest.approx(-40.0, abs=1e-6)
    assert sess.truth.pU_m[0] == pytest.approx(2.0, abs=1e-6)
    lat, lon, alt = sess.frame.enu_to_geodetic([150.0, -40.0, 2.0])     # equivalent GPS input yields same trajectory
    sess.set_target(start_frame="gps", lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt))
    assert sess.truth.pE_m[0] == pytest.approx(150.0, abs=1e-3) and sess.truth.pN_m[0] == pytest.approx(-40.0, abs=1e-3)
    with pytest.raises(ValueError):
        sess.set_target(start_frame="ned")


def test_custom_duration_extends_or_trims_scenario(sess):
    sc = sess.list_scenarios()
    assert sess.settings.sim_duration_s == 120.0               # GUI default
    sess.set_duration(0.0)
    sess.load_scenario(sc["straight"], 7)                      # auto uses scenario's native 30 s duration
    assert sess.t1 == pytest.approx(30.0, abs=0.1)
    sess.set_duration(90.0)
    assert sess.t1 == pytest.approx(sess.t0 + 90.0)
    tr = sess.truth
    assert tr.t1_s >= sess.t1 - 1e-6                           # target trajectory extended to cover full duration
    i = int(np.searchsorted(tr.t_s, 80.0))
    assert tr.speed_mps[i] == pytest.approx(20.0, abs=0.5)     # straight extension at final speed
    assert abs(tr.pN_m[i]) < 1e-6                              # stays on original straight line
    run_to(sess, 90.0, dt=0.5)
    assert sess.finished and sess.t_now == pytest.approx(90.0)
    sess.set_duration(12.0)                                    # shorter duration ends earlier
    assert sess.t1 == pytest.approx(sess.t0 + 12.0)
    sess.set_duration(0.0)                                     # auto reverts to scenario duration
    assert sess.t1 == pytest.approx(30.0, abs=0.1)


def test_drone_default_start_and_speed_line(sess):
    from gui.snapshot import drone_speed_line
    np.testing.assert_allclose(sess.drone.p_enu, [5.0, 5.0, 5.0])
    run_to(sess, 8.0)
    sess.lets_go()
    run_to(sess, 14.0)
    line = drone_speed_line(sess.snapshot())
    sp = float(np.linalg.norm(sess.drone.v_enu))
    assert sp > 1.0 and f"{sp:5.2f} m/s" in line and "km/h" in line


def test_fast_drone_reaches_its_effective_limits(sess):
    """Fast drone configuration reaches its effective cruise limit (~57 m/s = 60 * 95% throttle)."""
    from core.planner_api import effective_limits
    sess.set_duration(60.0)
    sess.load_scenario(sess.list_scenarios()["straight_long"], 7)
    for k, v in (("planner.v_max_mps", 60.0), ("planner.a_max_mps2", 10.0), ("planner.tilt_max_deg", 65.0),
                 ("planner.thrust_acc_max_mps2", 3 * 9.80665), ("planner.j_max_mps3", 40.0)):
        sess.set_param(k, v)
    sess.apply_pending()
    run_to(sess, 16.0)
    sess.lets_go()
    vmax = 0.0
    while sess.t_now < 36.0:
        sess.advance(0.1)
        vmax = max(vmax, float(np.hypot(*sess.drone.v_enu[:2])))
    lim = effective_limits(sess.settings.planner)
    assert vmax == pytest.approx(lim["v_h_mps"], rel=0.03) and vmax > 50.0
    assert sess.d_true_min < 40.0


def test_planner_presets_change_only_dynamics(sess):
    sess.set_param("planner.offset_dx_m", -20.0)
    sess.apply_planner_preset("fpv")
    p = sess.settings.planner
    assert p.tilt_max_deg == 70.0 and p.thrust_acc_max_mps2 > 50.0 and p.offset_dx_m == -20.0 and p.tau_dyn_s == 0.0
    assert p.cruise_throttle == 0.95 and p.plan_margin == 1.0                 # 95% cruise throttle, 100% peak margin
    sess.apply_planner_preset("standard")
    assert sess.settings.planner.tilt_max_deg == 25.0 and sess.settings.planner.offset_dx_m == -20.0
    with pytest.raises(ValueError):
        sess.apply_planner_preset("jet")


def test_vehicle_presets_match_gazebo_dynamics(sess):
    """Drone tab iris/ksisr presets match Gazebo SITL dynamics while preserving offset and camera settings."""
    from gui.gazebo_launch import vehicle_dynamics
    sess.set_param("planner.offset_dx_m", -25.0)
    for name in ("ksisr", "iris"):
        sess.apply_planner_preset(name)
        p = sess.settings.planner
        assert all(getattr(p, k) == v for k, v in vehicle_dynamics(name).items())
        assert p.offset_dx_m == -25.0 and p.tau_dyn_s == 0.0 and p.tau_link_s == 0.0
    assert sess.settings.planner.tilt_max_deg == 25.0
    sess.apply_planner_preset("ksisr")
    assert sess.settings.planner.tilt_max_deg > 70.0 and sess.settings.planner.v_max_mps > 40.0


def test_time_to_follow_position(sess):
    from gui.snapshot import dashboard_values
    sess.load_scenario(sess.list_scenarios()["long_circle"], 3)       # accurate CTRV prediction reaches true follow point
    run_to(sess, 15.0)
    sess.lets_go()
    assert math.isnan(sess.t_arrive_pred)
    run_to(sess, 16.0)
    d = dashboard_values(sess.snapshot())
    assert math.isnan(d["t_arrive_pred"]) and d["d_follow_pred"] > 50.0         # still far: reports remaining distance
    run_to(sess, 35.0)
    prm = sess.settings.planner
    assert 3.0 < sess.t_arrive_pred < 12.0
    assert sess.t_arrive_true >= sess.t_arrive_pred - 0.5 and sess.t_arrive_true < 20.0
    first = sess.t_arrive_pred
    run_to(sess, 40.0)
    assert sess.t_arrive_pred == first                                       # recorded on first arrival only
    sess.seek(35.0)                                                           # seek replay matches
    assert sess.t_arrive_pred == pytest.approx(first, abs=1.0)
    assert prm.capture_pos_tol_m == 3.0


def test_distance_to_base_is_horizontal(sess):
    from gui.snapshot import dashboard_values
    sess.set_target(override_start=True, start_frame="enu", e_m=300.0, n_m=400.0, u_m=200.0, psi_deg=180.0)
    run_to(sess, 3.0)
    s = sess.snapshot()
    d = dashboard_values(s)
    assert d["dist_m"] == pytest.approx(float(np.hypot(*(s.meas_pos - s.base_enu)[:2])), abs=1e-9)
    assert d["dist_m"] < float(np.linalg.norm(s.meas_pos - s.base_enu)) - 20.0     # 200 m altitude makes 2D distance clearly less than 3D


def test_simulation_stops_at_arrival():
    """Default (stop_at_arrival): the run ends the moment the drone reaches the follow point of the PREDICTED car with matched
    velocity; advance() and seek() cannot go past it; Reset re-arms; the status line says ARRIVED."""
    from gui.snapshot import mission_lines
    s = Session(ROOT, settings=legacy_settings(ROOT))
    try:
        assert s.settings.stop_at_arrival
        s.load_scenario(s.list_scenarios()["long_circle"], 3)
        run_to(s, 15.0)
        s.lets_go()
        for _ in range(400):
            if s.finished:
                break
            s.advance(0.1)
        prm = s.settings.planner
        assert s.arrived and s.finished and s.phase == PHASE_GO
        assert 3.0 < s.t_arrive_pred < 12.0
        assert s.t_now == pytest.approx(15.0 + s.t_arrive_pred, abs=1e-6)        # stopped AT the arrival step
        assert s.d_follow_pred <= prm.capture_pos_tol_m
        t_stop, p_stop = s.t_now, s.drone.p_enu.copy()
        s.advance(1.0)
        assert s.t_now == t_stop and np.allclose(s.drone.p_enu, p_stop)           # frozen
        assert any("ARRIVED" in ln for ln in mission_lines(s.snapshot()))
        s.seek(t_stop + 10.0)                                                      # replay stops at arrival too (no hang)
        assert s.arrived and s.t_now == pytest.approx(t_stop, abs=0.3)
        with pytest.raises(ValueError):                                            # nothing to resume before arrival
            Session(ROOT, settings=legacy_settings(ROOT)).resume_after_arrival()
        s.resume_after_arrival()                                                   # keep following from the stop point
        assert not s.arrived and not s.finished
        t_res = s.t_now                                  # the replay (0.25 s steps) stops within one step of t_stop
        worst = 0.0
        for _ in range(30):                                                        # normal GUI stepping (replans at 1.5 Hz)
            s.advance(0.1)
            worst = max(worst, s.d_follow_pred)
        assert s.t_now == pytest.approx(t_res + 3.0) and s.phase == PHASE_GO and not s.arrived
        assert worst <= 10.0                       # keeps following (measured ≤ 7 m: FOV slack pulls it off the point)
        assert not any("ARRIVED" in ln for ln in mission_lines(s.snapshot()))
        with pytest.raises(ValueError):
            s.resume_after_arrival()
        s.seek(t_stop + 10.0)                                                      # a replay stops at arrival again
        assert s.arrived and s.t_now == pytest.approx(t_stop, abs=0.3)
        s.seek(16.0)                                                               # seeking back re-opens the run
        assert not s.arrived and not s.finished and s.t_now == pytest.approx(16.0)
        s.reset()
        assert not s.arrived and not s.finished and s.phase == PHASE_TRACKING
    finally:
        s.close()
