"""Tests for DnB, UtI, DnBR, and UtR seamless mission branches."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.behavior import BEHAVIOR_FOLLOW, BEHAVIOR_LAST_PHASE, R_to_quat_xyzw
from core.ekf import TrackerConfig
from core.geo import GeoFrame
from core.io_schema import Measurement
from core.mission import PHASE_GO, PHASE_HOVER
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner import SocpPlanner, body_axes, drag_accel
from core.planner_api import (
    APPROACH_BEHIND,
    APPROACH_DIRECT,
    APPROACH_DIRECT_INTCPTV_1,
    APPROACH_DNB,
    APPROACH_DNBR,
    APPROACH_UTI,
    APPROACH_UTR,
    CarState,
    DroneState,
    PlannerParams,
)
from core.predictor import ENUPrediction
from gui.gazebo_launch import GazeboOptions, build_launch
from gui.params import GuiSettings
from gui.session import DIRECT_HIT_RADIUS_M, Session
from sim.ideal_bbox import ideal_detection

ROOT = Path(__file__).resolve().parents[1]


def _straight_prediction(t0: float = 0.0, p0=(220.0, 0.0, 60.0), v=(-14.0, 0.0, 0.0), n: int = 120, dt: float = 0.5):
    ts = t0 + dt * np.arange(1, n + 1, dtype=float)
    p0 = np.asarray(p0, float)
    v = np.asarray(v, float)
    ps = p0[None, :] + (ts - t0)[:, None] * v[None, :]
    vs = np.tile(v, (n, 1))
    psi = np.full(n, math.atan2(v[1], v[0]))
    sig_p = np.full((n, 3), 0.5)
    sig_v = np.full((n, 3), 0.1)
    cov = np.tile(np.eye(4) * 0.25, (n, 1, 1))
    pred = ENUPrediction(t_ref_s=t0, t_s=ts, p_enu=ps, v_enu=vs, sigma_p_enu=sig_p, sigma_v_enu=sig_v,
                         cov_pv_en=cov, psi_rad=psi, model="cv")
    car0 = CarState(t_s=t0, p_enu=p0.copy(), v_enu=v.copy(), psi_rad=float(psi[0]))
    return pred, car0


def test_socp_dnb_and_uti_target_follow_point_without_velocity_matching_braking():
    """DnB and UtI both target the FOLLOW POINT T(T_c) (distinct from Direct Intcptv_1 which targets C(T_c)),
    while eliminating velocity-matching braking at T(T_c) for faster tail-chase entry."""
    pl = SocpPlanner()
    base_prm = PlannerParams.fpv(14.0, offset_dx_m=-30.0, offset_h_m=0.0, min_clear_over_car_m=0.0,
                                 tau_link_s=0.0, tau_dyn_s=0.0)

    # 1. Tail-chase geometry: DnB and UtI must NOT brake down to target speed (14 m/s) at T(T_c)
    pred_tc, car0_tc = _straight_prediction(t0=0.0, p0=(260.0, 0.0, 60.0), v=(14.0, 0.0, 0.0))
    drone = DroneState(t_s=0.0, p_enu=np.array([0.0, 0.0, 5.0]), v_enu=np.zeros(3), yaw_rad=0.0)

    p_direct = pl.plan(drone, pred_tc, car0_tc, replace(base_prm, approach_mode=APPROACH_DIRECT))
    p_dnb = pl.plan(drone, pred_tc, car0_tc, replace(base_prm, approach_mode=APPROACH_DNB))
    p_uti = pl.plan(drone, pred_tc, car0_tc, replace(base_prm, approach_mode=APPROACH_UTI))
    p_di = pl.plan(drone, pred_tc, car0_tc, replace(base_prm, approach_mode=APPROACH_DIRECT_INTCPTV_1))

    for mode, p_m in ((APPROACH_DNB, p_dnb), (APPROACH_UTI, p_uti)):
        assert p_m.info["approach_mode"] == mode and p_m.info["status"] == "ok"
        assert p_m.info["T_c_s"] < p_direct.info["T_c_s"] - 0.4
        tc = p_m.info["t_capture_s"]
        pos_tc, vel_tc, _ = p_m.at(tc)
        tgt_tc = np.array([260.0 + 14.0 * tc, 0.0, 60.0])
        # Arrives at the FOLLOW POINT (30 m behind target), NOT at target nose like Direct Intcptv_1
        assert np.linalg.norm(pos_tc - tgt_tc) == pytest.approx(30.0, abs=1.0)
        # Does NOT brake down to 14 m/s: exits T(T_c) at high closing speed toward target!
        assert vel_tc[0] > 30.0

    tc_di = p_di.info["t_capture_s"]
    pos_di, _, _ = p_di.at(tc_di)
    assert np.linalg.norm(pos_di - np.array([260.0 + 14.0 * tc_di, 0.0, 60.0])) < 1.0

    # 2. Head-on geometry: DnB arrives at follow point (30 m behind target) faster than Direct;
    # UtI executes From-behind U-turn to follow point faster than Behind; DnBR/UtR match Direct/Behind.
    pred_ho, car0_ho = _straight_prediction(t0=0.0, p0=(260.0, 0.0, 60.0), v=(-14.0, 0.0, 0.0))
    ho_direct = pl.plan(drone, pred_ho, car0_ho, replace(base_prm, approach_mode=APPROACH_DIRECT))
    ho_behind = pl.plan(drone, pred_ho, car0_ho, replace(base_prm, approach_mode=APPROACH_BEHIND))
    ho_dnb = pl.plan(drone, pred_ho, car0_ho, replace(base_prm, approach_mode=APPROACH_DNB))
    ho_uti = pl.plan(drone, pred_ho, car0_ho, replace(base_prm, approach_mode=APPROACH_UTI))
    ho_dnbr = pl.plan(drone, pred_ho, car0_ho, replace(base_prm, approach_mode=APPROACH_DNBR))
    ho_utr = pl.plan(drone, pred_ho, car0_ho, replace(base_prm, approach_mode=APPROACH_UTR))

    assert ho_dnb.info["T_c_s"] <= ho_direct.info["T_c_s"]
    assert ho_uti.info["T_c_s"] <= ho_behind.info["T_c_s"]
    # Both DnB and UtI arrive at follow point (30 m East of target) flying West (<= -14 m/s) into target's tail
    for p_m in (ho_dnb, ho_uti):
        tc = p_m.info["t_capture_s"]
        pos_tc, vel_tc, _ = p_m.at(tc)
        tgt_tc = np.array([260.0 - 14.0 * tc, 0.0, 60.0])
        assert np.linalg.norm(pos_tc - tgt_tc) == pytest.approx(30.0, abs=1.0)
        assert vel_tc[0] <= -13.5
    np.testing.assert_allclose(ho_dnbr.p_enu, ho_direct.p_enu, atol=1e-5)
    np.testing.assert_allclose(ho_utr.p_enu, ho_behind.p_enu, atol=1e-5)


@pytest.mark.parametrize("mode,expected_beh,expect_nobrake", [
    (APPROACH_DNB, BEHAVIOR_LAST_PHASE, True),
    (APPROACH_UTI, BEHAVIOR_LAST_PHASE, True),
    (APPROACH_DNBR, BEHAVIOR_FOLLOW, False),
    (APPROACH_UTR, BEHAVIOR_FOLLOW, False),
])
def test_chase_pipeline_all_seamless_modes_handoff_at_follow_point(mode: str, expected_beh: str, expect_nobrake: bool):
    """Onboard ChasePipeline: DnB & UtI hand off at the follow point without velocity-matching braking into
    non-braking LAST_PHASE and collide; DnBR & UtR hand off seamlessly into Follow & film."""
    frame = GeoFrame.from_json(ROOT / "configs" / "origin.json")
    tcfg = replace(TrackerConfig.from_yaml(ROOT / "configs" / "tracker_default.yaml"), model="auto")
    prm = PlannerParams.fpv(
        14.0,
        offset_dx_m=-30.0,
        offset_h_m=0.0,
        min_clear_over_car_m=0.0,
        cam_tilt_deg=0.0,
        cam_gimbal=True,
        fov_h_deg=52.6,
        fov_v_deg=40.7,
        tau_link_s=0.0,
        tau_dyn_s=0.0,
        approach_mode=mode,
    )
    pipe = ChasePipeline(frame, tcfg, prm, cfg=PipelineConfig(closed_loop=False, lock_approach=True), clock="SIM")
    pipe.set_zoom(0.25)

    def true_tgt(t: float):
        return np.array([180.0 + 12.0 * t, 0.0, 50.0]), np.array([12.0, 0.0, 0.0])

    for k in range(21):
        t = 0.2 * k
        pt, vt = true_tgt(t)
        lat, lon, alt = frame.enu_to_geodetic(pt)
        m = Measurement(
            t_meas_s=t, t_rx_s=t, clock="SIM",
            lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
            vE_mps=float(vt[0]), vN_mps=float(vt[1]), vD_mps=float(-vt[2]),
            sigE_m=0.5, sigN_m=0.5, sigD_m=0.5, sigvE_mps=0.1, sigvN_mps=0.1, sigvD_mps=0.1,
        )
        pipe.ingest(m)

    t_now = 4.0
    drone = DroneState(t_s=t_now, p_enu=np.array([10.0, 0.0, 50.0]), v_enu=np.zeros(3), yaw_rad=0.0)
    pipe.go(t_now, drone)
    assert pipe.status()["approach_mode"] == mode

    handed_off = False
    d_min = math.inf
    dt = 0.05
    for _ in range(500):
        t_now += dt
        if pipe.plan is not None:
            p, v, yaw = pipe.plan.at(t_now)
            a = pipe.plan.acc_at(t_now)
            drone = DroneState(t_s=t_now, p_enu=p, v_enu=v, yaw_rad=yaw, a_enu=a)
        a_cur = drone.a_enu if drone.a_enu is not None else np.zeros(3)
        xb, yb, zb = body_axes(a_cur[None, :], drag_accel(drone.v_enu[None, :], prm.drag_per_m, prm.drag_lin_per_s),
                               np.array([drone.yaw_rad]))
        R = np.column_stack([xb[0], yb[0], zb[0]])
        pipe.add_drone_state(t_now, drone.p_enu, drone.v_enu, R_to_quat_xyzw(R))

        pt, _ = true_tgt(t_now)
        det = ideal_detection(t_now, drone.p_enu, R, pt, prm, 0.6)
        pipe.add_detection(det, (drone.p_enu, R))

        was_arrived = pipe.arrived
        pipe.step(t_now, drone)
        if not was_arrived and pipe.arrived:
            assert pipe.behavior.active == expected_beh
            if expected_beh == BEHAVIOR_LAST_PHASE:
                assert pipe.arrival.mode == "tail_chase_handoff"
                assert pipe.behavior.last_phase.cfg.no_axial_brake is expect_nobrake
                assert pipe.plan is not None and pipe.plan.planner == "pn_intercept"
                assert pipe.follow_dist_m == pytest.approx(30.0, abs=1e-6)
                handed_off = True
            else:
                assert pipe.behavior.visual_follow_running
                handed_off = True
                break

        d = float(np.linalg.norm(drone.p_enu - pt))
        d_min = min(d_min, d)
        if expected_beh == BEHAVIOR_LAST_PHASE and d <= DIRECT_HIT_RADIUS_M:
            break

    assert handed_off, (mode, pipe.notes[-10:])
    if expected_beh == BEHAVIOR_LAST_PHASE:
        assert d_min <= DIRECT_HIT_RADIUS_M, (mode, d_min, pipe.notes[-10:])


def test_gui_session_dnb_uti_faster_than_braking_and_dnbr_utr_recon(tmp_path: Path):
    """End-to-end Session verification:
    - DnB hits faster than Direct+LAST_PHASE (no braking at follow point, never pauses)
    - UtI hits faster than Behind+LAST_PHASE (no braking at follow point, never pauses)
    - DnBR & UtR enter Follow & film recon seamlessly without pausing or ramming."""
    def run_intercept(mode: str, psi=None, e0=None):
        s = Session(ROOT, settings=GuiSettings.default(ROOT))
        try:
            s.apply_planner_preset("ksisr")
            if mode in (APPROACH_DIRECT, APPROACH_BEHIND):
                s.set_param("stop_at_arrival", False)
                s.set_param("after_approach", BEHAVIOR_LAST_PHASE)
            s.set_param("planner.approach_mode", mode)
            scn_path = s.list_scenarios()["straight_long"]
            s.load_scenario(scn_path, seed=1)
            if psi is not None:
                s.set_target(e_m=e0, n_m=0.0, u_m=100.0, psi_deg=psi, v_max_mps=14.0)
            s.apply_pending()
            if mode in (APPROACH_DNB, APPROACH_UTI):
                lp = build_launch(ROOT, s.settings, s.frame, scn_path, 1, s.link_cfg_path, s.target_start_enu(),
                                  GazeboOptions(vehicle="ksisr", log_dir=tmp_path / f"{mode}_log"))
                assert f"planner.approach_mode:={mode}" in " ".join(lp.argv)
            while s.t_now < 8.0 - 1e-9:
                s.advance(0.2)
            s.lets_go()
            t_go = s.t_now
            saw_lp = False
            while s.t_now < t_go + 45.0 and not s.finished and s.phase != PHASE_HOVER:
                s.advance(0.1)
                assert not s.arrived
                if s.behavior.active == BEHAVIOR_LAST_PHASE:
                    saw_lp = True
            assert saw_lp and s._target_impacted and s.d_true_min <= DIRECT_HIT_RADIUS_M, (mode, s.d_true_min, s.messages[-10:])
            return s._t_impact - t_go
        finally:
            s.close()

    # Head-on: stability-controlled DnB stays faster than Direct+LAST_PHASE (pure 180-deg reversal has no
    # tail-chase braking to skip, so gains come from non-zero axial exit accel + seamless handoff without
    # sacrificing attitude stability), while UtI beats Behind+LAST_PHASE by >2 s.
    t_direct = run_intercept(APPROACH_DIRECT)
    t_dnb = run_intercept(APPROACH_DNB)
    t_behind = run_intercept(APPROACH_BEHIND)
    t_uti = run_intercept(APPROACH_UTI)
    assert t_dnb < t_direct - 0.15, (t_dnb, t_direct)
    assert t_uti < t_behind - 0.5, (t_uti, t_behind)

    # Tail-chase: huge savings (~2+ s) because zero braking down to 14 m/s!
    t_direct_tc = run_intercept(APPROACH_DIRECT, psi=0.0, e0=600.0)
    t_dnb_tc = run_intercept(APPROACH_DNB, psi=0.0, e0=600.0)
    assert t_dnb_tc < t_direct_tc - 1.5, (t_dnb_tc, t_direct_tc)

    # Recon modes: DnBR & UtR enter Follow & film seamlessly even when after_approach='last_phase' and stop_at_arrival=True
    for mode in (APPROACH_DNBR, APPROACH_UTR):
        s = Session(ROOT, settings=GuiSettings.default(ROOT))
        try:
            s.apply_planner_preset("ksisr")
            s.set_param("stop_at_arrival", True)
            s.set_param("after_approach", BEHAVIOR_LAST_PHASE)
            s.set_param("planner.approach_mode", mode)
            scn_path = s.list_scenarios()["straight_long"]
            s.load_scenario(scn_path, seed=1)
            s.apply_pending()
            while s.t_now < 8.0 - 1e-9:
                s.advance(0.2)
            s.lets_go()
            t_go = s.t_now
            saw_follow = False
            while s.t_now < t_go + 35.0 and not s.finished:
                s.advance(0.1)
                assert not s.arrived
                if s.behavior.active == BEHAVIOR_FOLLOW:
                    saw_follow = True
                    break
            assert saw_follow and s.behavior.visual_follow_running and not s._target_impacted
            for _ in range(30):
                s.advance(0.1)
            assert s.phase == PHASE_GO and not s._target_impacted and s.d_true_now > 5.0
        finally:
            s.close()


def test_tail_chase_handoff_rejects_backwards_and_unaligned_passes():
    """Regression for Gazebo onscreen DnB head-on pass: crossing within 4.5 m of the follow point while
    still flying away from the target (or rapidly opening / high lateral slip) must NEVER hand off."""
    from core.mission import tail_chase_handoff_ready

    tp = np.array([630.0, 0.0, 100.0])
    tv = np.array([-14.0, 0.0, 0.0])
    dp = np.array([660.0, 0.5, 101.0])  # ~1.1 m from follow point (660, 0, 100)

    # 1. Flying East (+18.35 m/s) away from Westbound target -> MUST NOT hand off
    assert not tail_chase_handoff_ready(dp, np.array([18.35, 0.0, 0.0]), tp, tv, 1.1, 3.0, 76.2, 77.8, 0)

    # 2. Barely reversed (-0.7 m/s West) so still opening at -13.3 m/s -> MUST NOT interrupt SOCP turnaround
    assert not tail_chase_handoff_ready(dp, np.array([-0.7, 0.0, 0.0]), tp, tv, 1.1, 3.0, 76.2, 77.8, 0)

    # 3. High lateral slip (12 m/s sideways across LOS) -> MUST NOT hand off
    assert not tail_chase_handoff_ready(dp, np.array([-18.0, 12.0, 0.0]), tp, tv, 1.1, 3.0, 76.2, 77.8, 2)

    # 4. Aligned West at -16 m/s (closing at +2 m/s, low lateral slip) -> hands off cleanly
    assert tail_chase_handoff_ready(dp, np.array([-16.0, 0.5, 0.0]), tp, tv, 1.1, 3.0, 76.2, 77.8, 0)


def test_socp_dnb_ksisr_bounds_terminal_perp_accel_and_drag_speed():
    """On KSISR dynamics, DnB SOCP must arrive at T(T_c) with calm perpendicular acceleration (low roll)
    and below the drag-saturation speed so LAST_PHASE keeps full lateral maneuver authority."""
    from core.planner_api import effective_limits
    from gui.gazebo_launch import gazebo_planner_params

    pl = SocpPlanner()
    base = PlannerParams(offset_dx_m=-30.0, offset_h_m=0.0, min_clear_over_car_m=0.0,
                         cam_tilt_deg=0.0, cam_gimbal=True, fov_h_deg=52.62, fov_v_deg=40.70,
                         approach_mode=APPROACH_DNB)
    prm = gazebo_planner_params(base, sitl_safe=True, vehicle="ksisr", car_u_m=100.0)
    v_term = float(effective_limits(prm)["v_term_mps"])

    # Tail-chase: high closing speed without saturating drag terminal speed
    pred_tc, car0_tc = _straight_prediction(t0=0.0, p0=(350.0, 0.0, 100.0), v=(14.0, 0.0, 0.0))
    drone = DroneState(t_s=0.0, p_enu=np.array([5.0, 5.0, 5.0]), v_enu=np.zeros(3), yaw_rad=0.0)
    plan_tc = pl.plan(drone, pred_tc, car0_tc, prm)
    assert plan_tc.info["status"] == "ok"
    tc = plan_tc.info["t_capture_s"]
    _, v_tc, _ = plan_tc.at(tc)
    a_tc = plan_tc.acc_at(tc)
    u_los = np.array([1.0, 0.0, 0.0])
    a_perp = a_tc - float(np.dot(a_tc, u_los)) * u_los
    assert float(np.linalg.norm(v_tc)) <= 0.82 * v_term + 1.0
    assert float(np.linalg.norm(a_perp)) <= 4.5

    # Head-on: calm perpendicular accel at T(T_c) (no 78-deg roll whip through follow point)
    pred_ho, car0_ho = _straight_prediction(t0=0.0, p0=(450.0, 0.0, 100.0), v=(-14.0, 0.0, 0.0))
    plan_ho = pl.plan(drone, pred_ho, car0_ho, prm)
    assert plan_ho.info["status"] == "ok"
    tc_ho = plan_ho.info["t_capture_s"]
    a_ho = plan_ho.acc_at(tc_ho)
    u_los_ho = np.array([-1.0, 0.0, 0.0])
    a_perp_ho = a_ho - float(np.dot(a_ho, u_los_ho)) * u_los_ho
    assert float(np.linalg.norm(a_perp_ho)) <= 4.5


def test_dnb_pn_intercept_stability_and_range_speed_regulation_and_glitch_guards():
    """Verify DnB PNIntercept:
    1. Does NOT sprint to max airframe speed when unstabilized at short range (and gently bleeds overspeed).
    2. Preserves momentum without braking when stabilized & aligned.
    3. Rejects tiny-bbox false BLIND_COAST at far range and single-frame giant bbox false LOCKED_COAST."""
    from core.behavior import BehaviorContext, StateHistory, make_last_phase_dnb
    from gui.gazebo_launch import gazebo_planner_params

    base = PlannerParams(fov_h_deg=52.62, fov_v_deg=40.70, cam_tilt_deg=0.0, cam_gimbal=True)
    prm = gazebo_planner_params(base, sitl_safe=True, vehicle="ksisr", car_u_m=100.0)
    W, H = 1440.0, 1080.0
    q_west = (0.0, 0.0, 1.0, 0.0)

    # --- 1. Unstabilized short-range overspeed: must NOT sprint forward; must gently bleed speed ---
    lp = make_last_phase_dnb()
    st_hist = StateHistory()
    p_d = np.array([35.0, 4.0, 100.0])
    v_d = np.array([-40.0, 7.0, 2.0])  # V_c ~ 26 m/s, large lateral drift + off-center
    tgt = CarState(t_s=1.0, p_enu=np.array([0.0, 0.0, 100.0]), v_enu=np.array([-14.0, 0.0, 0.0]), psi_rad=math.pi)
    st_hist.add(1.0, p_d, v_d, q_west)
    st_hist.add(1.05, p_d + v_d * 0.05, v_d, q_west)
    # Off-center bbox (~10 deg right & down)
    det1 = dict(t=1.0, state="TRACK", bbox=[960.0, 700.0, 1000.0, 730.0], width=W, height=H, conf=0.8)
    det2 = dict(t=1.05, state="TRACK", bbox=[980.0, 710.0, 1020.0, 740.0], width=W, height=H, conf=0.8)
    lp.plan(BehaviorContext(1.0, 0.0, DroneState(1.0, p_d, v_d, math.pi), None, tgt, prm, None, (det1,), st_hist))
    plan_u = lp.plan(BehaviorContext(1.05, 0.0, DroneState(1.05, p_d + v_d * 0.05, v_d, math.pi), None, tgt, prm, None, (det2,), st_hist))
    assert lp.mode == "pn_track"
    assert lp.stability < 0.25
    assert lp.vc_des_cmd <= 13.0
    # Axial command along u_last must NOT accelerate forward while unstabilized & overspeeding
    assert float(np.dot(plan_u.a_enu[0], lp.u_last)) <= 0.0

    # --- 2. Stabilized aligned pass: preserves momentum (no axial braking) ---
    lp_s = make_last_phase_dnb()
    st_s = StateHistory()
    p_s = np.array([30.0, 0.0, 100.0])
    v_s = np.array([-36.0, 0.0, 0.0])  # V_c = 22 m/s, dead-centered
    for k in range(5):
        tk = 1.0 + 0.05 * k
        pk = p_s + v_s * (0.05 * k)
        tk_tgt = CarState(t_s=tk, p_enu=np.array([-14.0 * (0.05 * k), 0.0, 100.0]), v_enu=np.array([-14.0, 0.0, 0.0]), psi_rad=math.pi)
        st_s.add(tk, pk, v_s, q_west)
        det_c = dict(t=tk, state="TRACK", bbox=[W / 2 - 20, H / 2 - 12, W / 2 + 20, H / 2 + 12], width=W, height=H, conf=0.9)
        plan_s = lp_s.plan(BehaviorContext(tk, 0.0, DroneState(tk, pk, v_s, math.pi), None, tk_tgt, prm, None, (det_c,), st_s))
    assert lp_s.mode == "pn_track" and lp_s.stability >= 0.85
    # Must NOT brake axially when stabilized and closing cleanly
    assert float(np.dot(plan_s.a_enu[0], lp_s.u_last)) >= -0.2

    # --- 3. Far tiny-bbox dropout with noisy lnh_rate must NOT trigger BLIND_COAST, and giant 1-frame FP must NOT LOCK ---
    lp_g = make_last_phase_dnb()
    st_g = StateHistory()
    p_g = np.array([95.0, 0.0, 100.0])
    v_g = np.array([-26.0, 0.0, 0.0])
    tgt_g = CarState(t_s=1.0, p_enu=np.array([0.0, 0.0, 100.0]), v_enu=np.array([-14.0, 0.0, 0.0]), psi_rad=math.pi)
    st_g.add(1.0, p_g, v_g, q_west)
    st_g.add(1.05, p_g + v_g * 0.05, v_g, q_west)
    st_g.add(1.10, p_g + v_g * 0.10, v_g, q_west)
    st_g.add(1.25, p_g + v_g * 0.25, v_g, q_west)
    # Two tiny bboxes (w ~ 1.6%) with noisy height jump (6 px -> 10 px -> huge lnh_rate, optical t_go < 0.2 s)
    d_tiny1 = dict(t=1.0, state="TRACK", bbox=[710.0, 537.0, 733.0, 543.0], width=W, height=H, conf=0.6)
    d_tiny2 = dict(t=1.05, state="TRACK", bbox=[710.0, 535.0, 733.0, 545.0], width=W, height=H, conf=0.6)
    lp_g.plan(BehaviorContext(1.0, 0.0, DroneState(1.0, p_g, v_g, math.pi), None, tgt_g, prm, None, (d_tiny1,), st_g))
    lp_g.plan(BehaviorContext(1.05, 0.0, DroneState(1.05, p_g + v_g * 0.05, v_g, math.pi), None, tgt_g, prm, None, (d_tiny2,), st_g))
    # Single-frame giant FP glitch (w = 68%, h = 55%) right after tiny 1.6% bbox -> MUST be rejected (no LOCKED_COAST)
    d_glitch = dict(t=1.10, state="TRACK", bbox=[200.0, 200.0, 1180.0, 794.0], width=W, height=H, conf=0.5)
    lp_g.plan(BehaviorContext(1.10, 0.0, DroneState(1.10, p_g + v_g * 0.10, v_g, math.pi), None, tgt_g, prm, None, (d_glitch,), st_g))
    assert lp_g.mode == "pn_track"
    # Brief dropout (0.20 s > lost_after_s) while bbox was tiny (1.6%) -> MUST stay in pn_track, NEVER blind_coast
    lp_g.plan(BehaviorContext(1.25, 0.0, DroneState(1.25, p_g + v_g * 0.25, v_g, math.pi), None, tgt_g, prm, None, (), st_g))
    assert lp_g.mode == "pn_track"
