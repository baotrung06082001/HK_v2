"""Comprehensive unit, pipeline, GUI-session, and closed-loop FC physics tests for Direct Intcptv_1."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from core.behavior import R_to_quat_xyzw, StateHistory
from core.camera_mount import camera_axes_R, mount_kw
from core.direct_intercept import (
    MODE_HIT,
    MODE_PN_INTERCEPT,
    MODE_PRE_DETECT,
    MODE_RECOVERY,
    MODE_TERMINAL_COAST,
    DirectInterceptConfig,
    DirectInterceptV1,
    segment_cpa,
)
from core.ekf import TrackerConfig
from core.geo import GeoFrame
from core.mission import PHASE_GO, PHASE_HOVER
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner import STATUS_OK, SocpPlanner, camera_margins, constraint_report
from core.planner_api import (
    APPROACH_BEHIND,
    APPROACH_DIRECT,
    APPROACH_DIRECT_INTCPTV_1,
    PHASE_APPROACH,
    PHASE_FOLLOW,
    CarState,
    DroneState,
    PlannerParams,
)
from core.predictor import ENUPrediction
from core.visual import focal_px
from gui.params import GuiSettings
from gui.session import Session
from sim.follow_film_sim import R_from_acc_yaw, gz_prm

ROOT = Path(__file__).resolve().parents[1]
FRAME = GeoFrame.from_json(ROOT / "configs" / "origin.json")


def _head_on_ksisr(c0: float = 800.0, t0: float = 10.0, u_car: float = 100.0, v_car: float = 14.0):
    n = 120
    ts = t0 + 0.5 * np.arange(1, n + 1)
    p = np.stack([c0 - v_car * (ts - t0), np.zeros(n), np.full(n, u_car)], axis=1)
    pred = ENUPrediction(
        t_ref_s=t0,
        t_s=ts,
        p_enu=p,
        v_enu=np.tile([-v_car, 0.0, 0.0], (n, 1)),
        sigma_p_enu=np.ones((n, 3)),
        sigma_v_enu=0.3 * np.ones((n, 3)),
        cov_pv_en=np.tile(np.diag([1.0, 1.0, 0.1, 0.1]), (n, 1, 1)),
        psi_rad=np.full(n, math.pi),
        model="cv",
    )
    car0 = CarState(t0, np.array([c0, 0.0, u_car]), np.array([-v_car, 0.0, 0.0]), math.pi)
    prm = gz_prm(tau_link_s=0.0, tau_dyn_s=0.0, u_min_m=3.0)
    drone = DroneState(t0, np.array([5.0, 5.0, 5.0]), np.zeros(3), 0.0)
    return drone, pred, car0, prm


# =============================================================================
# 1. API & Geometry Utilities
# =============================================================================

def test_planner_params_approach_mode_and_validation():
    p0 = PlannerParams()
    assert p0.effective_approach_mode == APPROACH_DIRECT
    pb_legacy = replace(p0, approach_from_behind=True)
    assert pb_legacy.effective_approach_mode == APPROACH_BEHIND
    p_di = replace(p0, approach_mode=APPROACH_DIRECT_INTCPTV_1)
    assert p_di.effective_approach_mode == APPROACH_DIRECT_INTCPTV_1

    with pytest.raises(ValueError):
        PlannerParams(approach_mode="invalid_mode")
    with pytest.raises(ValueError):
        PlannerParams(direct_miss_lost_s=0.01)
    with pytest.raises(ValueError):
        PlannerParams(direct_n_pn=1.2)


def test_segment_cpa_captures_mid_step_collision():
    # Head-on pass in 0.05 s: drone moves [0 -> +2.0, 0.12, 0], target moves [+1.5 -> +0.8, 0, 0]
    d_min, frac = segment_cpa(
        np.array([0.0, 0.12, 100.0]),
        np.array([2.0, 0.12, 100.0]),
        np.array([1.5, 0.0, 100.0]),
        np.array([0.8, 0.0, 100.0]),
    )
    assert d_min == pytest.approx(0.12, abs=1e-6)
    assert 0.50 < frac < 0.60


# =============================================================================
# 2. SOCP Direct Collision Stage 1 + Miss Recovery Arc Stage 2
# =============================================================================

def test_socp_direct_intcptv_1_is_strictly_faster_and_hits_without_pre_braking():
    drone, pred, car0, base_prm = _head_on_ksisr(c0=800.0)
    pl = SocpPlanner()

    plan_direct = pl.plan(drone, pred, car0, replace(base_prm, approach_mode=APPROACH_DIRECT))
    plan_behind = pl.plan(drone, pred, car0, replace(base_prm, approach_mode=APPROACH_BEHIND))
    plan_di = pl.plan(drone, pred, car0, replace(base_prm, approach_mode=APPROACH_DIRECT_INTCPTV_1))

    assert plan_direct.info["status"] == STATUS_OK
    assert plan_behind.info["status"] == STATUS_OK
    assert plan_di.info["status"] == STATUS_OK
    assert plan_di.info["approach_mode"] == APPROACH_DIRECT_INTCPTV_1

    tc_di = plan_di.info["T_c_s"]
    tc_direct = plan_direct.info["T_c_s"]
    tc_behind = plan_behind.info["T_c_s"]

    # Direct Intcptv_1 reaches the target significantly earlier than Direct min-time and From behind
    assert tc_di < tc_direct - 2.0, (tc_di, tc_direct)
    assert tc_di < tc_behind - 5.0, (tc_di, tc_behind)

    # At t0 + tc_di, drone hits the exact target position C(t0 + tc_di) with high forward speed (no reversal!)
    t_hit = drone.t_s + tc_di
    p_hit, v_hit, _ = plan_di.at(t_hit)
    c_hit = np.array([800.0 - 14.0 * tc_di, 0.0, 100.0])
    assert np.linalg.norm(p_hit - c_hit) < 0.25
    assert v_hit[0] > 35.0                      # flying forward (+E) into oncoming (-E) target at ~50+ m/s closing speed!
    assert plan_direct.at(drone.t_s + tc_direct)[1][0] < -10.0  # whereas Direct min-time already braked & reversed to -14 m/s

    # Dynamic limits respected (except intentional zero-distance collision with target)
    car_traj = np.column_stack([800.0 - 14.0 * (plan_di.t_s - drone.t_s), np.zeros_like(plan_di.t_s), np.full_like(plan_di.t_s, 100.0)])
    rep = constraint_report(plan_di, base_prm, car_traj)
    assert rep["v_h_viol"] < 1e-4 and rep["a_h_viol"] < 1e-4
    assert rep["vz_viol"] < 1e-4 and rep["tilt_viol_deg"] < 0.8 and rep["thrust_viol_mps2"] < 0.5
    assert rep["min_dist_m"] < 0.5              # intentionally pierces safety sphere to collide

    # Camera FOV alignment over the ~200 m pre-impact detection window [tc_di - 3.0, tc_di - 0.3]
    trel = plan_di.t_s - drone.t_s
    det_win = (trel >= max(1.0, tc_di - 3.0)) & (trel <= tc_di - 0.3)
    margins = camera_margins(plan_di.p_enu[det_win], plan_di.v_enu[det_win], plan_di.a_enu[det_win],
                             plan_di.yaw_rad[det_win], car_traj[det_win], base_prm)
    assert np.all(margins > 0.0), margins.min()

    # Stage 2 Miss Recovery Arc after tc_di: C² smooth transition that turns toward target's -E flight direction
    post_mask = plan_di.phase == PHASE_FOLLOW
    assert np.any(post_mask) and np.any(plan_di.phase == PHASE_APPROACH)
    assert plan_di.v_enu[-1, 0] < 5.0           # turned / decelerated from +40 m/s toward target's -14 m/s direction


def test_socp_direct_intcptv_1_works_with_default_nonzero_min_clear():
    """Default PlannerParams has min_clear_over_car_m = 4.0 m; Direct Intcptv_1 must ignore it so P[K] == C(T_c) is feasible."""
    drone, pred, car0, _ = _head_on_ksisr(c0=220.0, u_car=30.0, v_car=10.0)
    prm = PlannerParams(
        approach_mode=APPROACH_DIRECT_INTCPTV_1,
        v_max_mps=25.0,
        a_max_mps2=6.0,
        min_clear_over_car_m=4.0,
        safe_dist_m=8.0,
        tau_link_s=0.0,
        tau_dyn_s=0.0,
    )
    plan = SocpPlanner().plan(drone, pred, car0, prm)
    assert plan.info["status"] == STATUS_OK
    tc = plan.info["T_c_s"]
    p_hit, _, _ = plan.at(drone.t_s + tc)
    c_hit = np.array([220.0 - 10.0 * tc, 0.0, 30.0])
    assert np.linalg.norm(p_hit - c_hit) < 0.25


# =============================================================================
# 3. DirectInterceptV1 Closed-Loop State Machine & Realistic FC Simulation
# =============================================================================

def _project_noisy_bbox(
    cam_p: np.ndarray,
    R_body: np.ndarray,
    tgt_p: np.ndarray,
    prm: PlannerParams,
    size_w_m: float = 0.60,
    size_h_m: float = 0.30,
    W: int = 1440,
    H: int = 1080,
    rng: Optional[np.random.Generator] = None,
    sigma_px: float = 0.0,
):
    xc, yc, zc = camera_axes_R(R_body, prm.cam_tilt_deg, **mount_kw(prm))
    r = tgt_p - cam_p
    x = float(r @ xc)
    if x <= 0.25:
        return None
    fx, fy = focal_px(W, H, prm.fov_h_deg, prm.fov_v_deg)
    u = 0.5 * W - fx * float(r @ yc) / x
    v = 0.5 * H - fy * float(r @ zc) / x
    if not (0.0 <= u <= W - 1 and 0.0 <= v <= H - 1):
        return None
    hw, hh = 0.5 * size_w_m * fx / x, 0.5 * size_h_m * fy / x
    if max(2.0 * hw, 2.0 * hh) < 4.3:
        return None
    bb = [u - hw, v - hh, u + hw, v + hh]
    if rng is not None and sigma_px > 0.0:
        bb = [b + sigma_px * float(rng.standard_normal()) for b in bb]
    bb = [
        float(np.clip(bb[0], 0.0, W - 1.0)),
        float(np.clip(bb[1], 0.0, H - 1.0)),
        float(np.clip(bb[2], 0.0, W - 1.0)),
        float(np.clip(bb[3], 0.0, H - 1.0)),
    ]
    if bb[2] <= bb[0] + 0.5 or bb[3] <= bb[1] + 0.5:
        return None
    return bb


def _run_fc_direct_sim(
    *,
    true_tgt_fn: Callable[[float], tuple],
    pred_p0: np.ndarray,
    pred_v0: np.ndarray,
    drone_p0: np.ndarray = np.array([5.0, 5.0, 5.0]),
    T_max: float = 40.0,
    dt: float = 0.01,
    fps: float = 30.0,
    det_lat: float = 0.03,
    state_lat: float = 0.04,
    tau_att: float = 0.10,
    sigma_px: float = 0.6,
    p_lose: float = 0.02,
    yaw_fc_bias_deg: float = 0.0,
    force_blind: Optional[Callable[[float, float], bool]] = None,
    hit_radius_m: float = 0.65,
    seed: int = 7,
):
    """Closed-loop simulation with ArduCopter-like attitude/position controller, aerodynamic drag,
    state/detector latency, noisy pixel boxes, and open-loop frozen EKF prediction mismatch."""
    rng = np.random.default_rng(seed)
    prm = gz_prm(
        approach_mode=APPROACH_DIRECT_INTCPTV_1,
        tau_link_s=0.04,
        tau_dyn_s=0.0,
        u_min_m=3.0,
        direct_miss_lost_s=0.40,
        direct_n_pn=3.8,
    )
    n_pred = 160
    ts_pred = 0.5 * np.arange(1, n_pred + 1)
    p_pred = pred_p0[None, :] + ts_pred[:, None] * pred_v0[None, :]
    pred = ENUPrediction(
        t_ref_s=0.0,
        t_s=ts_pred,
        p_enu=p_pred,
        v_enu=np.tile(pred_v0, (n_pred, 1)),
        sigma_p_enu=np.column_stack([1.0 + 0.25 * ts_pred, 1.0 + 0.25 * ts_pred, np.ones(n_pred)]),
        sigma_v_enu=0.4 * np.ones((n_pred, 3)),
        cov_pv_en=np.tile(np.diag([2.0, 2.0, 0.2, 0.2]), (n_pred, 1, 1)),
        psi_rad=np.full(n_pred, math.atan2(pred_v0[1], pred_v0[0])),
        model="cv",
    )
    car0 = CarState(0.0, pred_p0.copy(), pred_v0.copy(), math.atan2(pred_v0[1], pred_v0[0]))

    planner = SocpPlanner()
    planner.warmup(prm)
    pipe = ChasePipeline(
        FRAME,
        TrackerConfig(model="cv"),
        prm,
        planner=planner,
        cfg=PipelineConfig(plan_period_s=1.0 / 1.5, closed_loop=False, lock_approach=True),
        clock="SIM",
    )
    from core.mission import FrozenTarget
    pipe.pred = pred
    pipe.frozen = FrozenTarget(pred, car0, 0.0)
    pipe.phase = PHASE_GO
    pipe.t_go = 0.0
    pipe.direct_icpt.start(0.0)

    cam_offset = np.array(pipe.direct_icpt.cfg.cam_offset_body_m, dtype=np.float64)
    p = drone_p0.astype(np.float64).copy()
    v = np.zeros(3, dtype=np.float64)
    yaw = math.atan2(pred_p0[1] - p[1], pred_p0[0] - p[0])
    a_act = np.zeros(3, dtype=np.float64)
    integ = np.zeros(3, dtype=np.float64)
    drag = lambda vel: prm.drag_per_m * np.linalg.norm(vel) * vel + prm.drag_lin_per_s * vel  # noqa: E731

    t = 0.0
    next_state, next_img, next_tick = 0.0, 0.0, 0.0
    pend_state: deque = deque()
    pend_det: deque = deque()
    poses_hist: deque = deque(maxlen=80)
    latest_meas_drone = DroneState(0.0, p.copy(), v.copy(), yaw)
    pipe.add_drone_state(0.0, p.copy(), v.copy(), R_to_quat_xyzw(R_from_acc_yaw(a_act, yaw)))
    pipe.step(0.0, latest_meas_drone)

    d_min = math.inf
    t_hit = None
    modes_seen = set()

    while t < T_max:
        tp0, tv0 = true_tgt_fn(t)
        R = R_from_acc_yaw(a_act, yaw)

        if t >= next_state - 1e-9:
            next_state += 0.05
            q = R_to_quat_xyzw(R)
            pend_state.append((t + state_lat, (t, p.copy(), v.copy(), q, yaw)))

        while pend_state and pend_state[0][0] <= t + 1e-9:
            ts_s, ps, vs, qs, ys = pend_state.popleft()[1]
            pipe.add_drone_state(ts_s, ps, vs, qs)
            poses_hist.append((ts_s, ps.copy(), R_from_acc_yaw(np.zeros(3), ys)))
            latest_meas_drone = DroneState(t, ps, vs, ys)

        if t >= next_img - 1e-9:
            next_img += 1.0 / fps
            r_true = float(np.linalg.norm(tp0 - p))
            blind = (force_blind is not None and force_blind(t, r_true)) or (rng.random() < p_lose)
            cam_p = p + R @ cam_offset
            bb = None if blind else _project_noisy_bbox(cam_p, R, tp0, prm, rng=rng, sigma_px=sigma_px)
            d_msg = dict(
                t=t,
                state="TRACK" if bb is not None else "LOST",
                bbox=bb,
                width=1440,
                height=1080,
                conf=0.9 if bb is not None else None,
            )
            pend_det.append((t + det_lat, d_msg, (p.copy(), R.copy())))

        got_fast = False
        while pend_det and pend_det[0][0] <= t + 1e-9:
            _, d_msg, cam_pose = pend_det.popleft()
            pipe.add_detection(d_msg, cam_pose)
            if pipe.fast_replan:
                got_fast = True

        if got_fast or t >= next_tick - 1e-9:
            if t >= next_tick - 1e-9:
                next_tick += 0.05
            pipe.step(t, replace(latest_meas_drone, t_s=t))
            modes_seen.add(pipe.direct_icpt.mode)

        pl = pipe.plan
        if pl is not None:
            pr_, vr_, yr_ = pl.at(t)
            ar_ = pl.acc_at(t)
            vsp = vr_ + 1.2 * (pr_ - p)
            ev = vsp - v
            integ = np.clip(integ + ev * dt, -25.0, 25.0)
            a_cmd = ar_ + 2.4 * ev + 0.8 * integ
            dyaw = float(((yr_ + math.radians(yaw_fc_bias_deg) - yaw + math.pi) % (2.0 * math.pi)) - math.pi)
            yr_lim = math.radians(prm.yaw_rate_max_dps)
            yr = float(np.clip(dyaw / 0.18, -yr_lim, yr_lim))
            yaw = yaw + yr * dt
        else:
            a_cmd = drag(v)

        a_act = a_act + (a_cmd - a_act) * (dt / tau_att)
        acc = a_act - drag(v)
        p_next = p + v * dt + 0.5 * acc * dt * dt
        v_next = v + acc * dt

        t_next = round(t + dt, 9)
        tp1, _ = true_tgt_fn(t_next)
        d_step, frac = segment_cpa(p, p_next, tp0, tp1)
        if d_step < d_min:
            d_min = d_step
        p, v, t = p_next, v_next, t_next
        if d_step <= hit_radius_m:
            t_hit = (t - dt) + frac * dt
            pipe.on_impact(t_hit, DroneState(t_hit, p.copy(), v.copy(), yaw))
            modes_seen.add(pipe.direct_icpt.mode)
            break

    return dict(t_hit=t_hit, d_min=d_min, modes=modes_seen, pipe=pipe)


def test_direct_intercept_rejects_single_spurious_box_and_confirms_real_track():
    di = DirectInterceptV1()
    di.start(0.0)
    prm = gz_prm()
    sh = StateHistory()
    for k in range(10):
        sh.add(0.05 * k, [0.0, 0.0, 100.0], [30.0, 0.0, 0.0], (0.0, 0.0, 0.0, 1.0))

    drone = DroneState(0.2, np.array([0.0, 0.0, 100.0]), np.array([30.0, 0.0, 0.0]), 0.0)
    car = CarState(0.2, np.array([150.0, 0.0, 100.0]), np.array([-14.0, 0.0, 0.0]), math.pi)

    # Sub-pixel speck (< 4.2 px): rejected
    di.add_detection(dict(t=0.05, state="TRACK", bbox=[719.0, 539.0, 721.0, 541.0], width=1440, height=1080))
    assert not di.ingest_detections(0.05, drone, None, car, prm, sh)
    assert di.mode == MODE_PRE_DETECT

    # Single valid frame followed by wild jump: rejected
    di.add_detection(dict(t=0.10, state="TRACK", bbox=[716.0, 536.0, 724.0, 544.0], width=1440, height=1080))
    di.add_detection(dict(t=0.15, state="TRACK", bbox=[200.0, 536.0, 210.0, 544.0], width=1440, height=1080))
    assert not di.ingest_detections(0.15, drone, None, car, prm, sh)
    assert di.mode == MODE_PRE_DETECT

    # Three consistent frames (~150 m): confirms -> MODE_PN_INTERCEPT
    for k, t_f in enumerate((0.20, 0.25, 0.30)):
        di.add_detection(dict(t=t_f, state="TRACK", bbox=[716.0, 536.0, 724.0 + k, 544.0], width=1440, height=1080))
    assert di.ingest_detections(0.30, drone, None, car, prm, sh)
    assert di.mode == MODE_PN_INTERCEPT and di.n_confirms == 1


def test_fc_closed_loop_head_on_with_large_ekf_drift_hits_first_pass():
    """Open-loop EKF prediction is off by 14 m laterally, 6 m vertically, and 2.5 m/s in target speed;
    once within ~200 m, Direct Intcptv_1 confirms bbox and 3D PN steers directly into physical collision."""
    res = _run_fc_direct_sim(
        true_tgt_fn=lambda t: (
            np.array([750.0 - 16.5 * t, 14.0 - 0.8 * t, 106.0]),
            np.array([-16.5, -0.8, 0.0]),
        ),
        pred_p0=np.array([750.0, 0.0, 100.0]),
        pred_v0=np.array([-14.0, 0.0, 0.0]),
        T_max=28.0,
    )
    assert res["t_hit"] is not None and res["t_hit"] < 16.5, res
    assert res["d_min"] <= 0.65
    assert MODE_PN_INTERCEPT in res["modes"] and MODE_HIT in res["modes"]
    assert res["pipe"].direct_icpt.n_misses == 0


def test_fc_closed_loop_mid_range_dropout_recovers_and_hits():
    """Camera loses bbox for > direct_miss_lost_s at mid-range (80..135 m):
    Direct Intcptv_1 declares MISS -> hands off to Direct min-time (brake & turn) -> LAST_PHASE -> hits."""
    res = _run_fc_direct_sim(
        true_tgt_fn=lambda t: (
            np.array([700.0 - 14.0 * t, 6.0, 100.0]),
            np.array([-14.0, 0.0, 0.0]),
        ),
        pred_p0=np.array([700.0, 0.0, 100.0]),
        pred_v0=np.array([-14.0, 0.0, 0.0]),
        force_blind=lambda _t, r: 80.0 <= r <= 135.0,
        T_max=35.0,
    )
    di = res["pipe"].direct_icpt
    assert di.n_misses >= 1
    assert MODE_RECOVERY in res["modes"]
    assert res["pipe"].behavior.active == "last_phase"
    assert res["t_hit"] is not None and res["d_min"] <= 0.65, res


def test_fc_closed_loop_forced_flyby_miss_executes_recovery_arc_and_reengages_to_hit():
    """Force a first-pass miss (camera blinded below 70 m until t=14.5 s while target is offset laterally):
    drone flies past CPA without hitting, detects miss, brakes & turns via Direct min-time,
    arrives at the follow point, automatically switches to LAST_PHASE, and hits."""
    res = _run_fc_direct_sim(
        true_tgt_fn=lambda t: (
            np.array([600.0 - 14.0 * t, 6.0, 100.0]),
            np.array([-14.0, 0.0, 0.0]),
        ),
        pred_p0=np.array([600.0, 0.0, 100.0]),
        pred_v0=np.array([-14.0, 0.0, 0.0]),
        force_blind=lambda t, r: (t < 14.5 and r < 70.0),
        T_max=40.0,
    )
    di = res["pipe"].direct_icpt
    assert di.n_misses >= 1
    assert MODE_RECOVERY in res["modes"]
    assert any("Direct min-time" in n and "LAST_PHASE" in n for n in res["pipe"].notes)
    assert res["pipe"].behavior.active == "last_phase"
    assert res["t_hit"] is not None and res["d_min"] <= 0.65, res


# =============================================================================
# 4. Internal GUI Session End-to-End Comparison
# =============================================================================

def test_gui_session_direct_intcptv_1_minimizes_total_collision_time():
    """End-to-end Session run on straight_long: Direct Intcptv_1 achieves physical collision dramatically sooner
    than Direct min-time + LAST_PHASE (and From behind + LAST_PHASE)."""
    def run_mode(approach_mode: str) -> tuple:
        st = GuiSettings.default(ROOT)
        s = Session(ROOT, settings=st)
        try:
            s.apply_planner_preset("ksisr")
            s.set_param("stop_at_arrival", False)
            s.set_param("after_approach", "last_phase")
            s.set_param("planner.approach_mode", approach_mode)
            s.load_scenario(s.list_scenarios()["straight_long"], seed=1)
            s.apply_pending()
            while s.t_now < 8.0 - 1e-9:
                s.advance(0.2)
            s.lets_go()
            t_go = s.t_now
            t_hit = math.nan
            while s.t_now < t_go + 60.0 and not s.finished and s.phase != PHASE_HOVER:
                s.advance(0.1)
                if math.isfinite(s.d_true_min) and s.d_true_min <= 0.65 and math.isnan(t_hit):
                    t_hit = s.t_now - t_go
                    break
            if math.isnan(t_hit) and math.isfinite(s.t_arrive_true) and s.d_true_min <= 0.65:
                t_hit = s.t_arrive_true
            return t_hit, s.d_true_min
        finally:
            s.close()

    t_di, d_di = run_mode(APPROACH_DIRECT_INTCPTV_1)
    t_direct, d_direct = run_mode(APPROACH_DIRECT)
    t_behind, d_behind = run_mode(APPROACH_BEHIND)

    assert math.isfinite(t_di) and d_di <= 0.65, (t_di, d_di)
    assert math.isfinite(t_direct) and t_di < t_direct - 4.0, (t_di, t_direct)
    assert math.isfinite(t_behind) and t_di < t_behind - 7.0, (t_di, t_behind)


def test_fc_closed_loop_oblique_crossing_with_yaw_bias_and_close_blind_dropout():
    """Oblique crossing engagement (matching the PDF top diagram geometry) with -3 deg static FC yaw bias
    and complete detector blackout below 6.5 m (BLIND_COAST): 3D PN leads on the collision cone and hits."""
    res = _run_fc_direct_sim(
        true_tgt_fn=lambda t: (
            np.array([-260.0 + 15.0 * t, 280.0 - 2.0 * t, 95.0]),
            np.array([15.0, -2.0, 0.0]),
        ),
        pred_p0=np.array([-260.0, 290.0, 100.0]),
        pred_v0=np.array([14.0, 0.0, 0.0]),
        drone_p0=np.array([120.0, 5.0, 10.0]),
        yaw_fc_bias_deg=-3.0,
        force_blind=lambda _t, r: r < 6.5,
        T_max=25.0,
    )
    assert res["t_hit"] is not None and res["t_hit"] < 14.0, res
    assert res["d_min"] <= 0.65
    assert MODE_TERMINAL_COAST in res["modes"] or MODE_HIT in res["modes"]


@pytest.mark.parametrize("scn_name", ["air_approach_glide", "air_glide_speed_change", "air_intercept_final"])
def test_gui_session_direct_intcptv_1_hits_maneuvering_aerial_scenarios_open_loop(scn_name: str):
    """Open-loop frozen EKF on maneuvering 3D aerial scenarios (gliding descent, speed changes, final turn):
    Direct Intcptv_1 locks visually at ~200 m and guides via 3D PN to physical collision."""
    st = GuiSettings.default(ROOT)
    s = Session(ROOT, settings=st)
    try:
        s.apply_planner_preset("ksisr")
        s.set_param("stop_at_arrival", False)
        s.set_param("planner.approach_mode", APPROACH_DIRECT_INTCPTV_1)
        s.load_scenario(s.list_scenarios()[scn_name], seed=1)
        s.apply_pending()
        while s.t_now < 8.0 - 1e-9:
            s.advance(0.2)
        s.lets_go()
        t_go = s.t_now
        while s.t_now < t_go + 60.0 and not s.finished and s.phase != PHASE_HOVER:
            s.advance(0.1)
        assert s.d_true_min <= 0.65, (scn_name, s.d_true_min, s.messages[-5:])
        assert math.isfinite(s.t_arrive_true) and s.t_arrive_true < 40.0
    finally:
        s.close()


def test_direct_intcptv_1_works_with_iris_preset_and_gazebo_launch(tmp_path: Path):
    """Verify slower Iris dynamics preset and Gazebo ROS 2 launch argument generation."""
    from gui.gazebo_launch import GazeboOptions, build_launch

    st = GuiSettings.default(ROOT)
    s = Session(ROOT, settings=st)
    try:
        s.apply_planner_preset("iris")
        s.set_param("stop_at_arrival", False)
        s.set_param("planner.approach_mode", APPROACH_DIRECT_INTCPTV_1)
        s.set_param("planner.direct_miss_lost_s", 0.55)
        s.set_param("planner.direct_n_pn", 3.9)
        scn_path = s.list_scenarios()["straight_long"]
        s.load_scenario(scn_path, seed=1)
        s.set_target(e_m=450.0, n_m=0.0, u_m=40.0, psi_deg=180.0, v_max_mps=10.0)
        s.apply_pending()

        lp = build_launch(
            ROOT,
            s.settings,
            s.frame,
            scn_path,
            1,
            s.link_cfg_path,
            s.target_start_enu(),
            GazeboOptions(vehicle="iris", log_dir=tmp_path / "gz_log"),
        )
        joined = " ".join(lp.argv)
        assert "planner.approach_mode:=direct_intcptv_1" in joined
        assert "planner.direct_miss_lost_s:=0.55" in joined
        assert "planner.direct_n_pn:=3.9" in joined

        while s.t_now < 8.0 - 1e-9:
            s.advance(0.2)
        s.lets_go()
        t_go = s.t_now
        while s.t_now < t_go + 45.0 and not s.finished and s.phase != PHASE_HOVER:
            s.advance(0.1)
        assert s.d_true_min <= 0.65, (s.d_true_min, s.messages[-5:])
    finally:
        s.close()


def test_noisy_far_range_bbox_jump_does_not_trigger_terminal_coast():
    """Regression test for live Gazebo Pass 2: a sudden YOLO box jump (5 px -> 14 px) at ~93 m
    must NOT spike log-angular-size rate or falsely enter MODE_TERMINAL_COAST."""
    di = DirectInterceptV1()
    di.start(0.0)
    prm = gz_prm()
    sh = StateHistory()
    for k in range(12):
        sh.add(0.05 * k, [0.0, 0.0, 100.0], [35.0, 0.0, 0.0], (0.0, 0.0, 0.0, 1.0))

    drone = DroneState(0.20, np.array([0.0, 0.0, 100.0]), np.array([35.0, 0.0, 0.0]), 0.0)
    car = CarState(0.20, np.array([93.0, 0.0, 100.0]), np.array([-16.0, 0.0, 0.0]), math.pi)

    # Confirm 3 frames with 5 px bbox at 93 m
    for t_f in (0.05, 0.10, 0.15):
        di.add_detection(dict(t=t_f, state="TRACK", bbox=[717.5, 537.5, 722.5, 542.5], width=1440, height=1080))
    assert di.ingest_detections(0.15, drone, None, car, prm, sh)
    assert di.mode == MODE_PN_INTERCEPT

    # Inject sudden 2.8x bbox size jump (5 px -> 14 px) on next frame at 90 m
    di.add_detection(dict(t=0.20, state="TRACK", bbox=[713.0, 533.0, 727.0, 547.0], width=1440, height=1080))
    pl, switched = di.plan(0.20, drone, drone, None, car, prm, sh, None, lambda d, p: None)
    assert di.mode == MODE_PN_INTERCEPT, f"False coast at 93 m: mode={di.mode}, notes={di.pop_notes()}"
    assert not switched
    assert di.kf.x_s[1] <= 5.0 + 1e-6
    assert pl.planner == "direct_intcptv_1_pn"


def test_stage1_climbs_to_target_altitude_before_200m_detection_window():
    """Stage 1 Direct Intcptv_1 should climb to target altitude before the ~200 m visual detection window
    so 3D PN enters level (minimal altitude deficit / vertical velocity) without slowing down T_c."""
    drone, pred, car, prm = _head_on_ksisr(c0=1000.0, t0=0.0, u_car=100.0, v_car=16.0)
    prm = replace(prm, approach_mode=APPROACH_DIRECT_INTCPTV_1)
    plan = SocpPlanner().plan(drone, pred, car, prm)

    tc = float(plan.info["T_c_s"])
    assert tc < 20.5, f"Stage 1 climb slowed T_c unexpectedly: {tc:.2f} s"
    # Evaluate ~3.5 s before Tc (slant range ~185-200 m, right where YOLO confirms target)
    t_det = max(0.0, tc - 3.5)
    p_det, v_det, _ = plan.at(t_det)
    assert abs(float(p_det[2]) - 100.0) <= 5.0, f"Still climbing at 200 m window: pU={p_det[2]:.2f} m"
    assert abs(float(v_det[2])) <= 3.0, f"Vertical speed still high at 200 m window: vU={v_det[2]:.2f} m/s"


