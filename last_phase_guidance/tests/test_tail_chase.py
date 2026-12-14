from dataclasses import replace

import numpy as np
import pytest

from core.behavior import BEHAVIOR_LAST_PHASE, BehaviorRunner, R_to_quat_xyzw
from core.planner_api import DroneState, PlannerParams
from last_phase_guidance.tail_chase import MODE_FALLBACK, MODE_GUIDANCE, TailChaseConfig, TailChaseLastPhase
from sim.ideal_bbox import ideal_detection

DT = 0.05


def _prm():
    return replace(PlannerParams(), cam_tilt_deg=0.0)


def _R_yaw(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _run(target_fn, steps, see=lambda k: True, cfg=None, p0=(0.0, 0.0, 20.0), v0=(5.0, 0.0, 0.0), prm=None):
    """Ideal closed-loop simulation: one frame per step; drone follows row 1 of the plan exactly."""
    prm = _prm() if prm is None else prm
    r = BehaviorRunner(BEHAVIOR_LAST_PHASE, last_phase_factory=lambda: TailChaseLastPhase(cfg))
    p, v, yaw, t = np.array(p0, float), np.array(v0, float), 0.0, 0.0
    r.begin(t)
    log = []
    for k in range(steps):
        R = _R_yaw(yaw)
        r.add_state(t, p, v, R_to_quat_xyzw(R))
        tgt = target_fn(t)
        d = ideal_detection(t, p, R, tgt, prm, 0.6)
        if not see(k):
            d.update(state="LOST", bbox=None, track_id=None)
        r.add_detection(d)
        c = r.context(t, DroneState(t_s=t, p_enu=p, v_enu=v, yaw_rad=yaw), None, None, prm, None)
        if r.check_done(c):
            log.append(dict(t=t, dist=np.linalg.norm(tgt - p), done=True, mode=r.last_phase.mode))
            break
        plan = r.plan(c, lambda: None)
        assert plan is not None and plan.planner == "last_phase"
        log.append(dict(t=t, dist=float(np.linalg.norm(tgt - p)), mode=r.last_phase.mode, plan=plan, done=False))
        p, v, yaw, t = plan.p_enu[1].copy(), plan.v_enu[1].copy(), float(plan.yaw_rad[1]), float(plan.t_s[1])
    return r, log


def test_plan_respects_drone_limits_and_turns_to_guidance():
    prm = _prm()
    r, log = _run(lambda t: np.array([60.0 + 3.0 * t, 10.0, 20.0]), 60)
    assert any(e["mode"] == MODE_GUIDANCE for e in log)
    for e in log:
        pl = e["plan"]
        assert np.all(np.hypot(pl.v_enu[:, 0], pl.v_enu[:, 1]) <= prm.v_max_mps + 1e-6)
        assert np.all(np.hypot(pl.a_enu[:, 0], pl.a_enu[:, 1]) <= prm.a_max_mps2 + 1e-6)
        assert np.all(pl.v_enu[:, 2] <= prm.vz_up_max_mps + 1e-6) and np.all(pl.v_enu[:, 2] >= -prm.vz_dn_max_mps - 1e-6)
        assert np.all(np.diff(pl.t_s) > 0)


def test_closed_loop_ideal_closes_on_slow_target_without_d_min():
    r, log = _run(lambda t: np.array([60.0 + 3.0 * t, 10.0, 20.0]), 400)
    dmin = min(e["dist"] for e in log)
    assert dmin < 2.0, dmin               # Closes directly without a d_min floor


def test_bbox_loss_goes_fallback_then_done_after_lost_timeout():
    cfg = TailChaseConfig(lost_timeout_s=1.0)
    r, log = _run(lambda t: np.array([60.0, 5.0, 20.0]), 200, see=lambda k: k < 20, cfg=cfg)
    assert log[-1]["done"] and "target lost" in r.last_phase.done_reason
    assert any(e["mode"] == MODE_FALLBACK for e in log[21:-1])
    assert log[-1]["t"] == pytest.approx(19 * DT + 1.0, abs=2 * DT)


def test_never_seen_ends_after_acquire_timeout():
    cfg = TailChaseConfig(acquire_timeout_s=1.0)
    r, log = _run(lambda t: np.array([-60.0, 0.0, 20.0]), 100, cfg=cfg)   # Target behind drone: never enters FOV
    assert log[-1]["done"] and "never seen" in r.last_phase.done_reason
    assert all(e["mode"] == MODE_FALLBACK for e in log)


# ---- PlannerParams limits propagate directly into LAST_PHASE without library constant caps
def test_guidance_params_use_gui_limits_not_library_constants():
    from last_phase_guidance.interceptor_guidance import guidance as lib
    from last_phase_guidance.tail_chase import guidance_params
    prm = replace(PlannerParams(), v_max_mps=45.0, a_max_mps2=14.0, j_max_mps3=60.0, thrust_acc_max_mps2=0.0)
    gp = guidance_params(prm)
    assert gp.max_speed == gp.track_speed == 45.0 > lib.TT_MAX_SPEED_M_S
    assert gp.max_acceleration == gp.speed_accel == 14.0 > lib.TT_CORE_MAX_ACCEL_M_S2
    assert gp.speed_accel_jerk == gp.allocated_accel_jerk == 60.0
    assert gp.max_lift / gp.mass >= np.hypot(14.0, 9.80665 + prm.az_up_max_mps2) - 1e-9   # 0 = unconstrained thrust
    assert guidance_params(replace(prm, thrust_acc_max_mps2=30.0)).max_lift == 30.0
    slow = guidance_params(replace(prm, v_max_mps=8.0, a_max_mps2=2.0))                  # Lower than library defaults
    assert slow.max_speed == slow.track_speed == 8.0 and slow.max_acceleration == slow.speed_accel == 2.0


def test_closed_loop_reaches_gui_speed_and_accel_beyond_old_caps():
    """Verify guidance exceeds legacy library caps while staying within PlannerParams v_max and a_max."""
    prm = replace(_prm(), v_max_mps=40.0, a_max_mps2=12.0, j_max_mps3=60.0, tilt_max_deg=60.0)
    r, log = _run(lambda t: np.array([300.0 + 38.0 * t, 0.0, 20.0]), 200, v0=(10.0, 0.0, 0.0), prm=prm,
                  cfg=TailChaseConfig(a_max_mps2=None))       # None uses PlannerParams.a_max_mps2
    plans = [e["plan"] for e in log if "plan" in e]
    vh = max(float(np.max(np.hypot(p.v_enu[:, 0], p.v_enu[:, 1]))) for p in plans)
    ah = max(float(np.max(np.hypot(p.a_enu[:, 0], p.a_enu[:, 1]))) for p in plans)
    assert vh > 30.0 and ah > 5.5, (vh, ah)
    assert vh <= prm.v_max_mps + 1e-6 and ah <= prm.a_max_mps2 + 1e-6
    assert r.last_phase.core.speed_control.target_speed == pytest.approx(40.0)


def test_fallback_slews_at_gui_a_max():
    """FALLBACK slews velocity at PlannerParams.a_max_mps2 toward body heading * target speed."""
    from core.behavior import StateSample
    prm = replace(_prm(), v_max_mps=40.0, a_max_mps2=9.0)
    r, _ = _run(lambda t: np.array([300.0, 0.0, 20.0]), 2, prm=prm, cfg=TailChaseConfig(a_max_mps2=None))
    lp = r.last_phase
    st = StateSample(0.0, np.zeros(3), np.array([5.0, 0.0, 0.0]), R_to_quat_xyzw(np.eye(3)))
    lp.fb_v = lp.fb_t = None
    v, a = lp._rows_fallback(st, 0.05 * np.arange(41), 0.0, prm)
    assert np.hypot(*a[0, :2]) == pytest.approx(9.0)
    assert v[10, 0] == pytest.approx(5.0 + 9.0 * 0.5) and v[-1, 0] == pytest.approx(5.0 + 9.0 * 2.0)


def test_default_accel_cap_2mps2_overrides_gui_but_keeps_gui_v_max():
    """Default TailChaseConfig.a_max_mps2 caps horizontal accel below PlannerParams.a_max_mps2 while keeping v_max."""
    from core.behavior import StateSample
    from last_phase_guidance.tail_chase import guidance_params, effective_params
    prm = replace(_prm(), v_max_mps=40.0, a_max_mps2=12.0, j_max_mps3=60.0, tilt_max_deg=60.0)
    assert TailChaseConfig().a_max_mps2 == 2.0
    gp = guidance_params(effective_params(prm, TailChaseConfig()))
    assert gp.max_acceleration == gp.speed_accel == 2.0 and gp.max_speed == gp.track_speed == 40.0
    low = replace(prm, a_max_mps2=1.5)                                                     # Lower PlannerParams limit wins
    assert effective_params(low, TailChaseConfig()).a_max_mps2 == 1.5
    r, log = _run(lambda t: np.array([300.0 + 38.0 * t, 0.0, 20.0]), 200, v0=(10.0, 0.0, 0.0), prm=prm)
    plans = [e["plan"] for e in log if "plan" in e]
    assert any(e["mode"] == MODE_GUIDANCE for e in log)
    ah = max(float(np.max(np.hypot(p.a_enu[:, 0], p.a_enu[:, 1]))) for p in plans)
    assert 1.0 < ah <= 2.0 + 1e-6, ah
    assert r.last_phase.core.speed_control.target_speed == pytest.approx(40.0)
    lp = r.last_phase
    st = StateSample(0.0, np.zeros(3), np.array([5.0, 0.0, 0.0]), R_to_quat_xyzw(np.eye(3)))
    lp.fb_v = lp.fb_t = None
    v, a = lp._rows_fallback(st, 0.05 * np.arange(41), 0.0, prm)
    assert np.hypot(*a[0, :2]) == pytest.approx(2.0) and v[10, 0] == pytest.approx(5.0 + 2.0 * 0.5)
