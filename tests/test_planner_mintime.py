import math
from dataclasses import replace

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from core.mission import FrozenTarget  # noqa: E402
from core.planner import STATUS_OK, SocpPlanner, _Target, achievable_velocity, follow_reference  # noqa: E402
from core.planner_api import DroneState, PlannerParams  # noqa: E402
from tests.test_planner import T0, make_pred  # noqa: E402

FPV = replace(PlannerParams.fpv(50.0 / 3.6), tau_link_s=0.0, tau_dyn_s=0.0, plan_margin=1.0, cruise_throttle=0.95, time_margin_s=0.1)


def head_on(dist=400.0, dh=200.0, speed=50.0 / 3.6):
    """Car `dist` m East of the drone, `dh` m higher, driving West (towards the drone)."""
    return make_pred(p0=(dist, 20.0, dh), speed=speed, psi0=math.pi)


def fly(planner, pred, car0, prm, rate_hz=1.5, t_max=40.0):
    """Closed loop on the frozen table with an ideal plant; stops at arrival. Returns (t_arrive, list of plan.info)."""
    fr = FrozenTarget(pred, car0, T0)
    drone = DroneState(T0, np.array([5.0, 5.0, 5.0]), np.zeros(3), 0.0, np.zeros(3))
    t, nxt, infos, plan = T0, T0, [], None
    while t < T0 + t_max:
        if t >= nxt - 1e-9:
            sl, c0 = fr.at(t)
            plan = planner.plan(drone, sl, c0, prm)
            infos.append(dict(plan.info, t_plan=t))
            nxt = t + 1.0 / rate_hz
        t = round((t - T0) / 0.05 + 1) * 0.05 + T0
        p, v, yaw = plan.at(t)
        drone = DroneState(t, p, v, yaw, plan.acc_at(t))
        T = follow_reference(pred, car0, prm, np.array([t - 0.05, t, t + 0.05]))
        if np.linalg.norm(p - T[1]) <= prm.capture_pos_tol_m and \
                np.linalg.norm(v - achievable_velocity((T[2] - T[0]) / 0.1, prm)) <= prm.capture_vel_tol_mps:
            return t - T0, infos
    return math.nan, infos


def test_target_after_table_end_is_constant_velocity():
    """After the last row the target continues at the last velocity (the cubic of the last piece diverges for a turning car)."""
    pred, car0 = make_pred(speed=14.0, omega=0.3)
    tg = _Target(pred, car0, PlannerParams())
    t_end = float(pred.t_s[-1])
    p_end, v_end = tg.T(t_end), tg.Tdot(t_end)
    for dt in (0.5, 3.0, 20.0):
        assert np.allclose(tg.T(t_end + dt), p_end + dt * v_end, atol=1e-6)
        assert np.allclose(tg.Tdot(t_end + dt), v_end, atol=1e-9)
    ts = np.array([t_end - 1.0, t_end + 4.0])
    assert tg.T(ts).shape == (2, 3) and tg.car(ts).shape == (2, 3)
    assert np.allclose(tg.T(t_end - 1.0), tg.T(np.array([t_end - 1.0]))[0])          # scalar and array calls agree


def test_no_rendezvous_after_the_table_ends():
    """10 s of table left, car 20 % slower than the drone and 80 m ahead: catching up needs ~13 s. The planner used to report
    'ok' with a rendezvous in the extrapolated part after the last row; it must never promise a capture after the table."""
    prm = FPV
    v_cruise = 0.95 * prm.v_max_mps
    pred, car0 = make_pred(p0=(0.0, 20.0, 0.0), speed=0.8 * v_cruise, psi0=0.0)
    t = T0 + 50.0
    T_now = follow_reference(pred, car0, prm, np.array([t]))[0]
    drone = DroneState(t, T_now + np.array([-80.0, 0.0, 0.0]), np.array([0.8 * v_cruise, 0.0, 0.0]), 0.0)
    # non-extended table (extend=False): never promise a capture past the last row
    sl, c0 = FrozenTarget(pred, car0, T0, extend=False).at(t)
    plan = SocpPlanner().plan(drone, sl, c0, prm)
    tc = plan.info.get("t_capture_s")
    assert tc is None or tc <= pred.t_s[-1] + 1e-6, (plan.info["status"], tc, pred.t_s[-1])
    assert np.all(np.isfinite(plan.p_enu))
    # default constant-velocity extension: any capture still lies within the received rows
    sl, c0 = FrozenTarget(pred, car0, T0).at(t)
    assert sl.t_s[-1] > pred.t_s[-1]
    plan = SocpPlanner().plan(drone, sl, c0, prm)
    tc = plan.info.get("t_capture_s")
    assert tc is None or tc <= sl.t_s[-1] + 1e-6
    assert np.all(np.isfinite(plan.p_enu))


def test_velocity_caps_hold_inside_segments():
    """200 m climb: v_z and |v_h| stay under the caps on the 0.1 s table (nodes + mid + quarter points are constrained;
    before, v_z overshot by up to 1.4 m/s between nodes)."""
    pred, car0 = head_on(300.0, 200.0)
    plan = SocpPlanner().plan(DroneState(T0, np.array([5.0, 5.0, 5.0]), np.zeros(3), 0.0), pred, car0, FPV)
    assert plan.info["status"] == STATUS_OK and plan.info["capture_verified"]
    assert plan.v_enu[:, 2].max() <= FPV.vz_up_max_mps * FPV.plan_margin + 0.15
    assert np.hypot(plan.v_enu[:, 0], plan.v_enu[:, 1]).max() <= 0.95 * FPV.v_max_mps + 0.3


def test_warm_start_keeps_the_rendezvous_and_needs_fewer_solves():
    pred, car0 = head_on(600.0, 200.0)
    pl = SocpPlanner()
    fr = FrozenTarget(pred, car0, T0)
    d0 = DroneState(T0, np.array([5.0, 5.0, 5.0]), np.zeros(3), 0.0, np.zeros(3))
    first = pl.plan(d0, pred, car0, FPV)
    assert first.info["status"] == STATUS_OK and not first.info["warm_start"]
    again = pl.plan(d0, pred, car0, FPV)                                 # same instant: planned from scratch, identical
    assert not again.info["warm_start"] and again.info["t_capture_s"] == first.info["t_capture_s"]
    t1 = T0 + 0.7
    p, v, yaw = first.at(t1)
    sl, c0 = fr.at(t1)
    second = pl.plan(DroneState(t1, p, v, yaw, first.acc_at(t1)), sl, c0, FPV)
    assert second.info["status"] == STATUS_OK and second.info["warm_start"]
    assert second.info["n_solves"] < first.info["n_solves"]
    assert second.info["t_capture_s"] <= first.info["t_capture_s"] + 1e-6           # never later than promised
    assert second.info["t_capture_s"] >= first.info["t_capture_s"] - 0.5


def test_warm_start_is_dropped_when_the_prediction_changes():
    pred, car0 = head_on(600.0, 200.0)
    pl = SocpPlanner()
    first = pl.plan(DroneState(T0, np.array([5.0, 5.0, 5.0]), np.zeros(3), 0.0, np.zeros(3)), pred, car0, FPV)
    pred2, car02 = make_pred(p0=(600.0, 60.0, 200.0), speed=50.0 / 3.6, psi0=math.pi)   # car 40 m further North
    t1 = T0 + 0.7
    p, v, yaw = first.at(t1)
    sl, c0 = FrozenTarget(pred2, car02, T0).at(t1)
    second = pl.plan(DroneState(t1, p, v, yaw, first.acc_at(t1)), sl, c0, FPV)
    assert second.info["status"] == STATUS_OK and not second.info["warm_start"]


def test_rendezvous_is_not_postponed_during_the_last_seconds():
    """Closed loop: the announced rendezvous must not drift later while approaching (the cold search could not return
    T_c < ~2 s, which postponed it by up to 1.9 s), and the drone arrives no later than first announced."""
    pred, car0 = head_on(400.0, 200.0)
    t_arrive, infos = fly(SocpPlanner(), pred, car0, FPV)
    tcs = [i["t_capture_s"] for i in infos if i.get("t_capture_s") is not None]
    assert not math.isnan(t_arrive) and len(tcs) >= 5
    assert max(tcs) - tcs[0] <= 0.3
    assert t_arrive <= tcs[0] - T0 + 0.1
    assert sum(bool(i.get("warm_start")) for i in infos) >= len(infos) // 2
    assert all(i.get("capture_verified", True) for i in infos)


def test_blend_objective_stays_inside_its_window():
    """blend: T_c in [T_min, T_min + time_window_s] (the candidate list used to include the far end of the horizon)."""
    prm0 = PlannerParams(v_max_mps=25.0, tau_link_s=0.0, tau_dyn_s=0.0, time_margin_s=0.0)
    pred, car0 = make_pred(p0=(0, 0, 0), speed=12.0, psi0=0.3, omega=0.05)
    drone = DroneState(T0, np.array([-35.0, -20.0, 20.0]), np.array([8.0, 0.0, 0.0]), 0.5)
    t_min = SocpPlanner().plan(drone, pred, car0, prm0).info["T_c_s"]
    for obj in ("blend", "min_energy"):
        prm = replace(prm0, approach_objective=obj, time_window_s=1.5)
        tc = SocpPlanner().plan(drone, pred, car0, prm).info["T_c_s"]
        assert t_min - 0.2 <= tc <= t_min + 1.5 + 0.2, obj
