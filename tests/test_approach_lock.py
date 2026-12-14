from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core.ekf import TrackerConfig
from core.mission import PHASE_GO, ApproachLock
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner_api import DroneState, PlannerParams
from core.planner_stub import StraightLineStubPlanner
from tests.test_ros_pure import FRAME, car_stream, drone_at

T_CAP_AFTER = 6.0


class CapturingStub(StraightLineStubPlanner):
    """Stub planner reporting a capture rendezvous at t0 + 6 s without running SOCP."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def plan(self, drone, car, car0, prm):
        self.calls += 1
        p = super().plan(drone, car, car0, prm)
        tc = float(drone.t_s) + T_CAP_AFTER
        return replace(p, info=dict(p.info, status="ok", t_capture_s=tc if tc <= p.t_s[-1] else None))


def make(closed_loop=False, lock=True):
    cfg = PipelineConfig(closed_loop=closed_loop, plan_period_s=0.5, lock_approach=lock)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), PlannerParams(), planner=CapturingStub(), cfg=cfg, clock="SIM")
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    return pipe


def on_plan(pipe, t, dp=0.0, dv=0.0):
    p, v, y = pipe.plan.at(t)
    return DroneState(t, p + np.array([dp, 0.0, 0.0]), v + np.array([dv, 0.0, 0.0]), y)


def test_locked_until_rendezvous_then_receding_again():
    pipe = make()
    pipe.go(5.0, drone_at(5.0))
    assert pipe.lock.active and pipe.lock.t_until_s == pytest.approx(5.0 + T_CAP_AFTER)
    locked, v0, calls = pipe.plan, pipe.plan_version, pipe.planner.calls
    for t in np.arange(5.1, 5.0 + T_CAP_AFTER - 1e-6, 0.1):           # within lock tolerance (3 m, 1 m/s < 15 m / 6 m/s)
        assert pipe.step(float(t), on_plan(pipe, float(t), dp=3.0, dv=1.0)) is False
    assert pipe.plan is locked and pipe.plan_version == v0 and pipe.planner.calls == calls
    st = pipe.status()
    assert st["approach_locked"] and st["n_locks"] == 1 and st["n_lock_aborts"] == 0
    assert any("approach locked" in n for n in pipe.notes)
    t = 5.0 + T_CAP_AFTER + 0.05                                         # past rendezvous: resume receding-horizon replanning
    assert pipe.step(t, on_plan(pipe, t)) is True
    assert pipe.plan is not locked and pipe.planner.calls == calls + 1
    assert pipe.plan.t_s[0] == pytest.approx(t)


def test_large_deviation_aborts_and_relocks_from_measured_state():
    pipe = make()
    pipe.go(5.0, drone_at(5.0))
    first = pipe.plan
    d = on_plan(pipe, 6.0, dp=20.0)                                     # 20 m deviation exceeds 15 m abort threshold
    assert pipe.step(6.0, d) is True
    assert pipe.lock.n_aborts == 1 and pipe.lock.n_locks == 2 and pipe.lock.active
    assert pipe.plan is not first
    np.testing.assert_allclose(pipe.plan.p_enu[0], d.p_enu)            # replanned from measured state, not reference
    assert pipe.lock.t_until_s == pytest.approx(6.0 + T_CAP_AFTER)
    assert any("off the locked approach" in n for n in pipe.notes)
    pipe2 = make()
    pipe2.go(5.0, drone_at(5.0))
    assert pipe2.step(6.0, on_plan(pipe2, 6.0, dv=7.0)) is True        # 7 m/s velocity deviation exceeds 6 m/s threshold
    assert pipe2.lock.n_aborts == 1


@pytest.mark.parametrize("closed_loop,lock", [(True, True), (False, False)])
def test_no_lock_in_closed_loop_or_when_disabled(closed_loop, lock):
    pipe = make(closed_loop=closed_loop, lock=lock)
    pipe.go(5.0, drone_at(5.0))
    assert not pipe.lock.active
    v0 = pipe.plan_version
    assert pipe.step(5.6, on_plan(pipe, 5.6)) is True and pipe.plan_version == v0 + 1
    assert pipe.phase == PHASE_GO


def test_approach_lock_offer_rules():
    pipe = make()
    pipe.go(5.0, drone_at(5.0))
    plan = pipe.plan
    lk = ApproachLock()
    assert not lk.offer(replace(plan, info=dict(plan.info, status="pursuit")), 5.0)
    assert not lk.offer(replace(plan, info=dict(plan.info, t_capture_s=None)), 5.0)
    assert not lk.offer(replace(plan, info=dict(plan.info, t_capture_s=4.0)), 5.0)          # rendezvous already passed
    assert not lk.offer(replace(plan, info=dict(plan.info, t_capture_s=plan.t_s[-1] + 1)), 5.0)   # beyond plan horizon
    assert not lk.hold(plan, drone_at(5.5)) and not lk.active
    assert lk.offer(plan, 5.0) and lk.hold(plan, on_plan(pipe, 5.5))
    assert not lk.hold(None, drone_at(5.5))


def test_real_planner_locked_plan_is_flown_unchanged():
    """Real SOCP planner keeps the locked plan unchanged during approach despite 2 m tracking error and hits the follow point at capture."""
    pytest.importorskip("cvxpy")
    from core.planner import SocpPlanner
    from tests.test_planner import make_pred, T0
    prm = replace(PlannerParams.fpv(20.0), offset_dx_m=-30.0, offset_h_m=0.0, min_clear_over_car_m=0.0, cam_tilt_deg=0.0,
                  tau_link_s=0.0, tau_dyn_s=0.0)                       # tau = 0: setpoint equals physical position
    pred, car0 = make_pred(p0=(1000.0, 0.0, 100.0), speed=14.0, psi0=math.pi)
    cfg = PipelineConfig(plan_period_s=1 / 1.5)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=SocpPlanner(), cfg=cfg, clock="SIM")
    pipe.tracker.initialized  # noqa: B018 -- pipeline uses frozen table directly
    from core.mission import FrozenTarget
    pipe.pred, pipe.frozen, pipe.phase, pipe.t_go = pred, FrozenTarget(pred, car0, T0), PHASE_GO, T0
    pipe.step(T0, DroneState(T0, np.array([5.0, 5.0, 100.0]), np.zeros(3), math.pi / 2))
    assert pipe.plan.info["status"] == "ok" and pipe.lock.active
    locked, tc = pipe.plan, pipe.lock.t_until_s
    for t in np.arange(T0 + 0.1, tc - 1e-6, 0.1):
        new = pipe.step(float(t), on_plan(pipe, float(t), dp=2.0))
        if pipe.arrived:                     # measured-state arrival (<= 3 m, <= 2 m/s) may trigger just before T_c
            break
        assert new is False
    assert pipe.count.n_plans == 1 or pipe.arrived
    assert pipe.arrived and tc - (T0 + pipe.t_arrive_s) < 2.0 and pipe.status()["arrive_mode"] == "capture"
    from tests.test_planner import offset_target
    i = int(np.argmin(np.abs(pred.t_s - tc)))
    assert np.linalg.norm(locked.at(float(pred.t_s[i]))[0] - offset_target(pred.p_enu[i], pred.psi_rad[i], prm)) < 2.0
    n = pipe.count.n_plans
    replanned = [pipe.step(float(t), on_plan(pipe, float(t))) for t in np.arange(tc + 0.05, tc + 0.05 + 1 / 1.5 + 0.1, 0.1)]
    assert any(replanned) and pipe.count.n_plans > n                    # follow phase: replans within one cycle
    assert not pipe.lock.active


def test_arrived_by_measured_state_not_by_rendezvous_time():
    """Approach ends only when measured drone state reaches the follow point, not merely when t >= T_c."""
    cfg = PipelineConfig(plan_period_s=0.5, lock_approach=True, follow_a_max_mps2=3.0, follow_j_max_mps3=4.0)
    prm = replace(PlannerParams(), a_max_mps2=12.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(), cfg=cfg, clock="SIM")
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    tc = pipe.lock.t_until_s
    lag = lambda t: replace(drone_at(t), p_enu=pipe.follow_point(t)[0] + np.array([40.0, 0, 0]),   # noqa: E731
                            v_enu=pipe.follow_point(t)[1])
    for t in np.arange(tc + 0.05, tc + 4.0, 0.1):                 # past T_c but still 40 m from follow point
        pipe.step(float(t), lag(float(t)))
    st = pipe.status()
    assert not pipe.arrived and st["arrived"] is False and st["t_arrive_s"] is None
    assert pipe._plan_params(tc + 4.0).a_max_mps2 == 12.0 and pipe.lock.n_locks >= 2     # still in approach phase: relocked
    assert not pipe.settled(tc + 4.0, lag(tc + 4.0))                                     # not settled yet
    t = tc + 4.05
    at = replace(drone_at(t), p_enu=pipe.follow_point(t)[0] + np.array([1.0, 0, 0]), v_enu=pipe.follow_point(t)[1])
    pipe.step(t, at)
    st = pipe.status()
    assert pipe.arrived and st["arrived"] and st["t_arrive_s"] == pytest.approx(t - 5.0) and st["arrive_mode"] == "capture"
    assert pipe._plan_params(t + 0.1).a_max_mps2 == 3.0
    assert any("ARRIVED at the follow point" in n for n in pipe.notes)
    n_locks = pipe.lock.n_locks
    for k in range(1, 20):                                        # follow phase: no further approach locks
        tk = t + 0.1 * k
        pipe.step(tk, replace(drone_at(tk), p_enu=pipe.follow_point(tk)[0], v_enu=pipe.follow_point(tk)[1]))
    assert pipe.lock.n_locks == n_locks and not pipe.lock.active
