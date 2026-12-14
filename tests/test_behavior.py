from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.behavior import BEHAVIOR_FOLLOW, BEHAVIOR_LAST_PHASE, BEHAVIORS, BehaviorRunner, LastPhase, check_behavior
from core.mission import PHASE_GO, PHASE_HOVER, brake_plan
from core.planner_api import DroneState, PlannerParams
from gui.session import Session
from tests.gui_legacy import legacy_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DRONE = DroneState(t_s=10.0, p_enu=np.zeros(3), v_enu=np.zeros(3), yaw_rad=0.0)


def ctx(r, t=10.0):
    return r.context(t, DRONE, None, None, PlannerParams(), None)


def test_names_and_validation():
    assert set(BEHAVIORS) == {BEHAVIOR_FOLLOW, BEHAVIOR_LAST_PHASE}
    with pytest.raises(ValueError):
        check_behavior("dance")
    with pytest.raises(ValueError):
        BehaviorRunner("dance")


def test_default_last_phase_is_tail_chase():
    from last_phase_guidance.tail_chase import TailChaseLastPhase
    r = BehaviorRunner(BEHAVIOR_LAST_PHASE)
    msg = r.begin(10.0)
    assert isinstance(r.last_phase, TailChaseLastPhase) and "not implemented" not in msg
    assert r.plan_period_s == pytest.approx(0.05)


def test_follow_and_unimplemented_last_phase_both_follow():
    sentinel = object()
    for name in (BEHAVIOR_FOLLOW, BEHAVIOR_LAST_PHASE):
        r = BehaviorRunner(name, last_phase_factory=LastPhase)
        assert r.active is None
        msg = r.begin(10.0)
        assert r.active == name and r.t_start_s == 10.0
        assert ("not implemented" in msg) == (name == BEHAVIOR_LAST_PHASE)
        assert r.plan(ctx(r), lambda: sentinel) is sentinel                # default LastPhase falls back to follow
        assert not r.check_done(ctx(r))
    r.reset()
    assert r.active is None and r.last_phase is None


def test_custom_last_phase_hook_is_called():
    calls = []

    class Hover(LastPhase):
        implemented = True

        def start(self, c):
            calls.append(("start", c.t_now_s, c.t_breakpoint_s))

        def plan(self, c):
            calls.append(("plan", c.t_now_s))
            return brake_plan(c.drone, c.prm)

        def done(self, c):
            return c.t_now_s - c.t_breakpoint_s >= 5.0

    r = BehaviorRunner(BEHAVIOR_LAST_PHASE, last_phase_factory=Hover)
    assert "not implemented" not in r.begin(10.0)
    p = r.plan(ctx(r, 11.0), lambda: pytest.fail("follow behavior must not be called"))
    assert p.planner == "brake-hover"
    r.plan(ctx(r, 12.0), lambda: None)
    assert calls == [("start", 11.0, 10.0), ("plan", 11.0), ("plan", 12.0)]         # start called exactly once
    assert not r.check_done(ctx(r, 14.0)) and r.check_done(ctx(r, 15.0))


def _arrive(s, limit=400):
    s.load_scenario(s.list_scenarios()["long_circle"], 3)
    while s.t_now < 15.0 - 1e-9:
        s.advance(0.1)
    s.lets_go()
    for _ in range(limit):
        if s.arrived or s.behavior.active is not None:
            return
        s.advance(0.1)
    pytest.fail("did not reach follow point")


@pytest.mark.parametrize("name", [BEHAVIOR_FOLLOW, BEHAVIOR_LAST_PHASE])
def test_session_auto_pause_then_resume_starts_behavior(name):
    s = Session(ROOT, settings=legacy_settings(ROOT))
    try:
        assert s.settings.stop_at_arrival and s.settings.after_approach == BEHAVIOR_FOLLOW    # defaults
        s.set_param("after_approach", name)
        _arrive(s)
        assert s.arrived and s.behavior.active is None                 # paused at arrival breakpoint before behavior starts
        s.resume_after_arrival()
        assert s.behavior.active == name and not s.arrived
        v0 = float(np.linalg.norm(s.drone.v_enu))
        for _ in range(30):
            s.advance(0.1)
        if name == BEHAVIOR_FOLLOW:
            assert s.phase == PHASE_GO and s.d_follow_pred <= 10.0    # follow: stays at follow point
        else:                                                          # last_phase: leaves follow point under terminal guidance
            assert s.phase in (PHASE_GO, PHASE_HOVER) and s.behavior.last_phase.n_frames > 0
            v = float(np.linalg.norm(s.drone.v_enu))                  # horizontal accel <= TailChaseConfig.a_max_mps2 (2 m/s^2)
            assert v > v0 and v <= v0 + 2.0 * 3.0 + 1.0, (v0, v)     # 3 s window; +1 m/s margin for tracking lag/vertical channel
    finally:
        s.close()


def test_session_no_auto_pause_starts_behavior_at_breakpoint():
    s = Session(ROOT, settings=legacy_settings(ROOT))
    try:
        s.set_param("stop_at_arrival", False)
        s.set_param("after_approach", BEHAVIOR_LAST_PHASE)
        _arrive(s)
        assert not s.arrived and not s.finished and s.behavior.active == BEHAVIOR_LAST_PHASE
        t_bp = s.behavior.t_start_s
        assert t_bp == pytest.approx(s._go_at + s.t_arrive_pred, abs=1e-6)
        for _ in range(20):                                            # continues running without auto-pause
            s.advance(0.1)
        assert s.t_now > t_bp + 1.9 and s.phase == PHASE_GO
        with pytest.raises(ValueError):
            s.set_param("after_approach", "dance")
        s.reset()                                                      # reset clears active behavior
        assert s.behavior.active is None
    finally:
        s.close()


def test_session_last_phase_done_enters_hover(monkeypatch):
    class Quick(LastPhase):
        implemented = True

        def done(self, c):
            return c.t_now_s - c.t_breakpoint_s >= 1.0

    s = Session(ROOT, settings=legacy_settings(ROOT))
    try:
        s.set_param("stop_at_arrival", False)
        s.set_param("after_approach", BEHAVIOR_LAST_PHASE)
        s.last_phase_factory = Quick                                   # persists across load_scenario and reset
        _arrive(s)
        for _ in range(40):
            s.advance(0.1)
        assert s.phase == PHASE_HOVER and s.plan.planner == "brake-hover"
    finally:
        s.close()


def test_pipeline_begin_behavior():
    from core.ekf import TrackerConfig
    from core.geo import GeoFrame
    from core.pipeline import ChasePipeline
    from core.planner_stub import StraightLineStubPlanner
    frame = GeoFrame.from_json(ROOT / "configs" / "origin.json")
    p = ChasePipeline(frame, TrackerConfig(), PlannerParams(), planner=StraightLineStubPlanner())
    assert p.behavior.active is None and p.status()["behavior"] is None
    p.begin_behavior(BEHAVIOR_LAST_PHASE, 3.0)
    assert p.behavior.active == BEHAVIOR_LAST_PHASE and p.status()["behavior"] == BEHAVIOR_LAST_PHASE
    assert any("LAST_PHASE" in n for n in p.notes)
    with pytest.raises(ValueError):
        p.begin_behavior("dance", 4.0)


def test_pipeline_last_phase_gets_full_gui_limits_not_follow_caps():
    """After arrival, follow mode caps a_max/j_max, whereas LAST_PHASE receives full PlannerParams limits."""
    from core.ekf import TrackerConfig
    from core.pipeline import ChasePipeline, PipelineConfig
    from tests.test_approach_lock import CapturingStub
    from tests.test_ros_pure import FRAME, car_stream, drone_at
    seen = []

    class Spy(LastPhase):
        implemented = True

        def plan(self, c):
            seen.append(c.prm)
            return brake_plan(c.drone, c.prm)

    prm = replace(PlannerParams(), a_max_mps2=12.0, j_max_mps3=60.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(),
                         cfg=PipelineConfig(plan_period_s=0.5, lock_approach=False, follow_a_max_mps2=3.0,
                                            follow_j_max_mps3=4.0), clock="SIM")
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    pipe.arrival.t_s = 5.0                                   # simulate ARRIVED state: follow mode caps a_max at 3
    assert pipe._plan_params(6.0).a_max_mps2 == 3.0
    pipe.behavior._factory = Spy
    pipe.begin_behavior(BEHAVIOR_LAST_PHASE, 6.0)
    pipe.step(6.0, drone_at(6.0))
    assert seen and seen[-1].a_max_mps2 == 12.0 and seen[-1].j_max_mps3 == 60.0


def test_state_history_extrapolates_repeated_stale_position():
    """StateHistory extrapolates repeated stale positions using velocity when moving, and keeps them unchanged when stationary."""
    from core.behavior import StateHistory
    q = (0.0, 0.0, 0.0, 1.0)
    h = StateHistory()
    v = np.array([-14.0, 0.0, 0.0])
    h.add(0.0, [0.0, 0.0, 100.0], v, q)
    for k in range(1, 9):                                         # 0.4 s of repeated identical position
        h.add(0.05 * k, [0.0, 0.0, 100.0], v, q)
    assert h.latest().p_enu[0] == pytest.approx(-14.0 * 0.4)
    h.add(0.45, [-6.3, 0.0, 100.0], v, q)                          # fresh fix arrives: use measured position
    assert h.latest().p_enu[0] == pytest.approx(-6.3)
    g = StateHistory()
    for k in range(5):
        g.add(0.05 * k, [1.0, 2.0, 3.0], np.zeros(3), q)
    assert np.allclose(g.latest().p_enu, [1.0, 2.0, 3.0])
