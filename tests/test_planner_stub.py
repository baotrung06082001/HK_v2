import math

import numpy as np

from core.ekf import Tracker, TrackerConfig
from core.planner_api import PHASE_FOLLOW, CarState, DroneState, PlanTable, PlannerParams
from core.planner_stub import StraightLineStubPlanner
from core.predictor import TrajectoryPredictor
from evaluation import suite


def _predict(t_ref=20.0, name="constant_turn", seed=7):
    frame = suite.get_frame()
    tr = Tracker(TrackerConfig(), clock="SIM")
    for m in suite.make_measurements(name, seed):
        if m.t_rx_s > t_ref:
            break
        tr.update_measurement(m, frame)
    pred = TrajectoryPredictor().predict_enu(tr, t_ref)
    ekf = tr.ekf
    x, P = ekf.state_at(t_ref)
    z, _ = ekf.pos_vel(x, P)
    car0 = CarState(t_ref, np.array([z[0], z[1], 0.0]), np.array([z[2], z[3], 0.0]), float(x[3]))
    return frame, pred, car0


def test_plan_shape_and_catches_up():
    frame, pred, car0 = _predict()
    prm = PlannerParams(v_max_mps=25.0)
    drone = DroneState(20.0, car0.p_enu + np.array([-80.0, -60.0, 25.0]), np.zeros(3))
    plan = StraightLineStubPlanner().plan(drone, pred, car0, prm)
    assert isinstance(plan, PlanTable)
    assert len(plan) == int(round(prm.horizon_s / prm.dt_s)) + 1
    assert np.allclose(plan.p_enu[0], drone.p_enu)
    assert plan.phase[-1] == PHASE_FOLLOW                      # v_max > car speed: must catch up within horizon
    assert np.all(np.isfinite(plan.p_enu)) and np.all(np.isfinite(plan.yaw_rad))
    # follow phase: drone lands at exact car-frame offset T = P_car + [R(psi)*(dx, dy), h] at horizon end
    k = int(round(prm.horizon_s / 0.5)) - 1
    c, s_ = math.cos(pred.psi_rad[k]), math.sin(pred.psi_rad[k])
    expect = pred.p_enu[k] + np.array([c * prm.offset_dx_m - s_ * prm.offset_dy_m,
                                       s_ * prm.offset_dx_m + c * prm.offset_dy_m, prm.offset_h_m])
    assert np.allclose(plan.p_enu[-1], expect, atol=1e-6)


def test_plan_speed_does_not_collapse_when_already_close():
    """Regression: projecting v0 onto the target direction must not collapse speed to ~0 when already close."""
    frame, pred, car0 = _predict()
    prm = PlannerParams()
    T0 = car0.p_enu + np.array([prm.offset_dx_m * math.cos(car0.psi_rad), prm.offset_dx_m * math.sin(car0.psi_rad), prm.offset_h_m])
    drone = DroneState(20.0, T0 + np.array([0.0, 0.0, 0.5]), np.array([car0.v_enu[0], car0.v_enu[1], 0.0]))
    plan = StraightLineStubPlanner().plan(drone, pred, car0, prm)
    assert np.linalg.norm(plan.v_enu[:5, :2], axis=1).min() > 0.5 * np.linalg.norm(car0.v_enu[:2])


def test_plan_at_and_csv(tmp_path):
    frame, pred, car0 = _predict()
    drone = DroneState(20.0, car0.p_enu + np.array([-50.0, 0.0, 20.0]), np.zeros(3))
    plan = StraightLineStubPlanner().plan(drone, pred, car0, PlannerParams())
    p, v, yaw = plan.at(20.05)
    assert np.allclose(p, 0.5 * (plan.p_enu[0] + plan.p_enu[1]))
    p_end, _, _ = plan.at(1e9)                                  # clamped to table end
    assert np.allclose(p_end, plan.p_enu[-1])
    plan.to_csv(tmp_path / "plan.csv", frame)
    head = (tmp_path / "plan.csv").read_text(encoding="utf-8").splitlines()
    assert head[0] == "# schema=drone_chase.plan/1"
    assert "yaw_bearing_rad" in head[7]
