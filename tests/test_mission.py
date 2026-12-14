import math

import numpy as np
import pytest

from core.ekf import Tracker, TrackerConfig
from core.mission import FrozenTarget, brake_plan, car_state_at, slice_prediction
from core.planner_api import CarState, DroneState, PlannerParams
from core.predictor import TrajectoryPredictor
from tests.synth import stream


@pytest.fixture(scope="module")
def frozen():
    tr = Tracker(TrackerConfig(model="ctrv"), clock="SIM")
    for m in stream(20.0, seed=1, v=10.0):
        tr.update(m)
    pred = TrajectoryPredictor().predict_enu(tr)
    x, _ = tr.ekf.state_at(pred.t_ref_s)
    z = tr.model.h(x)
    car0 = CarState(pred.t_ref_s, np.array([z[0], z[1], 0.0]), np.array([z[2], z[3], 0.0]), float(x[3]))
    return pred, car0


def test_slice_prediction(frozen):
    pred, _ = frozen
    t = pred.t_ref_s + 10.2
    sl = slice_prediction(pred, t)
    assert sl.t_ref_s == t and sl.t_s[0] == pytest.approx(pred.t_ref_s + 10.5)
    assert len(sl) == 120 - 20 and sl.cov_pv_en.shape == (100, 4, 4)
    np.testing.assert_array_equal(sl.p_enu, pred.p_enu[20:])
    assert slice_prediction(pred, pred.t_s[-2]) is None          # only 1 row left (< min_rows)


def test_car_state_at_interpolates_and_clamps(frozen):
    pred, car0 = frozen
    s0 = car_state_at(pred, car0, car0.t_s)
    np.testing.assert_allclose(s0.p_enu, car0.p_enu)
    s = car_state_at(pred, car0, pred.t_s[9])                    # exact table row
    np.testing.assert_allclose(s.p_enu, pred.p_enu[9])
    mid = car_state_at(pred, car0, 0.5 * (pred.t_s[3] + pred.t_s[4]))
    np.testing.assert_allclose(mid.p_enu, 0.5 * (pred.p_enu[3] + pred.p_enu[4]))
    late = car_state_at(pred, car0, pred.t_s[-1] + 100.0)
    np.testing.assert_allclose(late.p_enu, pred.p_enu[-1])
    assert math.isfinite(mid.psi_rad)


def test_frozen_target_exhausts_when_extension_off(frozen):
    """With extend=False, exhausting the table makes at() return None so the caller brakes to hover."""
    pred, car0 = frozen
    ft = FrozenTarget(pred, car0, t_go_s=pred.t_ref_s, extend=False)
    assert ft.t_end_s == pytest.approx(pred.t_ref_s + 59.0)
    sl, c = ft.at(pred.t_ref_s + 30.0)
    assert sl.t_ref_s == c.t_s == pred.t_ref_s + 30.0
    assert ft.at(pred.t_ref_s + 59.5) is None and ft.exhausted(pred.t_ref_s + 59.5)


def test_frozen_target_extends_past_table_with_growing_uncertainty(frozen):
    """By default, past the 60 s table the target extends at constant velocity from the last row with growing sigma."""
    pred, car0 = frozen
    ft = FrozenTarget(pred, car0, t_go_s=pred.t_ref_s)
    t0 = pred.t_ref_s
    assert not ft.exhausted(t0 + 59.5) and ft.past_table(t0 + 59.5) and not ft.past_table(t0 + 58.0)
    for dt in (59.5, 90.0, 300.0):
        sl, c = ft.at(t0 + dt)
        assert sl.t_ref_s == c.t_s == pytest.approx(t0 + dt) and sl.t_s[-1] >= t0 + dt + ft.extend_horizon_s - 1e-9
    tL, pL, vL = pred.t_s[-1], pred.p_enu[-1], pred.v_enu[-1]
    s = ft.state_at(tL + 40.0)
    np.testing.assert_allclose(s.p_enu, pL + 40.0 * vL, atol=1e-6)
    np.testing.assert_allclose(s.v_enu, vL, atol=1e-9)
    ext = ft.table_until(tL + 40.0)
    np.testing.assert_allclose(ext.t_s[:len(pred)], pred.t_s)              # original table preserved
    assert np.all(np.diff(ext.t_s) > 0) and ext.p_enu.shape == (len(ext), 3) and ext.cov_pv_en.shape == (len(ext), 4, 4)
    sig = ext.sigma_p_enu[len(pred) - 1:, 0]
    assert np.all(np.diff(sig) >= -1e-12) and sig[-1] > sig[0]            # uncertainty grows monotonically
    assert len(pred) == 120                                               # published 120-row table unchanged


@pytest.mark.parametrize("v0", [[12.0, -5.0, 2.0], [0.0, 0.0, -2.5], [0.0, 0.0, 0.0]])
def test_brake_plan_stops_within_limits(v0):
    prm = PlannerParams()
    d = DroneState(t_s=5.0, p_enu=np.array([1.0, 2.0, 30.0]), v_enu=np.array(v0), yaw_rad=0.7)
    pl = brake_plan(d, prm)
    assert pl.t_s[0] == 5.0 and pl.t_s[-1] == pytest.approx(5.0 + prm.horizon_s)
    np.testing.assert_allclose(pl.p_enu[0], d.p_enu)
    np.testing.assert_allclose(pl.v_enu[-1], 0.0, atol=1e-12)            # stops at the end
    ah = np.hypot(pl.a_enu[:, 0], pl.a_enu[:, 1])
    assert ah.max() <= prm.a_max_mps2 + 1e-9
    assert pl.a_enu[:, 2].max() <= prm.az_up_max_mps2 + 1e-9 and -pl.a_enu[:, 2].min() <= prm.az_dn_max_mps2 + 1e-9
    # consistency: trapezoidal integral of v matches delta p
    dp = np.cumsum(0.5 * (pl.v_enu[1:] + pl.v_enu[:-1]) * np.diff(pl.t_s)[:, None], axis=0)
    np.testing.assert_allclose(pl.p_enu[1:] - pl.p_enu[0], dp, atol=0.05)
    assert np.all(pl.yaw_rad == 0.7) and pl.info["status"] == "hover"


def test_arrival_detector_capture_steady_and_not_while_approaching():
    from core.mission import ArrivalDetector
    a = ArrivalDetector(3.0, 2.0)
    assert not a.update(0.0, 2.9, 2.1) and not a.arrived              # position met, velocity not yet matched
    assert a.update(0.1, 2.9, 1.9) and a.arrived and a.mode == "capture" and a.t_s == 0.1
    assert not a.update(0.2, 0.0, 0.0) and a.t_s == 0.1               # latches once
    b = ArrivalDetector(3.0, 2.0)                                     # blocked follow point: steady 3.2 m offset with matched velocity
    hits = [b.update(0.1 * k, 3.2, 0.3) for k in range(40)]
    assert hits.index(True) == 30 and b.mode == "steady" and b.d_m == 3.2      # triggers after 3 s
    c = ArrivalDetector(3.0, 2.0)                                     # still approaching: large |dv| never triggers steady arrival
    assert not any(c.update(0.1 * k, 12.0 - 0.1 * k, 25.0) for k in range(100))
    d = ArrivalDetector(3.0, 2.0)                                     # offset still changing > 1 m resets steady timer
    assert not any(d.update(0.1 * k, 14.0 - 0.05 * k, 1.0) for k in range(60))
    assert not ArrivalDetector(3.0, 2.0).update(0.0, math.nan, 0.0)
