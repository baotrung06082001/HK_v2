import math
from pathlib import Path

import numpy as np
import pytest

from core.io_schema import Measurement, PredictionTable
from gui.params import get_path, set_path
from gui.session import Session
from gui.sources import BufferedSource
from tests.gui_legacy import legacy_settings  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def sess():
    s = Session(ROOT, settings=legacy_settings(ROOT))
    s.load_scenario(s.list_scenarios()["constant_turn"], 7)
    yield s
    s.close()


def test_advance_produces_prediction_table_and_plan(sess):
    t = sess.t0
    while t < 20.0:
        sess.advance(0.1)
        t += 0.1
    snap = sess.snapshot()
    assert snap.tracking and snap.table is not None and len(snap.table) == 120
    assert snap.plan is not None and len(snap.plan) > 10
    assert snap.truth_path is not None and snap.truth_future is not None
    assert set(snap.err_by_h) == {5.0, 10.0, 30.0, 60.0}
    assert math.isfinite(snap.err_by_h[5.0]) and snap.est_err_now_m < 3.0


def test_seek_matches_straight_run(sess):
    """seek(t) replays from start and matches continuous stepping within 1 m."""
    sess.seek(20.0)
    a = sess.estimate()
    assert sess.t_now == pytest.approx(20.0)
    s2 = Session(ROOT, settings=legacy_settings(ROOT))
    s2.load_scenario(s2.list_scenarios()["constant_turn"], 7)
    while s2.t_now < 20.0 - 1e-9:
        s2.advance(0.05)
    b = s2.estimate()
    assert np.linalg.norm(a.p_enu[:2] - b.p_enu[:2]) < 1.0
    s2.close()


def test_param_change_replays_tracker_without_moving_drone(sess):
    sess.seek(15.0)
    drone_before = sess.drone.p_enu.copy()
    active = sess.tracker.active_model                          # auto model: scale prediction Q of active model
    path = {"cv": "tracker.pred_cv.sigma_a_mps2", "ca": "tracker.pred_ca.sigma_j_mps3",
            "ctrv": "tracker.pred_ctrv.sigma_a_mps2"}[active]
    sig_before = sess.snapshot().pred.sigma_p_enu[5, :2].copy()   # +3 s horizon, below v_max sigma cap
    sess.set_param(path, 3.0 * sess.get_param(path))
    assert sess.dirty and sess.apply_pending() and not sess.dirty
    assert sess.tracker.active_model == active
    sig_after = sess.snapshot().pred.sigma_p_enu[5, :2]
    assert np.all(sig_after > sig_before)                      # larger prediction Q increases sigma
    assert np.allclose(sess.drone.p_enu, drone_before)         # tracker replays without resetting drone
    assert sess.settings.tracker.model == "auto" and sess.snapshot().model_probs.keys() == {"cv", "ca", "ctrv"}


def test_settings_paths_are_immutable_updates(sess):
    s0 = sess.settings
    s1 = set_path(s0, "planner.offset_dx_m", -33.0)
    assert get_path(s0, "planner.offset_dx_m") != -33.0 and get_path(s1, "planner.offset_dx_m") == -33.0
    s2 = set_path(s0, "tracker.pred_ctrv.sigma_start_mps2", 1.25)       # pred_* defaults from filter config when None
    assert get_path(s2, "tracker.pred_ctrv.sigma_start_mps2") == 1.25


def test_manual_source_and_clock(sess):
    sess.use_manual("SIM")
    assert sess.is_manual and sess.snapshot().t1_s is None
    frame = sess.frame
    o = frame.origin
    for i in range(5):
        lat, lon, alt = (float(x) for x in frame.enu_to_geodetic(np.array([10.0 * i, 0.0, 0.0])))
        sess.push_manual(Measurement(t_meas_s=float(i), lat_deg=lat, lon_deg=lon, alt_amsl_m=o.alt_m,
                                     vN_mps=0.0, vE_mps=10.0, sigN_m=2, sigE_m=2, sigvN_mps=0.5, sigvE_mps=0.5, clock="SIM"))
    assert sess.tracker.initialized and sess.t_now == pytest.approx(4.0)
    est = sess.estimate()
    assert est.p_enu[0] == pytest.approx(40.0, abs=3.0) and est.v_enu[0] == pytest.approx(10.0, abs=1.0)
    sess.push_manual(Measurement(t_meas_s=5.0, lat_deg=o.lat_deg, lon_deg=o.lon_deg, clock="GPST"))   # mismatched clock is dropped without crashing
    assert any("clock" in m for m in sess.messages)


def test_export_roundtrip(sess, tmp_path):
    sess.seek(12.0)
    sess.export_prediction(tmp_path / "p.csv")
    sess.export_plan(tmp_path / "pl.csv")
    t = PredictionTable.from_csv(tmp_path / "p.csv")
    assert len(t) == 120 and t.t_ref_s == pytest.approx(sess.pred.t_ref_s)


def test_planner_exception_does_not_crash(sess):
    class Boom:
        name = "boom"

        def plan(self, *a, **k):
            raise RuntimeError("infeasible")

    sess.planner = Boom()
    sess.seek(10.0)
    assert "infeasible" in sess.snapshot().plan_error


def test_buffered_source_late_push_and_reset():
    from sim.replay import arrival_time
    src = BufferedSource(name="x", open_ended=True)
    mk = lambda t: Measurement(t_meas_s=t, t_rx_s=t)
    src.push(mk(1.0)); src.push(mk(3.0))
    assert [m.t_meas_s for m in src.poll(2.0)] == [1.0]
    src.push(mk(0.5))                                           # late-pushed item with older t_rx is emitted on next poll
    assert [m.t_meas_s for m in src.poll(2.0)] == [0.5]
    src.reset()
    assert [m.t_meas_s for m in src.poll(10.0)] == [1.0, 0.5, 3.0]
