from dataclasses import replace
from pathlib import Path

import math

import numpy as np
import pytest

from core.mission import PHASE_GO
from gui.params import GuiSettings
from gui.session import Session
from tests.gui_legacy import legacy_settings

ROOT = Path(__file__).resolve().parents[1]


def run_to(s, t, dt=0.1):
    while s.t_now < t - 1e-9:
        s.advance(min(dt, t - s.t_now))


def test_default_is_open_loop():
    """Default mode is open-loop, freezing the target prediction table on Go."""
    from core.pipeline import PipelineConfig
    assert GuiSettings.default(ROOT).closed_loop is False and PipelineConfig().closed_loop is False


@pytest.fixture()
def sess():
    s = Session(ROOT, settings=replace(legacy_settings(ROOT), closed_loop=True))
    s.set_param("stop_at_arrival", False)
    s.load_scenario(s.list_scenarios()["constant_turn"], 7)
    yield s
    s.close()


def test_closed_loop_keeps_tracking_after_lets_go(sess):
    run_to(sess, 8.0)
    msg = sess.lets_go()
    assert "closed loop" in msg and sess.phase == PHASE_GO
    n_meas, pv, t_ref = sess.n_meas, sess.pred_version, sess.pred.t_ref_s
    d0 = sess.drone.p_enu.copy()
    run_to(sess, 20.0)
    assert sess.n_meas > n_meas + 50 and sess.n_ignored == 0              # EKF continues receiving measurements
    assert sess.pred_version > pv and sess.pred.t_ref_s == pytest.approx(20.0, abs=0.2)
    assert np.linalg.norm(sess.drone.p_enu - d0) > 20.0
    est = sess.estimate()                                                    # live EKF estimate, not frozen table
    assert est.t_s == pytest.approx(sess.tracker.ekf.t, abs=0.2) or est.t_s >= sess.tracker.ekf.t
    snap = sess.snapshot()
    assert np.isnan(snap.t_end_s) and snap.pred is sess.pred and snap.est_sigma_pos is not None


def test_closed_loop_never_hovers_and_follows_turning_car_better(sess):
    """Closed-loop mode tracks the turning target to the end without hovering; open-loop visual follow tracks until the tight turn."""
    run_to(sess, 8.0)
    sess.lets_go()
    run_to(sess, sess.t1)
    assert sess.phase == PHASE_GO
    closed_d = sess.d_true_now
    o = sess.settings.planner
    d_f = math.sqrt(o.offset_dx_m ** 2 + o.offset_dy_m ** 2 + o.offset_h_m ** 2)       # follow offset distance
    assert closed_d < 1.5 * d_f, (closed_d, d_f)

    s2 = Session(ROOT, settings=legacy_settings(ROOT))           # open-loop
    s2.set_param("stop_at_arrival", False)
    s2.load_scenario(s2.list_scenarios()["constant_turn"], 7)
    run_to(s2, 8.0)
    s2.lets_go()
    ds = []
    while s2.t_now < 30.0 - 1e-9:                               # after ~12 s breakpoint, before the tight turn
        s2.advance(0.1)
        if s2.t_now >= 14.0:
            ds.append(s2.d_true_now)
    assert s2.behavior.visual_follow_running and s2.behavior.status()["vf_mode"] == "track"
    assert max(ds) < 3.0 * d_f, (max(ds), d_f)                   # camera tracking stays near true target
    s2.close()
