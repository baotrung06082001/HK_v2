import math

import numpy as np
import pytest

from core.ekf import Tracker, TrackerConfig
from core.io_schema import DT_S, N_ROWS, PredictionTable
from core.predictor import TrajectoryPredictor, write_csv
from tests.synth import ctrv_truth, stream


def make_tracker(model="ctrv", t_end=20.0, **kw):
    tr = Tracker(TrackerConfig(model=model), clock="SIM")
    for m in stream(t_end, seed=kw.pop("seed", 1), **kw):
        tr.update(m)
    return tr


def test_table_has_120_rows_on_half_second_grid(frame):
    tr = make_tracker(v=10.0)
    tab = TrajectoryPredictor().predict(tr, frame)
    assert isinstance(tab, PredictionTable) and len(tab) == N_ROWS == 120
    assert tab.t_ref_s == pytest.approx(tr.t) and tab.clock == "SIM" and tab.model == "CTRV"
    assert np.allclose(tab.t_s, tr.t + DT_S * np.arange(1, 121))
    assert tab.t_s[0] - tab.t_ref_s == pytest.approx(0.5) and tab.t_s[-1] - tab.t_ref_s == pytest.approx(60.0)


def test_ned_velocity_columns_and_geodetic_roundtrip(frame):
    # heading East at 10 m/s -> vE ~ 10, vN ~ 0; heading North -> vN ~ 10
    for psi, (vn, ve) in ((0.0, (0.0, 10.0)), (math.pi / 2, (10.0, 0.0))):
        tr = make_tracker(v=10.0, psi0=psi, sig_p=0.1, sig_v=0.05) if False else make_tracker(v=10.0, psi0=psi)
        pred = TrajectoryPredictor()
        p = pred.predict_enu(tr)
        tab = pred.to_table(p, frame)
        assert tab.vN_mps[0] == pytest.approx(vn, abs=0.3) and tab.vE_mps[0] == pytest.approx(ve, abs=0.3)
        assert abs(tab.vD_mps[0]) < 0.5
        # lat/lon/alt round-trips back to ENU
        enu = frame.geodetic_to_enu(tab.lat_deg, tab.lon_deg, tab.alt_amsl_m)
        assert np.allclose(enu[:, :2], p.p_enu[:, :2], atol=1e-5)


def test_uncertainty_is_monotone_and_covers_straight_extrapolation(frame):
    tr = make_tracker("cv", v=10.0, psi0=0.0, t_end=30.0)
    p = TrajectoryPredictor().predict_enu(tr)
    sE, sN = p.sigma_p_enu[:, 0], p.sigma_p_enu[:, 1]
    assert np.all(np.diff(sE) > 0) and np.all(np.diff(sN) > 0)
    assert p.sigma_p_enu[-1, 0] > 10 * p.sigma_p_enu[0, 0]
    truth, _, _ = ctrv_truth(p.t_s, v=10.0)
    err = np.linalg.norm(p.p_enu[:, :2] - truth, axis=1)
    assert err[0] < 1.5 and np.all(err < 4 * np.hypot(sE, sN))      # CV matches straight-line motion


def test_ctrv_prediction_follows_circle():
    om, v = 0.1, 12.0                                               # R = 120 m
    tr = make_tracker("ctrv", v=v, omega=om, t_end=60.0, sig_p=0.3, sig_v=0.03)      # accurate turn-rate estimate (~0.003 rad/s)
    p = TrajectoryPredictor().predict_enu(tr)
    truth, _, _ = ctrv_truth(p.t_s, v=v, omega=om)
    err = np.linalg.norm(p.p_enu[:, :2] - truth, axis=1)
    assert err[19] < 5.0                                            # +10 s
    centre = np.array([0.0, v / om])                                # circle center
    r = np.linalg.norm(p.p_enu[:, :2] - centre, axis=1)
    assert np.all(np.abs(r - v / om) < 0.08 * v / om)               # radius stays within +/-8%
    assert np.all(np.isfinite(p.psi_rad))


def test_cov_matrix_symmetric_and_marginals_match(frame):
    p = TrajectoryPredictor().predict_enu(make_tracker(v=10.0, omega=0.05))
    assert np.allclose(p.cov_pv_en, np.swapaxes(p.cov_pv_en, 1, 2))
    assert np.all(np.linalg.eigvalsh(p.cov_pv_en).min(axis=1) > -1e-6)
    assert np.allclose(np.sqrt(p.cov_pv_en[:, 0, 0]), p.sigma_p_enu[:, 0])
    assert np.allclose(np.sqrt(p.cov_pv_en[:, 3, 3]), p.sigma_v_enu[:, 1])


def test_t_ref_extrapolation_clamp_and_no_state_mutation():
    tr = make_tracker(v=10.0)
    x0, P0, t0 = tr.ekf.x.copy(), tr.ekf.P.copy(), tr.t
    pr = TrajectoryPredictor()
    a = pr.predict_enu(tr)
    b = pr.predict_enu(tr, t_ref_s=t0 + 3.0)                         # 3 s ahead without new measurements
    c = pr.predict_enu(tr, t_ref_s=t0 - 5.0)                         # past timestamp is clamped
    assert b.t_ref_s == pytest.approx(t0 + 3.0) and c.t_ref_s == pytest.approx(t0)
    assert np.allclose(a.p_enu, c.p_enu)
    assert b.sigma_p_enu[0, 0] > a.sigma_p_enu[0, 0]                 # 3 s forward shift increases sigma
    assert np.allclose(tr.ekf.x, x0) and np.allclose(tr.ekf.P, P0) and tr.t == t0


def test_uninitialized_tracker_raises():
    with pytest.raises(RuntimeError):
        TrajectoryPredictor().predict_enu(Tracker(clock="SIM"))


def test_altitude_columns(frame):
    tr = make_tracker(v=10.0, up=5.0, vup=-2.0, sig_up=0.5, sig_vup=0.1, t_end=20.0)
    # build climbing stream directly: +2 m/s up -> vD = -2 m/s
    from tests.synth import make_meas
    rng = np.random.default_rng(5)
    tr = Tracker(TrackerConfig(model="ctrv"), clock="SIM")
    for t in np.arange(0, 20, 0.1):
        tr.update(make_meas(t, [10 * t, 0], [10.0, 0.0], rng=rng, up=2.0 * t, vup=2.0, sig_up=0.5, sig_vup=0.1))
    tab = TrajectoryPredictor().predict(tr, frame)
    assert tab.vD_mps[0] == pytest.approx(-2.0, abs=0.2)
    assert tab.alt_amsl_m[0] - frame.origin.alt_m == pytest.approx(2.0 * (tr.t + 0.5), abs=1.5)
    p = TrajectoryPredictor().predict_enu(tr)
    assert p.alt_valid and p.sigma_p_enu[-1, 2] > p.sigma_p_enu[0, 2]
    tr2 = make_tracker(v=5.0)                                        # stream() without altitude
    q = TrajectoryPredictor().predict_enu(tr2)
    assert not q.alt_valid and np.all(q.p_enu[:, 2] == 0.0) and np.all(q.sigma_p_enu[:, 2] > 0)


def test_csv_roundtrip_with_header(tmp_path, frame):
    tr = make_tracker(v=10.0, omega=0.05)
    tab = TrajectoryPredictor().predict(tr, frame)
    f = tmp_path / "pred.csv"
    write_csv(tab, f)
    text = f.read_text(encoding="utf-8").splitlines()
    assert text[0].startswith("# schema=drone_chase.prediction/1")
    assert "# model=CTRV" in text and "# vel_frame=NED" in text and "# alt_datum=AMSL" in text
    assert text[6].startswith("t_s,lat_deg,lon_deg,alt_amsl_m,vN_mps,vE_mps,vD_mps,sigN_m")
    back = PredictionTable.from_csv(f)
    assert len(back) == 120 and back.t_ref_s == tab.t_ref_s and back.model == "CTRV"
    for c in ("t_s", "lat_deg", "lon_deg", "vN_mps", "sigE_m", "sigvD_mps"):
        assert np.array_equal(getattr(back, c), getattr(tab, c))


def test_save_npz_full_covariance(tmp_path):
    p = TrajectoryPredictor().predict_enu(make_tracker(v=10.0))
    f = tmp_path / "p.npz"
    p.save_npz(f)
    d = np.load(f)
    assert d["cov_pv_en"].shape == (120, 4, 4) and d["t_s"].shape == (120,)


@pytest.mark.parametrize("v", [10.0, 0.0])
def test_sigma_capped_by_physical_reach(v):
    """Uncapped 60 s uncertainty exceeds physical reach; capping bounds eigenvalues by sigma0^2 + (v_max*h/2)^2 and sigma_v <= v_max/2."""
    tr = make_tracker(v=v)
    raw = TrajectoryPredictor(v_max_mps=None, bias_sigma_pos_m=0.0, bias_sigma_vel_mps=0.0).predict_enu(tr)
    cap = TrajectoryPredictor(v_max_mps=40.0, bias_sigma_pos_m=0.0, bias_sigma_vel_mps=0.0).predict_enu(tr)
    h = cap.t_s - cap.t_ref_s
    lam_p = np.linalg.eigvalsh(cap.cov_pv_en[:, :2, :2])
    lam_v = np.linalg.eigvalsh(cap.cov_pv_en[:, 2:, 2:])
    x, P = tr.ekf.state_at(cap.t_ref_s)
    H = tr.pred_model.H(x)
    lam0 = np.linalg.eigvalsh((H @ P @ H.T)[:2, :2]).max()
    assert np.all(lam_p <= lam0 + (20.0 * h[:, None]) ** 2 + 1e-6)
    assert np.all(lam_v <= 20.0 ** 2 + 1e-9)
    if v > 0:
        assert raw.sigma_p_enu[-1, :2].max() > 1200.0            # uncapped exceeds 40 m/s * 60 s / 2
    # symmetric PSD, mean unchanged, only shrinks sigma
    assert np.all(np.linalg.eigvalsh(cap.cov_pv_en) > -1e-9)
    np.testing.assert_array_equal(cap.p_enu, raw.p_enu)
    assert np.all(cap.sigma_p_enu <= raw.sigma_p_enu + 1e-12)
    # short horizons below the cap are unaffected
    np.testing.assert_allclose(cap.cov_pv_en[:4], raw.cov_pv_en[:4])


def test_cap_shrink_keeps_correlation_structure():
    C = np.zeros((1, 4, 4))
    A = np.array([[4.0, 1.0, 0.5, 0.0], [1.0, 9.0, 0.0, 0.3], [0.5, 0.0, 1.0, 0.2], [0.0, 0.3, 0.2, 2.0]])
    C[0] = A * 1e6                                               # oversized covariance gets shrunk
    pr = TrajectoryPredictor(v_max_mps=10.0)
    out = pr.cap_physical(C, np.array([5.0]), np.zeros((2, 2)))[0]
    assert np.linalg.eigvalsh(out[:2, :2]).max() == pytest.approx(25.0 ** 2, rel=1e-9)
    assert np.linalg.eigvalsh(out[2:, 2:]).max() == pytest.approx(5.0 ** 2, rel=1e-9)
    assert np.linalg.eigvalsh(out).min() > -1e-9
    assert pr.cap_physical(C, np.array([5.0]), np.zeros((2, 2))) is not C
    assert TrajectoryPredictor(v_max_mps=None).cap_physical(C, np.array([5.0]), np.zeros((2, 2))) is C
    with pytest.raises(ValueError):
        TrajectoryPredictor(v_max_mps=0.0)
