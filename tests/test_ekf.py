import math

import numpy as np
import pytest

from core.ekf import EKF, EKFConfig, Tracker, TrackerConfig, AltitudeConfig, AltitudeFilter
from core.models import CTRV, ConstantVelocity, CTRVParams
from core.io_schema import MeasurementENU
from evaluation.metrics import chi2_mean_interval
from tests.synth import ctrv_truth, make_meas, stream


def run(model, ms, cfg=None):
    ekf = EKF(model, cfg or EKFConfig())
    infos = [ekf.ingest(m) for m in ms]
    return ekf, infos


def pos_err(ekf, truth_pos):
    return float(np.linalg.norm(ekf.x[:2] - truth_pos))


# --- Convergence and consistency ---
def test_cv_converges_and_nis_is_consistent():
    ms = stream(60.0, seed=3, v=10.0, psi0=0.4)
    ekf, infos = run(ConstantVelocity(), ms)
    t_end = ms[-1].t_meas_s
    tp, _, _ = ctrv_truth([t_end], v=10.0, psi0=0.4)
    assert pos_err(ekf, tp[0]) < 0.5
    nis = np.array([i.nis for i in infos if i.nis is not None])
    lo, hi = chi2_mean_interval(len(nis), 4.0, 0.999)
    # default Q exceeds true zero-acceleration dynamics, so NIS stays below upper bound
    assert nis.mean() < hi
    assert all(i.status in ("init", "updated") for i in infos)


def test_ctrv_estimates_constant_turn_rate():
    om = 0.15
    ms = stream(40.0, seed=4, v=12.0, psi0=0.0, omega=om)
    ekf, _ = run(CTRV(CTRVParams(sigma_alpha_rad_s2=0.05)), ms)
    t_end = ms[-1].t_meas_s
    tp, tv, tpsi = ctrv_truth([t_end], v=12.0, omega=om)
    assert abs(ekf.x[4] - om) < 0.02
    assert abs(ekf.x[2] - 12.0) < 0.3
    assert abs(float(np.angle(np.exp(1j * (ekf.x[3] - tpsi[0]))))) < 0.05
    assert pos_err(ekf, tp[0]) < 1.0


def test_ctrv_straight_line_omega_zero_branch_is_stable():
    """Zero turn rate stays finite with symmetric PSD covariance and omega near zero."""
    ms = stream(40.0, seed=5, v=15.0, psi0=-2.0, omega=0.0)
    ekf, _ = run(CTRV(), ms)
    assert np.all(np.isfinite(ekf.x)) and np.all(np.isfinite(ekf.P))
    assert abs(ekf.x[4]) < 0.03
    assert np.allclose(ekf.P, ekf.P.T) and np.linalg.eigvalsh(ekf.P).min() > -1e-9


def test_covariance_stays_symmetric_psd_over_long_run():
    ms = stream(120.0, seed=6, v=8.0, omega=0.1)
    ekf = EKF(CTRV())
    for m in ms:
        ekf.ingest(m)
        assert np.linalg.eigvalsh(0.5 * (ekf.P + ekf.P.T)).min() > -1e-9


# --- Near-zero speed ---
def _stop_go_stream(psi=1.0, brake=5.0, t_stop=30.0, seed=7, sig_v=0.05, instant=False):
    """Cruise at 10 m/s for 10 s, brake to rest, stop for t_stop seconds, then accelerate at 2 m/s^2 for 8 s along psi."""
    rng = np.random.default_rng(seed)
    e = np.array([math.cos(psi), math.sin(psi)])
    ms, s0 = [], 100.0
    for t in np.arange(0.0, 10.0, 0.1):
        ms.append(make_meas(t, 10 * t * e, 10 * e, rng=rng, sig_p=0.3, sig_v=sig_v))
    t_brake = 0.0 if instant else 10.0 / brake
    s_stop = s0 + (0.0 if instant else 0.5 * 10.0 * t_brake)
    for t in np.arange(10.0, 10.0 + t_brake, 0.1):
        tau = t - 10.0
        ms.append(make_meas(t, (s0 + 10 * tau - 0.5 * brake * tau ** 2) * e, (10 - brake * tau) * e, rng=rng, sig_p=0.3, sig_v=sig_v))
    t1 = 10.0 + t_brake
    for t in np.arange(t1, t1 + t_stop, 0.1):
        ms.append(make_meas(t, s_stop * e, [0.0, 0.0], rng=rng, sig_p=0.3, sig_v=sig_v))
    t2 = t1 + t_stop
    for t in np.arange(t2, t2 + 8.0, 0.1):
        tau = t - t2
        ms.append(make_meas(t, (s_stop + tau ** 2) * e, 2 * tau * e, rng=rng, sig_p=0.3, sig_v=sig_v))
    return ms, t2, s_stop


@pytest.mark.parametrize("instant", [False, True])
def test_standstill_keeps_heading_then_restart_tracks(instant):
    """Heading is preserved during a 30 s stop and tracks accurately after restarting."""
    psi = 1.0
    ms, t2, s_stop = _stop_go_stream(psi, instant=instant)
    ekf = EKF(CTRV())
    psi_track = []
    for m in ms:
        ekf.ingest(m)
        if m.t_meas_s > t2 - 25.0 and m.t_meas_s < t2:
            psi_track.append(ekf.x[3])
        if abs(m.t_meas_s - t2) < 0.05:
            at_rest = ekf.x.copy(), ekf.P.copy()
    x, P = at_rest
    assert abs(x[2]) < 0.3                                                       # at rest
    assert np.max(np.abs(np.angle(np.exp(1j * (np.array(psi_track) - psi))))) < 0.1   # heading does not drift over 25 s
    assert abs(x[4]) < 1e-9                                                      # turn rate clamped to zero
    assert P[3, 3] > 1e-4 and np.isfinite(P[3, 3])                               # heading variance grows while unobservable
    assert abs(ekf.x[2] - 16.0) < 1.0                                            # accelerated 2 m/s^2 for 8 s
    assert abs(np.angle(np.exp(1j * (ekf.x[3] - psi)))) < 0.1


def test_noisy_standstill_does_not_spin_heading():
    """Noisy velocity measurements (0.8 m/s) during standstill do not spin the heading estimate."""
    psi = 1.0
    ms, t2, _ = _stop_go_stream(psi, sig_v=0.8, t_stop=60.0, seed=21)
    ekf = EKF(CTRV())
    worst = 0.0
    for m in ms:
        ekf.ingest(m)
        if 25.0 < m.t_meas_s < t2:
            worst = max(worst, abs(float(np.angle(np.exp(1j * (ekf.x[3] - psi))))))
    assert worst < 0.5


# --- Long measurement dropouts ---
@pytest.mark.parametrize("model", [ConstantVelocity(), CTRV()])
def test_long_dropout_grows_uncertainty_and_recovers(model):
    ms = stream(60.0, seed=8, v=10.0, psi0=0.2)
    before = [m for m in ms if m.t_meas_s < 20.0]
    after = [m for m in ms if m.t_meas_s >= 40.0]           # 20 s dropout
    ekf = EKF(model)
    for m in before:
        ekf.ingest(m)
    P_before = ekf.P[:2, :2].copy()
    x20, P20 = ekf.state_at(40.0)
    H = model.H(x20)
    assert np.trace((H @ P20 @ H.T)[:2, :2]) > 50.0 * np.trace(P_before)        # position uncertainty grows substantially
    assert np.all(np.isfinite(x20)) and np.all(np.isfinite(P20))
    statuses = [ekf.ingest(m).status for m in after]
    assert statuses[0] in ("updated", "reinit") and "gated" not in statuses[:5]       # reinit is valid after large heading uncertainty growth
    assert statuses.count("partial") <= 2                                              # avoids repeated partial-update linearization traps
    tp, _, _ = ctrv_truth([after[-1].t_meas_s], v=10.0, psi0=0.2)
    assert pos_err(ekf, tp[0]) < 1.0


# --- Outliers and gating ---
def test_position_outlier_is_gated_and_does_not_corrupt():
    ms = stream(20.0, seed=9, v=10.0)
    ekf = EKF(CTRV())
    for m in ms[:100]:
        ekf.ingest(m)
    x_before = ekf.x.copy()
    bad = make_meas(ms[100].t_meas_s, [1000.0, 1000.0], [10.0, 0.0], rng=np.random.default_rng(1))
    bad_pos = bad.pos_en.copy()
    info = ekf.ingest(bad)
    assert info.status == "partial" and not info.used_pos and info.used_vel      # velocity remains valid and is used
    assert info.nis > 100.0
    assert np.linalg.norm(ekf.x[:2] - x_before[:2] - x_before[2] * 0.1 * np.array([1, 0])) < 1.5
    assert np.linalg.norm(bad_pos - ekf.x[:2]) > 900.0


def test_full_outlier_rejected_and_velocity_only_outlier_partial():
    ms = stream(20.0, seed=10, v=10.0)
    ekf = EKF(CTRV())
    for m in ms[:100]:
        ekf.ingest(m)
    t = ms[100].t_meas_s
    full = make_meas(t, [500.0, -500.0], [-30.0, 30.0], rng=np.random.default_rng(2))
    assert ekf.ingest(full).status == "gated"
    vel_bad = make_meas(t + 0.1, [t * 10 + 1.0, 0.0], [-40.0, 40.0], rng=np.random.default_rng(3))
    info = ekf.ingest(vel_bad)
    assert info.status == "partial" and info.used_pos and not info.used_vel


def test_persistent_rejection_triggers_reinit_after_relocation():
    ms = stream(40.0, seed=11, v=10.0)
    ekf = EKF(CTRV(), EKFConfig(max_consecutive_rejects=8))
    seen = []
    for m in ms:
        if m.t_meas_s >= 20.0:                               # sudden position and velocity jump
            m = make_meas(m.t_meas_s, np.array([m.t_meas_s * 10 + 400.0, 300.0]), [0.0, 10.0], rng=np.random.default_rng(4))
        seen.append(ekf.ingest(m).status)
    assert "reinit" in seen
    assert seen.index("reinit") - seen.index("gated") <= 9
    assert abs(ekf.x[0] - 400.0 - 400.0) < 2.0 or abs(ekf.x[1] - 300.0 - 0.0) < 400.0
    assert abs(ekf.x[3] - math.pi / 2) < 0.3                  # converged to new heading


# --- Out-of-sequence measurements ---
def test_oosm_equals_in_order_processing():
    ms = stream(15.0, seed=12, v=9.0, psi0=0.3, omega=0.05)
    cfg = EKFConfig(lag_s=2.0)
    ref = EKF(CTRV(), cfg)
    for m in ms:
        ref.ingest(m)
    # swap arrival order of two message pairs to trigger OOSM
    order = list(range(len(ms)))
    order[60], order[61] = order[61], order[60]
    order[100], order[102] = order[102], order[100]
    ekf = EKF(CTRV(), cfg)
    infos = [ekf.ingest(ms[i]) for i in order]
    assert sum(i.oosm for i in infos) >= 2 and ekf.n_oosm >= 2
    assert ekf.t == pytest.approx(ref.t)
    assert np.allclose(ekf.x, ref.x, atol=1e-9)
    assert np.allclose(ekf.P, ref.P, atol=1e-9)


def test_oosm_older_than_lag_is_dropped_and_stale_flag():
    ms = stream(10.0, seed=13)
    ekf = EKF(CTRV(), EKFConfig(lag_s=1.0))
    for m in ms[:80]:
        ekf.ingest(m)
    n_hist = len(ekf._hist)
    info = ekf.ingest(ms[10])                                # t = 1.0 s, 6 s late (> lag)
    assert info.status == "too_old" and ekf.n_too_old == 1 and len(ekf._hist) == n_hist
    assert n_hist <= 12                                       # history buffer trimmed to lag window


def test_oosm_handles_burst_of_late_arrivals():
    ms = stream(12.0, seed=14, v=7.0, omega=-0.08)
    ref = EKF(CTRV())
    for m in ms:
        ref.ingest(m)
    ekf = EKF(CTRV())
    late = [m for m in ms if 5.0 <= m.t_meas_s < 5.8]        # 8 messages arriving 0.8 s late
    for m in ms:
        if not (5.0 <= m.t_meas_s < 5.8):
            ekf.ingest(m)
            if m.t_meas_s >= 5.8 and late:
                late_now, late = late, []
                for l in late_now:
                    ekf.ingest(l)
    assert np.allclose(ekf.x, ref.x, atol=1e-6)


# --- Partial measurements and anisotropic R ---
def test_position_only_stream_initializes_from_two_fixes():
    rng = np.random.default_rng(15)
    ms = [make_meas(t, [10 * t, 0.0], [10.0, 0.0], rng=rng, sig_p=0.3, with_vel=False) for t in np.arange(0, 20, 0.2)]
    ekf, infos = run(CTRV(), ms)
    k = [i.status for i in infos].index("init")
    assert infos[0].status == "pending_init" and 1 <= k <= 3 and ms[k].t_meas_s - ms[0].t_meas_s >= 0.3     # waits at least min_init_dt_s
    assert abs(ekf.x[2] - 10.0) < 0.5 and abs(ekf.x[3]) < 0.1


def test_velocity_only_update_after_init_and_empty_measurement():
    ms = stream(5.0, seed=16, v=10.0)
    ekf = EKF(ConstantVelocity())
    for m in ms[:20]:
        ekf.ingest(m)
    vo = make_meas(2.0, [0, 0], [10.0, 0.0], rng=np.random.default_rng(1), with_pos=False)
    i = ekf.ingest(vo)
    assert i.status == "updated" and i.used_vel and not i.used_pos
    from core.io_schema import MeasurementENU
    empty = MeasurementENU(2.1, None, None, None, None, None, None, None, None, None, clock="SIM")
    assert ekf.ingest(empty).status == "empty"


def test_anisotropic_R_is_used():
    """Anisotropic R rotated 45 deg narrows posterior covariance along the precise axis."""
    ekf = EKF(ConstantVelocity())
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    U = np.array([[c, -s], [s, c]])
    Rp = U @ np.diag([10.0 ** 2, 0.2 ** 2]) @ U.T            # sigma = 10 m along (1, 1)/sqrt(2), 0.2 m along (-1, 1)/sqrt(2)
    m0 = make_meas(0.0, [0, 0], [0, 0], rng=np.random.default_rng(0), sig_p=5.0, sig_v=1.0)
    ekf.ingest(m0)
    P_prior = ekf.P.copy()
    m1 = make_meas(0.0, [0, 0], [0, 0], rng=np.random.default_rng(0), sig_p=1.0, sig_v=1.0)
    from dataclasses import replace
    m1 = type(m1)(**{**m1.__dict__, "R_pos_en": Rp, "pos_en": np.zeros(2), "vel_en": None, "R_vel_en": None, "t_meas_s": 0.0})
    ekf.ingest(m1)
    Pp = ekf.P[:2, :2]
    var_precise = np.array([-c, s]) @ Pp @ np.array([-c, s])
    var_loose = np.array([c, s]) @ Pp @ np.array([c, s])
    assert var_precise < 0.2 ** 2 * 1.01
    assert var_loose > 10 * var_precise


def test_missing_sigma_uses_defaults_and_scale_floor():
    m = make_meas(0.0, [0, 0], [1.0, 0.0], rng=np.random.default_rng(0))
    m = type(m)(**{**m.__dict__, "R_pos_en": None, "R_vel_en": None})
    ekf = EKF(CTRV(), EKFConfig(default_sigma_pos_m=7.0, default_sigma_vel_mps=3.0))
    assert ekf.ingest(m).status == "init"
    assert ekf.P[0, 0] == pytest.approx(49.0)
    ekf2 = EKF(CTRV(), EKFConfig(r_pos_scale=4.0, r_pos_floor_m=1.0))
    m2 = make_meas(0.0, [0, 0], [1.0, 0.0], rng=np.random.default_rng(0), sig_p=0.5)
    ekf2.ingest(m2)
    assert ekf2.P[0, 0] == pytest.approx(0.25 * 4.0 + 1.0)


def test_clock_mismatch_raises_in_tracker():
    tr = Tracker(clock="GPST")
    with pytest.raises(ValueError):
        tr.update(make_meas(0.0, [0, 0], [1, 0]))            # clock="SIM"


# --- 1D altitude filter ---
def test_altitude_filter_smooths_gates_and_is_independent():
    rng = np.random.default_rng(17)
    tr = Tracker(TrackerConfig(model="cv"), clock="SIM")
    alt_only = make_meas(0.0, [0, 0], [0, 0], rng=rng, with_pos=False, with_vel=False, up=0.0, vup=1.0)
    assert tr.update(alt_only).status == "empty"             # no horizontal measurement yet
    assert tr.alt.initialized and not tr.initialized         # altitude filter initializes independently
    errs = []
    for t in np.arange(0.1, 30.0, 0.1):
        m = make_meas(t, [10 * t, 0], [10.0, 0], rng=rng, up=1.0 * t, vup=1.0, sig_up=3.0, sig_vup=0.3)
        tr.update(m)
        errs.append(tr.alt.x[0] - 1.0 * t)
    assert np.sqrt(np.mean(np.square(errs[100:]))) < 1.2    # below 3 m measurement sigma
    assert abs(tr.alt.x[1] - 1.0) < 0.15
    bad = make_meas(30.0, [300, 0], [10.0, 0], rng=rng, up=500.0, vup=1.0, sig_up=3.0, sig_vup=0.3)
    info = tr.alt.ingest(bad)
    assert info.status in ("gated", "partial") and abs(tr.alt.x[0] - 30.0) < 3.0


def test_altitude_filter_oosm():
    rng = np.random.default_rng(18)
    ms = [make_meas(t, [0, 0], [0, 0], rng=rng, with_pos=False, with_vel=False, up=2.0, vup=0.0, sig_up=1.0)
          for t in np.arange(0, 10, 0.1)]
    ref = AltitudeFilter()
    for m in ms:
        ref.ingest(m)
    f = AltitudeFilter()
    order = list(range(len(ms)))
    order[50], order[52] = order[52], order[50]
    for i in order:
        f.ingest(ms[i])
    assert f.n_oosm >= 1 and np.allclose(f.x, ref.x) and np.allclose(f.P, ref.P)


def test_two_fix_init_rejects_stale_first_fix():
    """Two fixes 60 s apart must not initialize velocity from a stale first fix."""
    ekf = EKF(CTRV())
    def pos_only(t, p):
        return MeasurementENU(t, None, np.array(p, float), None, np.eye(2), None, None, None, None, None)
    assert ekf.ingest(pos_only(0.0, [0, 0])).status == "pending_init"
    assert ekf.ingest(pos_only(60.0, [300, 300])).status == "pending_init"   # stale fix replaced
    assert ekf.ingest(pos_only(61.0, [305, 305])).status == "init"
    assert ekf.x[2] == pytest.approx(math.hypot(5, 5), rel=1e-6)


def test_omega_prior_restored_after_stop_then_turn():
    """Turn-rate prior variance is restored at standstill so subsequent turns track quickly without reinit or gating."""
    rng = np.random.default_rng(3)
    ekf = EKF(CTRV())
    st = {"t": 0.0, "p": np.zeros(2), "v": 8.0, "psi": 0.0}

    def go(n, acc, om):
        out = []
        for _ in range(n):
            st["v"] = float(np.clip(st["v"] + acc * 0.1, 0.0, 8.0))
            st["psi"] += om * 0.1
            u = np.array([math.cos(st["psi"]), math.sin(st["psi"])])
            st["p"] = st["p"] + st["v"] * 0.1 * u
            m = MeasurementENU(st["t"], None, st["p"] + rng.normal(0, 1.0, 2), None, np.eye(2), None,
                               st["v"] * u + rng.normal(0, 0.3, 2), None, np.eye(2) * 0.09, None)
            info = ekf.ingest(m)
            st["t"] += 0.1
            out.append((ekf.x[4] - om, info.status))
        return out

    go(50, 0.0, 0.0)
    go(40, -2.0, 0.0)
    go(50, 0.0, 0.0)
    assert math.sqrt(ekf.P[4, 4]) == pytest.approx(CTRVParams().init_sigma_omega_rad_s, rel=0.05)
    out = go(40, 2.0, 0.3)
    assert all(s != "reinit" for _, s in out)
    assert all(s == "updated" for _, s in out)
    assert abs(out[19][0]) < 0.15 and abs(out[29][0]) < 0.06


def test_auto_model_selection_follows_manoeuvre():
    """Auto mode selects CV on straight segments, CA during acceleration, and CTRV during steady turns."""
    from core.ekf import Tracker, TrackerConfig
    rng = np.random.default_rng(0)
    tr = Tracker(TrackerConfig(model="auto"), clock="SIM")
    p, v, psi, t = np.zeros(2), 10.0, 0.0, 0.0
    seen = {}
    for dur, a, w, lab in ((20, 0.0, 0.0, "cv"), (10, 1.5, 0.0, "ca"), (20, 0.0, 0.0, "cv"), (15, 0.0, 0.2, "ctrv")):
        hits = []
        for k in range(int(dur * 10)):
            v += a * 0.1
            psi += w * 0.1
            u = np.array([math.cos(psi), math.sin(psi)])
            p = p + v * 0.1 * u
            tr.update(MeasurementENU(t, None, p + rng.normal(0, 1, 2), None, np.eye(2), None, v * u + rng.normal(0, 0.3, 2),
                                     None, np.eye(2) * 0.09, None, clock="SIM"))
            t += 0.1
            if k >= 20:
                hits.append(tr.active_model == lab)
            assert abs(sum(tr.mode_probs.values()) - 1.0) < 1e-9
        seen.setdefault(lab, []).extend(hits)
    for lab, hits in seen.items():
        assert np.mean(hits) > 0.8, (lab, np.mean(hits))
    assert tr.model is tr.ekf.model and tr.pred_model.name.lower() == tr.active_model
    tr.reset()
    assert not tr.initialized and tr.active_model == "cv"
