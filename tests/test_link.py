import math

import numpy as np
import pytest

from sim.link import polar_sigmas, run_link, snr_db
from sim.link_config import LinkConfig
from sim.scenario import Scenario, simulate
from tests.conftest import ZERO_BIAS

NO_LOSS = {"p_random": 0.0, "burst": {"p_gb": 0.0}, "snr_min_db": -100.0, "p_missing_vel": 0.0, "p_missing_alt": 0.0}


def _diag_truth(psi_deg, e0, n0, length=300.0, v=15.0):
    return simulate(Scenario.from_dict({
        "name": "diag", "start": {"e_m": e0, "n_m": n0, "psi_deg": psi_deg, "speed_mps": v},
        "segments": [{"type": "straight", "length_m": length, "speed_mps": v}]}))


# --- Geometry and sigma ---
def test_sigma_vs_range_and_fixed_mode():
    cfg = LinkConfig()
    r = np.array([50.0, 100.0, 200.0, 400.0, 800.0])
    s = polar_sigmas(r, cfg.noise)
    for k in ("r", "az", "el", "vr", "vt"):
        assert np.all(np.diff(s[k]) >= 0) and s[k][-1] > s[k][0], k              # noise grows with range (floor may flatten near range)
    assert snr_db(np.array([100.0]), cfg.noise)[0] == pytest.approx(35.0)
    assert snr_db(np.array([200.0]), cfg.noise)[0] == pytest.approx(35.0 - 40 * math.log10(2))
    fx = polar_sigmas(r, LinkConfig.from_dict({"noise": {"mode": "fixed", "sigma_r_m": 0.7}}).noise)
    assert np.allclose(fx["r"], 0.7) and np.allclose(fx["az"], fx["az"][0])


def test_covariance_is_anisotropic_and_position_dependent(frame, make_link):
    cfg = make_link(bias=ZERO_BIAS, drop=NO_LOSS, station={"e_m": 0.0, "n_m": 0.0, "up_m": 0.0})
    # target on NE diagonal: cross-range error dominates, yielding strong negative E-N correlation
    diag = run_link(_diag_truth(45.0, 200.0, 200.0), cfg, frame, 1).measurements
    assert np.median([m.rho_NE for m in diag]) < -0.9
    # target due East: cross-range is N, sig_N >> sig_E, correlation approx 0
    east = run_link(_diag_truth(0.0, 200.0, 0.0), cfg, frame, 1).measurements
    assert np.median([m.sigN_m / m.sigE_m for m in east]) > 5.0
    # rho is computed at measured angle and fluctuates around 0 when sig_E << sig_N; check median
    assert np.median(np.abs([m.rho_NE for m in east])) < 0.1
    # sigma varies with target position
    assert east[-1].sigN_m > 1.5 * east[0].sigN_m


# --- Statistical consistency and frame conversion ---
def test_statistical_consistency_nees(frame, make_link, truths):
    cfg = make_link(bias=ZERO_BIAS, drop=NO_LOSS, rate_hz=20.0,
                    noise={"report_sigma_floor_r_m": 0.0, "report_sigma_floor_ang_deg": 0.0})
    nees, ev, nv = [], [], []
    for seed in range(8):
        res = run_link(truths["straight"], cfg, frame, seed)
        d = res.epochs.set_index("seq")
        for m in res.measurements:
            me, row = m.to_enu(frame), d.loc[m.seq]
            e = me.pos_en - np.array([row.true_pE_m, row.true_pN_m])
            nees.append(e @ np.linalg.solve(me.R_pos_en, e))
            ev.append((me.vel_en - np.array([row.true_vE_mps, row.true_vN_mps])) / np.sqrt(np.diag(me.R_vel_en)))
    nees, ev = np.array(nees), np.array(ev)
    assert nees.size > 4000
    assert nees.mean() == pytest.approx(2.0, abs=0.12)                         # 2-DOF position NEES
    assert np.var(ev, axis=0) == pytest.approx([1.0, 1.0], abs=0.1)            # calibrated marginal velocity sigmas


def _mean_nees(res, frame):
    d, out = res.epochs.set_index("seq"), []
    for m in res.measurements:
        me, row = m.to_enu(frame), d.loc[m.seq]
        e = me.pos_en - np.array([row.true_pE_m, row.true_pN_m])
        out.append(e @ np.linalg.solve(me.R_pos_en, e))
    return float(np.mean(out))


def test_bias_needs_report_floor(frame, make_link, truths):
    """Reporting a sigma floor restores NEES near 2 under calibration bias without altering actual noise."""
    naive = make_link(noise={"report_sigma_floor_r_m": 0.0, "report_sigma_floor_ang_deg": 0.0}, drop=NO_LOSS)
    aware = make_link(drop=NO_LOSS)                                              # link_default.yaml: 0.5 m / 0.1 deg floor
    n_naive = np.mean([_mean_nees(run_link(truths["straight"], naive, frame, s), frame) for s in range(6)])
    n_aware = np.mean([_mean_nees(run_link(truths["straight"], aware, frame, s), frame) for s in range(6)])
    assert n_naive > 10.0 and 1.0 < n_aware < 3.0
    a, b = run_link(truths["straight"], naive, frame, 2), run_link(truths["straight"], aware, frame, 2)
    assert np.array_equal(a.epochs.lat_deg, b.epochs.lat_deg)                    # same seed produces identical measurement values
    assert (b.epochs.sigE_m >= a.epochs.sigE_m).all() and (b.epochs.sigE_m > a.epochs.sigE_m).any()


def test_noise_free_roundtrip_ned_enu(frame, make_link, truths):
    tiny = {"mode": "fixed", "sigma_r_m": 1e-8, "sigma_az_deg": 1e-9, "sigma_el_deg": 1e-9,
            "sigma_vr_mps": 1e-8, "sigma_vt_mps": 1e-8}
    cfg = make_link(noise=tiny, bias=ZERO_BIAS, drop=NO_LOSS)
    res = run_link(truths["s_curve"], cfg, frame, 3)
    d = res.epochs.set_index("seq")
    for m in res.measurements:
        me, row = m.to_enu(frame), d.loc[m.seq]
        assert np.allclose(me.pos_en, [row.true_pE_m, row.true_pN_m], atol=1e-4)
        assert me.up == pytest.approx(row.true_pU_m, abs=1e-3)
        assert np.allclose(me.vel_en, [row.true_vE_mps, row.true_vN_mps], atol=1e-4)   # includes meridian convergence
        assert me.vel_up == pytest.approx(row.true_vU_mps, abs=1e-4)


# --- Reproducibility and RNG stream independence ---
def test_reproducible_and_independent_streams(frame, make_link, truths):
    cfg = make_link()
    a, b = run_link(truths["s_curve"], cfg, frame, 7), run_link(truths["s_curve"], cfg, frame, 7)
    assert a.measurements == b.measurements and a.epochs.equals(b.epochs)
    assert run_link(truths["s_curve"], cfg, frame, 8).measurements != a.measurements
    # changing drop rate must not alter noise on surviving measurements
    c = run_link(truths["s_curve"], make_link(drop={"p_random": 0.30}), frame, 7)
    common = {m.seq: m for m in a.measurements} .keys() & {m.seq: m for m in c.measurements}.keys()
    ma, mc = {m.seq: m for m in a.measurements}, {m.seq: m for m in c.measurements}
    assert len(common) > 100 and all(ma[s] == mc[s] for s in common)


# --- Delay, clock, and arrival ordering ---
def test_delay_clock_and_out_of_sequence(frame, make_link, truths):
    cfg = make_link(drop=NO_LOSS, delay={"base_s": 0.05, "jitter_mean_s": 0.0, "spike_prob": 0.0},
                    clock={"offset_s": 0.1, "drift_ppm": 0.0}, epoch_jitter_s=0.0)
    res = run_link(truths["straight"], cfg, frame, 1)
    e = res.epochs
    assert np.allclose(e.t_rx_s - e.t_true_s, 0.05) and np.allclose(e.t_meas_s - e.t_true_s, 0.1)
    assert res.stats()["n_out_of_sequence"] == 0
    # +eps clock offset shifts apparent target position by ~v * eps along track
    cfg2 = make_link(drop=NO_LOSS, delay={"jitter_mean_s": 0.3, "spike_prob": 0.05, "spike_s": 0.6}, rate_hz=20.0)
    res2 = run_link(truths["straight"], cfg2, frame, 2)
    t_rx = [m.t_rx_s for m in res2.measurements]
    assert t_rx == sorted(t_rx) and res2.stats()["n_out_of_sequence"] > 5
    assert all(m.delay_s is not None and m.delay_s != 0 for m in res2.measurements)


def test_clock_drift_and_random_walk(frame, make_link, truths):
    res = run_link(truths["straight"], make_link(drop=NO_LOSS, clock={"offset_s": 0.0, "drift_ppm": 1000.0}), frame, 1)
    e = res.epochs
    assert np.allclose(e.clock_eps_s, 1e-3 * (e.t_true_s - e.t_true_s.iloc[0]))
    rw = run_link(truths["straight"], make_link(drop=NO_LOSS, clock={"offset_s": 0.0, "drift_ppm": 0.0,
                                                                     "rw_sigma_s_per_sqrt_s": 0.01}), frame, 1).epochs
    assert rw.clock_eps_s.iloc[0] == 0.0 and rw.clock_eps_s.std() > 0.005


# --- Packet loss ---
def _status(res):
    return res.epochs.set_index("seq")


def test_blackout_coverage_and_snr_loss(frame, make_link, truths):
    tr = truths["straight"]
    cfg = make_link(drop={**NO_LOSS, "blackout_times_s": [[10.0, 12.0]],
                          "blackout_zones": [{"shape": "circle", "e_m": 450.0, "n_m": 0.0, "radius_m": 30.0}]}, rate_hz=20.0)
    d = run_link(tr, cfg, frame, 1).epochs
    in_time = (d.t_true_s >= 10) & (d.t_true_s <= 12)
    in_zone = np.hypot(d.true_pE_m - 450, d.true_pN_m) <= 30
    assert (d.status[in_time | in_zone] == 4).all() and (d.status[~(in_time | in_zone)] == 0).all()
    assert in_time.sum() >= 40 and in_zone.sum() >= 20

    far = run_link(tr, make_link(drop={**NO_LOSS, "max_range_m": 300.0}), frame, 1).epochs
    assert ((far.r_m > 300) == (far.status == 3)).all() and (far.status == 3).any()

    sec = run_link(tr, make_link(drop={**NO_LOSS, "az_center_deg": 90.0, "az_halfwidth_deg": 30.0}), frame, 1).epochs
    outside = np.abs(np.degrees(sec.az_rad) - 90.0) > 30.0
    assert (sec.status[outside] == 3).all() and (sec.status[~outside] == 0).all()

    snr = run_link(tr, make_link(drop={**NO_LOSS, "snr_min_db": 10.0}), frame, 1).epochs
    assert ((snr.snr_db < 10.0) == (snr.status == 5)).all() and (snr.status == 5).any()


def test_random_and_burst_loss_statistics(frame, make_link, truths):
    cfg = make_link(drop={**NO_LOSS, "p_random": 0.2}, rate_hz=20.0)
    lost = np.concatenate([(run_link(truths["s_curve"], cfg, frame, s).epochs.status == 1) for s in range(4)])
    assert lost.mean() == pytest.approx(0.2, abs=0.03)

    cfg_b = make_link(drop={**NO_LOSS, "burst": {"p_gb": 0.05, "p_bg": 0.2, "p_loss_bad": 1.0}}, rate_hz=20.0)
    runs, ratio = [], []
    for s in range(6):
        st = (run_link(truths["s_curve"], cfg_b, frame, s).epochs.status == 2).to_numpy()
        ratio.append(st.mean())
        n = 0
        for x in st:
            n = n + 1 if x else (runs.append(n) if n else None) or 0
    assert np.mean(ratio) == pytest.approx(0.05 / 0.25, abs=0.07)               # P(bad) = p_gb / (p_gb + p_bg)
    assert np.mean(runs) > 3.0                                                  # bursty drops rather than isolated


def test_missing_components_and_validity(frame, make_link, truths):
    cfg = make_link(drop={**NO_LOSS, "p_missing_vel": 0.5, "p_missing_alt": 0.5}, rate_hz=20.0)
    ms = run_link(truths["s_curve"], cfg, frame, 5).measurements
    nov = [m for m in ms if not m.has_vel_h]
    assert 0.3 < len(nov) / len(ms) < 0.7
    assert all(m.vD_mps is None and m.sigvN_mps is None and m.sigvE_mps is None for m in nov)
    assert any(not m.has_alt for m in ms) and all(m.has_pos_h for m in ms)
    for m in ms:                                                                 # to_enu handles missing fields cleanly
        me = m.to_enu(frame)
        assert (me.vel_en is None) == (not m.has_vel_h) and (me.up is None) == (not m.has_alt)
