import json
import math

import numpy as np
import pytest

from sim.dataset import generate_dataset, generate_from_truth, load_dataset
from sim.link import MEAS_COLUMNS
from sim.replay import MeasurementStream, load_measurements_csv, load_truth_csv
from sim.scenario import Scenario

ENU_HEADER = "# schema=drone_chase.isac_meas/1\n# clock=SIM\n# frame=enu\n"


# ------------------------------------------------------------------ dataset
def test_dataset_roundtrip_hash_and_metadata(frame, make_link, scn_dir, tmp_path):
    scn, cfg = Scenario.from_file(scn_dir / "s_curve.yaml"), make_link()
    a = generate_dataset(scn, cfg, frame, tmp_path / "a")
    b = generate_dataset(scn, cfg, frame, tmp_path / "b")
    for k in ("truth", "meas"):                                               # identical seed yields byte-identical files
        assert a.meta["files"][k]["sha256"] == b.meta["files"][k]["sha256"]
    back = load_dataset(tmp_path / "a", frame=frame)
    assert all(np.array_equal(getattr(a.truth, c), getattr(back.truth, c)) for c in ("t_s", "pE_m", "psi_rad", "delta_rad"))
    assert list(a.link.measurements) == list(back.stream)                   # exact CSV round-trip
    assert a.epochs.equals(back.epochs) or np.allclose(a.epochs.to_numpy(float), back.epochs.to_numpy(float), equal_nan=True)

    m = json.loads(a.paths["meta"].read_text(encoding="utf-8"))
    assert m["schema"] == "drone_chase.dataset/1" and m["seed"] == scn.seed and m["clock"] == "SIM"
    assert m["origin"]["alt_m"] == frame.origin.alt_m and m["alt_datum"] == "AMSL"
    assert set(m["columns"]["meas"]) == set(a.epochs.columns) and all(m["columns"]["meas"].values())
    assert m["stats"]["link"]["n_delivered"] == len(a.link.measurements)
    assert m["scenario"]["segments"][0]["type"] == "straight" and m["link"]["rate_hz"] == cfg.rate_hz

    seed2 = generate_dataset(scn, cfg, frame, tmp_path / "c", name="alt", seed=99)
    assert seed2.meta["files"]["meas"]["sha256"] != a.meta["files"]["meas"]["sha256"]
    assert set(MEAS_COLUMNS) <= set(a.epochs.columns)

    a.paths["meas"].write_text(a.paths["meas"].read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_dataset(tmp_path / "a", frame=frame)


def test_meas_csv_keeps_only_delivered_rows(frame, make_link, scn_dir, tmp_path):
    ds = generate_dataset(Scenario.from_file(scn_dir / "stop_and_go.yaml"), make_link(), frame, tmp_path)
    assert (ds.epochs.status != 0).any()
    stream = load_measurements_csv(ds.paths["meas"], frame)
    assert len(stream) == (ds.epochs.status == 0).sum()


# ------------------------------------------------------------------ external ENU CSV
def test_matlab_enu_measurement_csv(frame, tmp_path):
    p = tmp_path / "isac.csv"
    p.write_text(ENU_HEADER +
                 "t_meas_s,t_rx_s,pE_m,pN_m,pU_m,vE_mps,vN_mps,vU_mps,sigE_m,sigN_m,sigU_m,rho_NE,sigvE_mps,sigvN_mps,sigvU_mps\n"
                 "1.0,1.30,100.0,50.0,1.5,10.0,2.0,0.1,1.0,3.0,2.0,-0.4,0.3,0.4,0.2\n"
                 "1.1,1.15,101.0,50.2,,,,,1.0,3.0,,,,,\n"          # missing altitude, velocity, velocity sigma, and rho
                 "1.2,,102.0,50.4,1.4,10.0,2.0,0.0,1.0,3.0,2.0,0.0,0.3,0.4,0.2\n"      # missing t_rx defaults to t_meas
                 , encoding="utf-8")
    s = load_measurements_csv(p, frame)
    ms = list(s)
    assert [m.seq for m in ms] == [1, 2, 0]                              # sorted by arrival time: 1.15, 1.20, 1.30
    m0 = ms[2].to_enu(frame)
    assert np.allclose(m0.pos_en, [100.0, 50.0], atol=1e-6) and m0.up == pytest.approx(1.5, abs=1e-6)
    assert np.allclose(m0.vel_en, [10.0, 2.0], atol=1e-6) and m0.vel_up == pytest.approx(0.1, abs=1e-6)
    assert m0.R_pos_en[0, 1] == pytest.approx(-0.4 * 1.0 * 3.0) and m0.sigma_up == 2.0
    m1 = ms[0]
    assert m1.alt_amsl_m is None and not m1.has_vel_h and m1.sigvN_mps is None and m1.rho_NE == 0.0 and m1.sigN_m == 3.0
    assert ms[1].t_rx_s is None and ms[1].delay_s is None
    with pytest.raises(ValueError, match="frame"):
        load_measurements_csv(p)


def test_geodetic_csv_and_bad_files(frame, tmp_path):
    p = tmp_path / "g.csv"
    p.write_text("# schema=drone_chase.isac_meas/1\nt_meas_s,lat_deg,lon_deg,sigN_m,sigE_m\n0.0,36.6372,127.4897,2.0,1.0\n", encoding="utf-8")
    m = list(load_measurements_csv(p))[0]
    assert m.lat_deg == 36.6372 and m.sigE_m == 1.0 and not m.has_alt and m.clock == "SIM"
    bad = tmp_path / "bad.csv"
    bad.write_text("# schema=other/1\nt_meas_s,lat_deg,lon_deg\n0,1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_measurements_csv(bad)
    nocols = tmp_path / "nc.csv"
    nocols.write_text("t_meas_s,foo\n0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lat_deg"):
        load_measurements_csv(nocols)


def test_matlab_truth_csv_circle_and_stop(tmp_path):
    R, v = 50.0, 10.0
    w = v / R
    t = np.arange(0.0, 40.0, 0.1).tolist()

    def arc(ti):                                    # arc length s(t): 10 m/s then cosine taper to stop in [25, 28] s
        if ti < 25.0:
            return v * ti
        if ti < 28.0:
            u = ti - 25.0
            return v * 25.0 + 5.0 * u + (15.0 / math.pi) * math.sin(math.pi * u / 3.0)
        return v * 25.0 + 15.0

    rows = ["# schema=drone_chase.truth/1\nt_s,pE_m,pN_m"]
    for ti in t:
        th = arc(ti) / R
        rows.append(f"{ti!r},{(R * math.sin(th))!r},{(R * (1 - math.cos(th)))!r}")
    p = tmp_path / "t.csv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    tr = load_truth_csv(p, dt_s=0.02)
    assert tr.dt_s == pytest.approx(0.02) and tr.t1_s == pytest.approx(t[-1], abs=0.02)
    mid = (tr.t_s > 3) & (tr.t_s < 23)
    assert np.allclose(tr.speed_mps[mid], v, atol=0.05) and np.allclose(tr.omega_rad_s[mid], w, atol=0.01)
    assert np.allclose(tr.a_lat_mps2[mid], v * w, atol=0.15)
    still = tr.t_s > 30.0
    assert np.allclose(tr.psi_rad[still], tr.psi_rad[still][0]) and np.all(tr.omega_rad_s[still] == 0.0)   # heading holds steady when stopped
    assert np.all(np.abs(np.diff(np.unwrap(tr.psi_rad))) < 0.02)
    p2 = tmp_path / "bad.csv"
    p2.write_text("t_s,pE_m\n0,0\n1,1\n2,2\n3,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pN_m"):
        load_truth_csv(p2)
    p3 = tmp_path / "nonmono.csv"
    p3.write_text("t_s,pE_m,pN_m\n0,0,0\n1,1,0\n1,2,0\n3,3,0\n4,4,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_truth_csv(p3)


def test_external_truth_through_same_pipeline(frame, make_link, tmp_path):
    t = np.arange(0.0, 40.0, 0.1).tolist()
    p = tmp_path / "ext.csv"
    p.write_text("t_s,pE_m,pN_m,vE_mps,vN_mps\n" + "\n".join(f"{x!r},{(12 * x)!r},{(0.3 * x)!r},12.0,0.3" for x in t) + "\n", encoding="utf-8")
    tr = load_truth_csv(p)
    ds = generate_from_truth(tr, make_link(), frame, tmp_path / "o", name="ext", seed=4)
    back = load_dataset(tmp_path / "o", frame=frame)
    assert len(back.stream) == len(ds.link.measurements) > 100
    assert back.meta["scenario"]["source"] == "external truth CSV"


# ------------------------------------------------------------------ MeasurementStream
def test_stream_pop_until_order_and_reset(frame, make_link, truths):
    from sim.link import run_link
    cfg = make_link(delay={"base_s": 0.05, "jitter_mean_s": 0.3, "spike_prob": 0.0}, rate_hz=20.0)
    s = MeasurementStream.from_link(run_link(truths["straight"], cfg, frame, 3))
    t0, t1 = s.time_span_s
    got, t = [], t0 - 1.0
    while not s.exhausted:
        t += 0.25
        batch = s.pop_until(t)
        assert all(m.t_rx_s <= t for m in batch)
        got.extend(batch)
    assert len(got) == len(s) and [m.t_rx_s for m in got] == sorted(m.t_rx_s for m in got) and t >= t1
    assert s.pop_until(1e9) == []
    s.reset()
    assert len(s.pop_until(1e9)) == len(s)
