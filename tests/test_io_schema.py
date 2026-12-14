import math

import numpy as np
import pytest

from core.geo import GeoFrame, Origin
from core.io_schema import (
    ALT_DATUM,
    COLUMNS,
    DT_S,
    N_ROWS,
    SCHEMA_TAG,
    VEL_FRAME,
    Measurement,
    PredictionTable,
)

ORIGIN = Origin(36.6372, 127.4897, 60.0)


@pytest.fixture(scope="module")
def frame():
    return GeoFrame(ORIGIN)


# ======================================================================== Measurement
def test_only_time_is_empty(frame):
    m = Measurement(t_meas_s=100.0)
    assert m.is_empty and m.delay_s is None
    e = m.to_enu(frame)
    assert e.pos_en is None and e.up is None and e.vel_en is None and e.vel_up is None
    assert e.R_pos_en is None and e.R_vel_en is None


def test_full_measurement(frame):
    lat, lon, alt = frame.enu_to_geodetic([100.0, -50.0, 3.0])
    m = Measurement(
        t_meas_s=10.0, t_rx_s=10.08, lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
        vN_mps=4.0, vE_mps=3.0, vD_mps=-0.5,
        sigN_m=2.0, sigE_m=1.0, sigD_m=3.0, rho_NE=0.5,
        sigvN_mps=0.4, sigvE_mps=0.2, sigvD_mps=0.6, seq=7,
    )
    assert m.has_pos_h and m.has_alt and m.has_vel_h and m.has_vel_v and not m.is_empty
    assert m.delay_s == pytest.approx(0.08)
    e = m.to_enu(frame)
    np.testing.assert_allclose(e.pos_en, [100.0, -50.0], atol=1e-3)
    assert e.up == pytest.approx(3.0, abs=1e-3)
    np.testing.assert_allclose(e.vel_en, [3.0, 4.0], atol=1e-3)  # (vE, vN), meridian convergence ~1e-5 rad
    # local Up tilts ~100 m / R ~ 1.6e-5 rad relative to origin Up
    assert e.vel_up == pytest.approx(0.5, abs=1e-4)
    # R ordered as (E, N) with cov = rho * sigE * sigN
    np.testing.assert_allclose(e.R_pos_en, [[1.0, 1.0], [1.0, 4.0]])
    np.testing.assert_allclose(e.R_vel_en, np.diag([0.04, 0.16]))
    assert e.sigma_up == 3.0 and e.sigma_vel_up == 0.6 and e.seq == 7


def test_position_only_without_alt(frame):
    lat, lon, _ = frame.enu_to_geodetic([500.0, 200.0, 0.0])
    e = Measurement(t_meas_s=1.0, lat_deg=float(lat), lon_deg=float(lon)).to_enu(frame)
    np.testing.assert_allclose(e.pos_en, [500.0, 200.0], atol=1e-2)
    assert e.up is None and e.vel_en is None


def test_velocity_only(frame):
    e = Measurement(t_meas_s=1.0, vN_mps=1.0, vE_mps=2.0).to_enu(frame)
    assert e.pos_en is None
    np.testing.assert_allclose(e.vel_en, [2.0, 1.0])
    assert e.vel_up is None


def test_altitude_only(frame):
    e = Measurement(t_meas_s=1.0, alt_amsl_m=75.0, vD_mps=1.0).to_enu(frame)
    assert e.pos_en is None and e.vel_en is None
    assert e.up == pytest.approx(15.0) and e.vel_up == pytest.approx(-1.0)


@pytest.mark.parametrize("kwargs", [
    dict(lat_deg=36.6),                       # missing lon
    dict(vE_mps=1.0),                         # missing vN
    dict(sigN_m=1.0),                         # missing sigE
    dict(sigvE_mps=0.1),                      # missing sigvN
    dict(sigN_m=0.0, sigE_m=1.0),             # sigma must be > 0
    dict(sigD_m=-1.0),
    dict(vN_mps=math.nan, vE_mps=0.0),        # NaN
    dict(lat_deg=95.0, lon_deg=0.0),
    dict(lat_deg=0.0, lon_deg=200.0),
    dict(rho_NE=1.0),
])
def test_invalid_measurement(kwargs):
    with pytest.raises(ValueError):
        Measurement(t_meas_s=0.0, **kwargs)


def test_invalid_time():
    with pytest.raises(ValueError):
        Measurement(t_meas_s=math.inf)


def test_measurement_is_frozen():
    m = Measurement(t_meas_s=0.0)
    with pytest.raises(Exception):
        m.t_meas_s = 1.0  # type: ignore[misc]


# ===================================================================== PredictionTable
def _enu_table(t_ref=1000.0):
    t = PredictionTable.time_grid(t_ref)
    k = np.arange(1, N_ROWS + 1)
    p = np.column_stack([10.0 * t - 10.0 * t_ref, 200.0 + 2.0 * k, 0.1 * k])
    v = np.column_stack([np.full(N_ROWS, 10.0), np.full(N_ROWS, 4.0), np.full(N_ROWS, 0.2)])
    sp = np.column_stack([0.5 + 0.1 * k, 0.6 + 0.2 * k, 0.3 + 0.05 * k])   # (E, N, U)
    sv = np.column_stack([0.1 + 0.01 * k, 0.2 + 0.01 * k, 0.05 + 0.0 * k])
    return t, p, v, sp, sv


def test_time_grid():
    t = PredictionTable.time_grid(50.0)
    assert t.shape == (N_ROWS,) == (120,)
    assert t[0] == pytest.approx(50.0 + DT_S) and t[-1] == pytest.approx(110.0)
    np.testing.assert_allclose(np.diff(t), DT_S)


def test_from_enu_to_enu_roundtrip(frame):
    t, p, v, sp, sv = _enu_table()
    tab = PredictionTable.from_enu(t, p, v, sp, sv, frame, t_ref_s=1000.0, model="CTRV")
    assert len(tab) == 120
    p2, v2, sp2, sv2 = tab.to_enu(frame)
    assert np.max(np.linalg.norm(p2 - p, axis=1)) < 1e-3
    np.testing.assert_allclose(v2, v, atol=1e-9)
    np.testing.assert_array_equal(sp2, sp)
    np.testing.assert_array_equal(sv2, sv)
    # sigmas swap axes: sigN = sig_N(ENU), sigE = sig_E, sigD = sig_U
    np.testing.assert_array_equal(tab.sigN_m, sp[:, 1])
    np.testing.assert_array_equal(tab.sigE_m, sp[:, 0])
    np.testing.assert_array_equal(tab.sigD_m, sp[:, 2])
    # NED velocity: upward (vU > 0) maps to vD < 0
    assert np.all(tab.vD_mps < 0)
    np.testing.assert_allclose(tab.vN_mps, 4.0, atol=1e-3)
    np.testing.assert_allclose(tab.vE_mps, 10.0, atol=1e-3)


def test_csv_roundtrip_exact(frame, tmp_path):
    t, p, v, sp, sv = _enu_table(t_ref=1.4e9)  # realistic GPST magnitude
    tab = PredictionTable.from_enu(t, p, v, sp, sv, frame, t_ref_s=1.4e9, clock="GPST", model="CTRV")
    path = tmp_path / "pred.csv"
    tab.to_csv(path)
    lines = path.read_text().splitlines()
    assert f"# schema={SCHEMA_TAG}" in lines
    assert f"# vel_frame={VEL_FRAME}" in lines and VEL_FRAME == "NED"
    assert f"# alt_datum={ALT_DATUM}" in lines and ALT_DATUM == "AMSL"
    assert "# clock=GPST" in lines
    assert lines[6] == ",".join(COLUMNS)
    assert len(lines) == 6 + 1 + 120
    back = PredictionTable.from_csv(path)
    for c in COLUMNS:
        np.testing.assert_array_equal(getattr(back, c), getattr(tab, c))
    assert back.t_ref_s == 1.4e9 and back.clock == "GPST" and back.model == "CTRV"


def test_dataframe_roundtrip(frame):
    pytest.importorskip("pandas")
    t, p, v, sp, sv = _enu_table()
    tab = PredictionTable.from_enu(t, p, v, sp, sv, frame, t_ref_s=1000.0)
    df = tab.to_dataframe()
    assert tuple(df.columns) == COLUMNS and len(df) == 120
    back = PredictionTable.from_dataframe(df, t_ref_s=1000.0)
    np.testing.assert_array_equal(back.lat_deg, tab.lat_deg)
    with pytest.raises(ValueError):
        PredictionTable.from_dataframe(df.drop(columns=["vD_mps"]))


def test_csv_rejects_bad_schema(frame, tmp_path):
    t, p, v, sp, sv = _enu_table()
    tab = PredictionTable.from_enu(t, p, v, sp, sv, frame, t_ref_s=1000.0)
    path = tmp_path / "pred.csv"
    tab.to_csv(path)
    txt = path.read_text()
    bad = tmp_path / "bad.csv"
    bad.write_text(txt.replace(SCHEMA_TAG, "drone_chase.prediction/999"))
    with pytest.raises(ValueError):
        PredictionTable.from_csv(bad)
    bad.write_text(txt.replace("vD_mps", "vU_mps"))
    with pytest.raises(ValueError):
        PredictionTable.from_csv(bad)


def _cols(n=3, **override):
    d = {c: np.ones(n) for c in COLUMNS}
    d["t_s"] = np.arange(1.0, n + 1.0)
    d.update(override)
    return d


@pytest.mark.parametrize("override", [
    dict(t_s=np.array([1.0, 1.0, 2.0])),           # not strictly increasing
    dict(sigN_m=np.array([1.0, -1.0, 1.0])),       # negative sigma
    dict(vN_mps=np.array([1.0, np.nan, 1.0])),     # NaN
    dict(lat_deg=np.ones(2)),                      # length mismatch
    dict(lon_deg=np.ones((3, 1))),                 # not 1-D
])
def test_table_validation(override):
    with pytest.raises(ValueError):
        PredictionTable(**_cols(**override))
