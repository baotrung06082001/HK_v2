import math

import numpy as np
import pytest

from core.geo import wrap_pi
from sim.path import Segment, build_path
from sim.scenario import Scenario, simulate
from sim.vehicle import BicycleModel, VehicleParams


# ------------------------------------------------------------------ bicycle model
def test_bicycle_limits():
    vp = VehicleParams()
    m = BicycleModel(vp)
    s = np.array([0.0, 0.0, 0.0, 5.0, 0.0])
    # step steer command is rate-limited
    s1, _ = m.step(s, 0.0, 1.0, 0.1)
    assert s1[4] == pytest.approx(vp.max_steer_rate_rad_s * 0.1)
    for _ in range(200):
        s1, _ = m.step(s1, 0.0, 1.0, 0.1)
    assert s1[4] == pytest.approx(vp.max_steer_rad)
    # accel/brake clamped; never reverses
    _, a = m.step(s, 100.0, 0.0, 0.02)
    assert a == pytest.approx(vp.max_accel_mps2)
    s2 = np.array([0.0, 0.0, 0.0, 0.01, 0.0])
    s3, a = m.step(s2, -100.0, 0.0, 0.02)
    assert s3[3] == 0.0 and a >= -vp.max_brake_mps2 - 1e-12


def test_circle_closes_with_curvature():
    """Constant steering angle delta traces a circle of radius L / tan(delta)."""
    vp = VehicleParams()
    m = BicycleModel(vp)
    delta = 0.1
    s = np.array([0.0, 0.0, 0.0, 10.0, delta])
    R = vp.wheelbase_m / math.tan(delta)
    pts = []
    for _ in range(int(2 * math.pi * R / 10.0 / 0.01)):
        s, _ = m.step(s, 0.0, delta, 0.01)
        pts.append(s[:2].copy())
    pts = np.array(pts)
    c = np.array([0.0, R])
    assert np.allclose(np.hypot(*(pts - c).T), R, atol=1e-3)


# ------------------------------------------------------------------ scenarios
def test_straight(truths):
    tr = truths["straight"]
    assert tr.dt_s == pytest.approx(0.02)
    assert np.allclose(tr.speed_mps, 20.0, atol=1e-9)
    assert np.allclose(tr.pN_m, 0.0, atol=1e-9) and np.allclose(tr.psi_rad, 0.0)
    assert tr.pE_m[-1] == pytest.approx(600.0, abs=0.5)


def test_constant_turn(truths):
    tr = truths["constant_turn"]
    mid = (tr.pE_m > 100.5) & (tr.pE_m < 180) & (tr.pN_m > 2.0) | ((tr.t_s > 12) & (tr.t_s < 35))
    w = tr.omega_rad_s[(tr.t_s > 12) & (tr.t_s < 35)]
    assert np.allclose(w, 12.0 / 80.0, rtol=0.02)                       # omega = v/R
    assert np.allclose(tr.a_lat_mps2[(tr.t_s > 12) & (tr.t_s < 35)], 144 / 80, rtol=0.02)
    assert wrap_pi(tr.psi_rad[-1] - math.radians(270.0)) == pytest.approx(0.0, abs=0.01)


def test_s_curve_returns_to_heading(truths):
    tr = truths["s_curve"]
    assert abs(wrap_pi(tr.psi_rad[-1])) < 0.01
    assert tr.omega_rad_s.max() > 0 > tr.omega_rad_s.min()              # omega changes sign


def test_stop_and_go(truths):
    tr = truths["stop_and_go"]
    still = tr.speed_mps < 0.01
    assert still.any()
    # both stops last at least 8 s and 5 s
    runs, cur = [], 0
    for s in still:
        cur = cur + 1 if s else (runs.append(cur) or 0)
    runs.append(cur)
    runs = sorted(r * tr.dt_s for r in runs)
    assert runs[-1] >= 8.0 and runs[-2] >= 5.0
    assert np.all(tr.omega_rad_s[still] == 0.0)                         # heading stays constant while stopped
    i0 = np.argmax(still)
    assert np.allclose(tr.psi_rad[i0:i0 + 200], tr.psi_rad[i0])


def test_lane_change(truths):
    tr = truths["lane_change"]
    assert tr.pN_m.max() == pytest.approx(3.5, abs=0.1)
    assert tr.pN_m[-1] == pytest.approx(0.0, abs=0.1)
    assert np.abs(tr.psi_rad).max() < 0.15


@pytest.mark.parametrize("name", ["straight", "constant_turn", "s_curve", "stop_and_go", "lane_change"])
def test_physical_limits_and_tracking(truths, scn_dir, name):
    tr = truths[name]
    scn = Scenario.from_file(scn_dir / f"{name}.yaml")
    vp = VehicleParams.from_dict(scn.vehicle)
    assert np.all(np.abs(tr.delta_rad) <= vp.max_steer_rad + 1e-12)
    assert np.all(np.abs(np.diff(tr.delta_rad)) / tr.dt_s <= vp.max_steer_rate_rad_s + 1e-9)
    assert tr.a_long_mps2.max() <= vp.max_accel_mps2 + 1e-9 and tr.a_long_mps2.min() >= -vp.max_brake_mps2 - 1e-9
    assert tr.speed_mps.min() >= 0.0 and tr.speed_mps.max() <= vp.max_speed_mps
    # tracks reference path
    path = build_path(scn.segments, scn.start_e_m, scn.start_n_m, scn.start_up_m, scn.start_psi_rad, scn.start_speed_mps)
    d = np.array([np.min(np.hypot(path.x - x, path.y - y)) for x, y in zip(tr.pE_m[::10], tr.pN_m[::10])])
    assert d.max() < 0.15
    # kinematic consistency: v = dp/dt and omega = dpsi/dt
    assert np.allclose(np.diff(tr.pE_m) / tr.dt_s, tr.vE_mps[:-1], atol=0.25 * vp.max_accel_mps2 * tr.dt_s * 10 + 0.1)
    dpsi = wrap_pi(np.diff(tr.psi_rad)) / tr.dt_s                       # heading integrates step-average turn rate
    assert np.allclose(dpsi, 0.5 * (tr.omega_rad_s[:-1] + tr.omega_rad_s[1:]), atol=0.005)
    assert np.allclose(np.diff(tr.speed_mps) / tr.dt_s, tr.a_long_mps2[:-1], atol=1e-6)


def test_determinism_and_interp(scn_dir):
    scn = Scenario.from_file(scn_dir / "s_curve.yaml")
    a, b = simulate(scn), simulate(scn)
    assert np.array_equal(a.pE_m, b.pE_m) and np.array_equal(a.psi_rad, b.psi_rad)
    # interpolation matches samples and its derivative matches velocity
    q = a.at(a.t_s[100:110])
    assert np.allclose(q["pE_m"], a.pE_m[100:110], atol=1e-9)
    t = np.array([a.t_s[500] + 0.0137])
    h = 1e-4
    num = (a.at(t + h)["pN_m"] - a.at(t - h)["pN_m"]) / (2 * h)
    assert num[0] == pytest.approx(a.at(t)["vN_mps"][0], abs=0.02)
    with pytest.raises(ValueError):
        a.at(np.array([a.t1_s + 1.0]))


def test_scenario_io_and_validation(scn_dir, tmp_path):
    scn = Scenario.from_file(scn_dir / "stop_and_go.yaml")
    for ext in (".yaml", ".json"):
        p = tmp_path / f"x{ext}"
        scn.save(p)
        assert Scenario.from_file(p).to_dict() == scn.to_dict()
    with pytest.raises(ValueError, match="unknown fields"):
        Segment.from_dict({"type": "straight", "length_m": 10, "speeed_mps": 5})
    with pytest.raises(ValueError):
        Segment(type="arc", radius_m=10.0)                              # missing angle_deg
    tight = Scenario.from_dict({"name": "t", "start": {"speed_mps": 3.0},
                                "segments": [{"type": "arc", "radius_m": 2.0, "angle_deg": 90, "speed_mps": 3.0}]})
    with pytest.raises(ValueError, match="curvature"):
        simulate(tight)
    both = {"name": "b", "start": {"psi_deg": 10.0, "bearing_deg": 80.0}, "segments": [{"type": "straight", "length_m": 5, "speed_mps": 1}]}
    with pytest.raises(ValueError):
        Scenario.from_dict(both)


def test_bearing_start_and_grade():
    scn = Scenario.from_dict({"name": "n", "start": {"bearing_deg": 0.0, "speed_mps": 10.0},     # heading North
                              "segments": [{"type": "straight", "length_m": 100, "speed_mps": 10.0, "grade": 0.05}]})
    tr = simulate(scn)
    assert tr.psi_rad[0] == pytest.approx(math.pi / 2)
    assert tr.pN_m[-1] == pytest.approx(100.0, abs=0.5) and abs(tr.pE_m[-1]) < 1e-6
    assert tr.pU_m[-1] == pytest.approx(5.0, abs=0.1)
    assert np.allclose(tr.vU_mps[5:-5], 0.5, atol=1e-6)
