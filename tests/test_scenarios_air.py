import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sim.path import Segment
from sim.scenario import Scenario, extend_scenario, random_speed_cap, simulate

ROOT = Path(__file__).resolve().parents[1]
R_ZONE = 300.0
SPEED_RANDOM = ("air_approach_glide", "air_intercept_final", "air_weave_in", "air_flyover_orbit",
                "air_flyover_uturn", "air_glide_weave_goaround")
# name: (BS pass count, (U min, U max) m, U at first BS pass)
DESIGN = {
    "air_approach_glide": (1, (53.0, 101.5), 53.2),
    "air_intercept_final": (1, (68.5, 109.0), 68.8),
    "air_weave_in": (1, (100.0, 100.0), 100.0),
    "air_flyover_orbit": (3, (100.0, 100.0), 100.0),
    "air_flyover_uturn": (2, (100.0, 100.0), 100.0),
    "air_glide_weave_goaround": (1, (52.0, 111.0), 52.5),
    "air_glide_speed_change": (1, (53.0, 101.5), 53.2),
}


@pytest.fixture(scope="module")
def session():
    from gui.session import Session
    s = Session(ROOT)
    yield s
    s.close()


def _passes(r):
    near = r < 5.0
    return np.flatnonzero(near[1:] & ~near[:-1]) + 1


@pytest.mark.parametrize("name", list(DESIGN))
def test_air_scenario_geometry_via_gui(session, name):
    session.load_scenario(session.list_scenarios()[name], 1)
    t = session.truth
    r = np.hypot(t.pE_m, t.pN_m)
    n_pass, (u_lo, u_hi), u_bs = DESIGN[name]
    assert r[0] == pytest.approx(1200.0, abs=1e-6) and t.pU_m[0] == pytest.approx(100.0, abs=1e-6)
    ps = _passes(r)
    assert len(ps) == n_pass
    assert t.pU_m[ps[0]] == pytest.approx(u_bs, abs=1.0)
    inz = np.flatnonzero(r <= R_ZONE)
    assert r[inz[0]:inz[-1] + 1].max() <= R_ZONE + 1.0                     # once inside zone, stays inside until final exit
    assert u_lo - 0.5 <= t.pU_m.min() and t.pU_m.max() <= u_hi + 0.5
    bank = np.degrees(np.arctan(np.abs(t.speed_mps * t.omega_rad_s) / 9.81))
    assert bank.max() <= 15.0
    dt = float(t.t_s[1] - t.t_s[0])
    assert np.abs(np.gradient(t.speed_mps, dt))[5:].max() <= 1.0          # smooth airspeed transitions
    assert t.speed_mps.max() <= 14.0 + 1e-6                                 # GUI v_max cap
    if name in SPEED_RANDOM:
        v = t.speed_mps[int(10.0 / dt):]                                    # skip first 10 s (starts at 14 m/s)
        assert 10.0 - 0.1 <= v.min() and v.max() <= 14.0 + 1e-6
        assert v.max() - v.min() >= 2.0                                    # speed genuinely varies


def test_intercept_heading_offset_and_alignment(session):
    session.load_scenario(session.list_scenarios()["air_intercept_final"], 1)
    t = session.truth
    assert math.degrees(t.psi_rad[0]) == pytest.approx(-150.0, abs=0.5)    # 180 deg + 30 deg heading offset
    i = int(np.argmin(np.hypot(t.pE_m, t.pN_m)))
    psi_bs = math.atan2(-t.pN_m[i - 500], -t.pE_m[i - 500])                # 10 s before BS: aimed directly at BS
    assert abs(math.remainder(t.psi_rad[i - 500] - psi_bs, 2 * math.pi)) < math.radians(1.0)


def test_random_speed_depends_on_gui_seed(session):
    L = session.list_scenarios()["air_weave_in"]
    session.load_scenario(L, 1); v1 = session.truth.speed_mps.copy()
    session.load_scenario(L, 1); v1b = session.truth.speed_mps.copy()
    session.load_scenario(L, 2); v2 = session.truth.speed_mps.copy()
    assert np.array_equal(v1, v1b)
    n = min(len(v1), len(v2))
    assert np.abs(v1[:n] - v2[:n]).max() > 1.0


def test_speed_change_scenario_is_deterministic(session):
    L = session.list_scenarios()["air_glide_speed_change"]
    session.load_scenario(L, 1); v1 = session.truth.speed_mps.copy()
    session.load_scenario(L, 2); v2 = session.truth.speed_mps.copy()
    assert np.array_equal(v1, v2)
    assert v1.min() == pytest.approx(10.0, abs=0.1)                         # 14 -> 10 m/s on descent, 18 m/s clamped to 14


def test_gui_and_ros_scenario_node_build_same_truth(session):
    """ROS scenario_node produces the same truth trajectory as the GUI for identical spawn, heading, speed cap, and seed."""
    rclpy = pytest.importorskip("rclpy")  # noqa: F841
    from ros2_nodes.scenario_node import build_scenario, find_scenario
    name, seed = "air_flyover_uturn", 5
    session.load_scenario(session.list_scenarios()[name], seed)
    g = session.truth
    scn = replace(build_scenario(find_scenario(name), (1200.0, 0.0, 100.0), 180.0, 14.0), seed=seed)
    r = simulate(scn)
    n = min(len(g), len(r))
    assert np.allclose(g.pE_m[:n], r.pE_m[:n]) and np.allclose(g.speed_mps[:n], r.speed_mps[:n])


# ---------------------------------------------------------------- speed_random unit tests
def test_random_speed_cap_bounds_smooth_prefix_stable():
    cfg = {"min_mps": 10.0, "max_mps": 14.0, "knot_spacing_s": 15.0}
    s = np.arange(0.0, 3000.0, 0.1)
    v = random_speed_cap(s, cfg, 3)
    assert v.min() >= 10.0 and v.max() <= 14.0 and v.max() - v.min() > 2.0
    dvds = np.abs(np.diff(v) / 0.1)
    assert (14.0 * dvds).max() <= 14.0 * math.pi * 4.0 / (2 * 15.0 * 12.0) + 1e-6   # |dv/dt| <= v * pi * dv / (2 * ds)
    v_long = random_speed_cap(np.arange(0.0, 6000.0, 0.1), cfg, 3)
    assert np.array_equal(v_long[:len(v)], v)                                     # extending path leaves prefix unchanged
    assert np.array_equal(random_speed_cap(s, {**cfg, "seed": 9}, 3), random_speed_cap(s, {**cfg, "seed": 9}, 4))


def test_speed_random_validation_and_roundtrip(tmp_path):
    segs = [Segment(type="straight", length_m=500.0, speed_mps=14.0)]
    with pytest.raises(ValueError):
        Scenario(name="x", segments=segs, speed_random={"min_mps": 14.0, "max_mps": 10.0})
    with pytest.raises(ValueError):
        Scenario(name="x", segments=segs, speed_random={"min_mps": 10.0, "max_mps": 14.0, "foo": 1})
    scn = Scenario(name="x", segments=segs, speed_random={"min_mps": 10.0, "max_mps": 14.0},
                   start_heading_offset_deg=30.0)
    p = tmp_path / "x.yaml"
    scn.save(p)
    back = Scenario.from_file(p)
    assert back.speed_random == scn.speed_random and back.start_heading_offset_deg == 30.0


def test_extend_keeps_random_speed_running():
    scn = Scenario(name="x", segments=[Segment(type="straight", length_m=400.0, speed_mps=14.0)],
                   start_speed_mps=14.0, speed_random={"min_mps": 10.0, "max_mps": 14.0}, seed=2)
    tr = simulate(scn)
    ext = extend_scenario(scn, tr, 120.0)
    assert ext.segments[-1].speed_mps == 14.0                 # does not lock to terminal speed
    tr2 = simulate(ext)
    v = tr2.speed_mps[int(30.0 / scn.dt_s):]
    assert v.min() >= 9.9 and v.max() - v.min() > 1.0
