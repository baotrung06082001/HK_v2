import math
from dataclasses import replace

import numpy as np
import pytest

cp = pytest.importorskip("cvxpy")

from core.planner import (achievable_velocity, drag_accel, STATUS_BRAKE, STATUS_FOLLOW, STATUS_OK, STATUS_PURSUIT, SocpPlanner, camera_margins,  # noqa: E402
                          constraint_report, guided_stream)
from core.planner_api import PHASE_APPROACH, PHASE_FOLLOW, CarState, DroneState, PlannerParams  # noqa: E402
from core.predictor import ENUPrediction  # noqa: E402

T0 = 100.0


def make_pred(p0=(0.0, 0.0, 0.0), speed=12.0, psi0=0.0, omega=0.0, sig0=0.3, sig_rate=0.15, n=120, nan_psi=False):
    """Analytic CTRV prediction (ENU) with linearly growing sigma for k=1..n at T0 + 0.5k; returns (pred, car0)."""
    tau = 0.5 * np.arange(0, n + 1)
    psi = psi0 + omega * tau
    if abs(omega) < 1e-9:
        e, nn = p0[0] + speed * np.cos(psi0) * tau, p0[1] + speed * np.sin(psi0) * tau
    else:
        e = p0[0] + speed / omega * (np.sin(psi) - np.sin(psi0))
        nn = p0[1] - speed / omega * (np.cos(psi) - np.cos(psi0))
    p = np.column_stack([e, nn, np.full_like(e, p0[2])])
    v = np.column_stack([speed * np.cos(psi), speed * np.sin(psi), np.zeros_like(e)])
    sp = sig0 + sig_rate * tau
    cov = np.zeros((n, 4, 4))
    cov[:, 0, 0] = cov[:, 1, 1] = sp[1:] ** 2
    cov[:, 2, 2] = cov[:, 3, 3] = 0.1 ** 2
    pred = ENUPrediction(t_ref_s=T0, t_s=T0 + tau[1:], p_enu=p[1:], v_enu=v[1:], sigma_p_enu=np.column_stack([sp[1:], sp[1:], 0.3 * np.ones(n)]),
                         sigma_v_enu=0.1 * np.ones((n, 3)), cov_pv_en=cov, psi_rad=np.full(n, np.nan) if nan_psi else psi[1:],
                         model="ctrv", alt_valid=True, clock="SIM")
    car0 = CarState(T0, p[0], v[0], math.nan if nan_psi else float(psi[0]))
    return pred, car0


def offset_target(car_p, psi, prm):
    c, s = math.cos(psi), math.sin(psi)
    return np.asarray(car_p) + np.array([c * prm.offset_dx_m - s * prm.offset_dy_m, s * prm.offset_dx_m + c * prm.offset_dy_m, prm.offset_h_m])


@pytest.fixture(scope="module")
def planner():
    pl = SocpPlanner()
    pl.warmup(PlannerParams())
    return pl


PRM = PlannerParams(v_max_mps=25.0, tau_link_s=0.0, tau_dyn_s=0.0)


def test_capture_matches_target_state_and_then_follows(planner):
    pred, car0 = make_pred(p0=(0, 0, 0), speed=12.0, psi0=0.3, omega=0.05)
    drone = DroneState(T0, np.array([-35.0, -20.0, 20.0]), np.array([8.0, 0.0, 0.0]), 0.5)
    plan = planner.plan(drone, pred, car0, PRM)
    info = plan.info
    assert info["status"] == STATUS_OK and 1.0 < info["T_c_s"] < PRM.horizon_s - PRM.min_follow_s
    assert np.allclose(plan.p_enu[0], drone.p_enu) and np.allclose(plan.v_enu[0], drone.v_enu)
    tp = np.array([offset_target(pred.p_enu[i], pred.psi_rad[i], PRM) for i in range(len(pred))])
    tc_abs = T0 + info["T_c_s"]
    target = np.array([np.interp(tc_abs, pred.t_s, tp[:, i]) for i in range(3)])
    k = int(np.ceil(info["T_c_s"] / PRM.dt_s - 1e-9)) + 1
    assert np.linalg.norm(plan.at(tc_abs)[0] - target) < 0.1               # matches target position at T_c
    assert np.linalg.norm(plan.at(tc_abs)[1] - np.array([np.interp(tc_abs, pred.t_s, pred.v_enu[:, i]) for i in range(3)])) < 1.0   # matches target velocity including yaw-rate offset term
    assert plan.phase[0] == PHASE_APPROACH and plan.phase[-1] == PHASE_FOLLOW
    post = np.linalg.norm(plan.p_enu[k + 5:] - np.array([[np.interp(t, pred.t_s, tp[:, i]) for i in range(3)] for t in plan.t_s[k + 5:]]), axis=1)
    assert post.max() < 2.0                                              # tracks tightly after capture (weight decays with uncertainty near horizon end)


def test_limits_continuity_and_exact_sampling(planner):
    pred, car0 = make_pred(speed=12.0, omega=0.08)
    drone = DroneState(T0, np.array([-35.0, -15.0, 22.0]), np.array([6.0, 2.0, 0.0]), 0.0, a_enu=np.array([0.5, 0.0, 0.0]))
    plan = planner.plan(drone, pred, car0, PRM)
    assert np.allclose(plan.a_enu[0], [0.5, 0.0, 0.0], atol=1e-9)         # initial acceleration matches drone for continuous jerk on replan
    rep = constraint_report(plan, PRM, np.vstack([np.interp(plan.t_s, np.r_[T0, pred.t_s], np.r_[car0.p_enu[i], pred.p_enu[:, i]]) for i in range(3)]).T)
    assert rep["v_h_viol"] == 0 and rep["a_h_viol"] == 0 and rep["vz_viol"] == 0 and rep["tilt_viol_deg"] == 0
    assert rep["jerk_max"] <= PRM.j_max_mps3 * 1.02 and rep["clear_viol_m"] == 0
    dt = np.diff(plan.t_s)[:, None]                                       # p, v, a consistency for piecewise-cubic trajectory
    assert np.abs(np.diff(plan.p_enu, axis=0) / dt - 0.5 * (plan.v_enu[1:] + plan.v_enu[:-1])).max() < 0.02
    assert np.abs(np.diff(plan.v_enu, axis=0) / dt - 0.5 * (plan.a_enu[1:] + plan.a_enu[:-1])).max() < 0.1   # acceleration has kinks at jerk segment boundaries


def test_deterministic_and_stateless(planner):
    pred, car0 = make_pred()
    drone = DroneState(T0, np.array([-50.0, -20.0, 20.0]), np.zeros(3), 0.0)
    a, b = planner.plan(drone, pred, car0, PRM), planner.plan(drone, pred, car0, PRM)
    assert np.allclose(a.p_enu, b.p_enu) and a.info["T_c_s"] == b.info["T_c_s"]


def test_tau_leads_the_target_by_v_tau(planner):
    """When already at the follow point, tau = 1 s shifts the straight-line plan forward by ~v*tau."""
    pred, car0 = make_pred(speed=10.0, psi0=0.0)
    d0 = offset_target(car0.p_enu, 0.0, PRM)
    drone = DroneState(T0, d0, np.array([10.0, 0.0, 0.0]), 0.0)
    p0 = planner.plan(drone, pred, car0, PRM)
    p1 = planner.plan(drone, pred, car0, replace(PRM, tau_dyn_s=1.0))
    assert p0.info["status"] == STATUS_FOLLOW
    shift = p1.p_enu[-1, 0] - p0.p_enu[-1, 0]
    assert 6.0 < shift <= 10.5                                           # ~v*tau minus slight slip from jerk regularization


def test_car_faster_than_vmax_is_pursuit_not_crash(planner):
    """When the car exceeds v_max, capture is infeasible; planner enters pursuit while respecting limits."""
    pred, car0 = make_pred(p0=(40, 0, 0), speed=20.0)
    drone = DroneState(T0, np.array([0.0, 0.0, 15.0]), np.array([10.0, 0.0, 0.0]), 0.0)
    prm = replace(PRM, v_max_mps=10.0)
    plan = planner.plan(drone, pred, car0, prm)
    assert plan.info["status"] == STATUS_PURSUIT and np.all(np.isfinite(plan.p_enu))
    assert np.hypot(plan.v_enu[:, 0], plan.v_enu[:, 1]).max() <= prm.v_max_mps + 1e-6
    assert (plan.phase == PHASE_APPROACH).all()


def test_capture_beyond_horizon_extends_instead_of_pursuit(planner):
    """When capture needs > horizon - min_follow (12 s), the horizon extends up to max_capture_horizon_s instead of falling back to pursuit."""
    pred, car0 = make_pred(speed=12.0)
    plan = planner.plan(DroneState(T0, np.array([-250.0, 0.0, 20.0]), np.zeros(3), 0.0), pred, car0, PRM)
    info = plan.info
    assert info["status"] == STATUS_OK and info["T_c_s"] > PRM.horizon_s - PRM.min_follow_s
    assert plan.t_s[-1] - plan.t_s[0] >= info["T_c_s"] + PRM.min_follow_s - 1e-6
    v = np.hypot(plan.v_enu[:, 0], plan.v_enu[:, 1])
    assert v.max() <= PRM.v_max_mps * PRM.plan_margin + 0.05 and v.max() > 0.95 * PRM.v_max_mps * PRM.plan_margin  # flies at full speed
    old = planner.plan(DroneState(T0, np.array([-250.0, 0.0, 20.0]), np.zeros(3), 0.0), pred, car0,
                       replace(PRM, max_capture_horizon_s=PRM.horizon_s))
    assert old.info["status"] == STATUS_PURSUIT                              # disabling extension falls back to pursuit


def test_cosine_grid_is_faster_than_uniform(planner):
    """Cosine grid uses shorter initial jerk segments to reach max acceleration earlier, yielding smaller T_c than uniform."""
    pred, car0 = make_pred(speed=12.0)
    drone = DroneState(T0, np.array([-120.0, -30.0, 20.0]), np.zeros(3), 0.0)
    cos_ = planner.plan(drone, pred, car0, PRM)
    uni = planner.plan(drone, pred, car0, replace(PRM, approach_grid="uniform"))
    assert cos_.info["status"] == uni.info["status"] == STATUS_OK
    assert cos_.info["T_c_s"] < uni.info["T_c_s"] - 0.2
    seg = cos_.info["seg_s"][:PRM.n_app]
    assert seg[0] < seg[PRM.n_app // 2] / 3 and seg[-1] < seg[PRM.n_app // 2] / 3     # shorter at both ends
    with pytest.raises(ValueError):
        replace(PRM, approach_grid="random")


def test_too_far_for_horizon_is_pursuit(planner):
    """Target too far to capture within max_capture_horizon_s falls back to pursuit."""
    pred, car0 = make_pred(speed=12.0)
    plan = planner.plan(DroneState(T0, np.array([-600.0, 0.0, 20.0]), np.zeros(3), 0.0), pred, car0, PRM)
    assert plan.info["status"] == STATUS_PURSUIT
    assert plan.p_enu[-1, 0] > plan.p_enu[0, 0] + 100.0                  # still flies toward the car


def test_start_inside_safety_sphere_is_soft(planner):
    pred, car0 = make_pred(speed=0.0, psi0=0.0)
    drone = DroneState(T0, np.array([2.0, 1.0, 6.0]), np.zeros(3), 0.0)
    plan = planner.plan(drone, pred, car0, PRM)
    assert plan.info["status"] != STATUS_BRAKE and np.all(np.isfinite(plan.p_enu))
    d = np.linalg.norm(plan.p_enu - car0.p_enu, axis=1)
    assert d[-1] > PRM.safe_dist_m                                       # exits safety sphere and moves to follow point


def test_initial_state_outside_limits_is_relaxed(planner):
    """Starting at v0 = 1.4*v_max and below minimum altitude relaxes constraints smoothly without infeasibility."""
    pred, car0 = make_pred(speed=8.0)
    drone = DroneState(T0, np.array([-40.0, 0.0, 1.0]), np.array([1.4 * PRM.v_max_mps, 0.0, 0.0]), 0.0)
    plan = planner.plan(drone, pred, car0, PRM)
    assert plan.info["status"] != STATUS_BRAKE
    sp = np.hypot(plan.v_enu[:, 0], plan.v_enu[:, 1])
    assert sp[10] < sp[0] and plan.p_enu[-1, 2] >= car0.p_enu[2] + PRM.min_clear_over_car_m - 0.5


def test_psi_nan_cv_model(planner):
    pred, car0 = make_pred(speed=9.0, psi0=1.0, nan_psi=True)
    plan = planner.plan(DroneState(T0, np.array([-30.0, -30.0, 20.0]), np.zeros(3), 0.0), pred, car0, PRM)
    assert np.all(np.isfinite(plan.p_enu)) and np.all(np.isfinite(plan.yaw_rad))


def test_stopped_car_hover_keeps_offset(planner):
    pred, car0 = make_pred(speed=0.0, psi0=1.2, sig_rate=0.02)
    d0 = offset_target(car0.p_enu, 1.2, PRM)
    plan = planner.plan(DroneState(T0, d0, np.zeros(3), 1.2), pred, car0, PRM)
    assert plan.info["status"] == STATUS_FOLLOW
    assert np.abs(plan.p_enu - d0).max() < 0.3 and np.abs(plan.v_enu).max() < 0.5


def test_fov_constraint_improves_visibility(planner):
    """With shallow camera tilt (15 deg), the default follow point leaves the target out of frame; FOV constraint pushes the drone to keep it visible."""
    pred, car0 = make_pred(speed=10.0)
    d0 = offset_target(car0.p_enu, 0.0, PRM)
    drone = DroneState(T0, d0, np.array([10.0, 0.0, 0.0]), 0.0)
    res = {}
    for on in (False, True):
        prm = replace(PRM, cam_tilt_deg=15.0, w_fov_slack=60.0 if on else 0.0, fov_sigma_k=1.0)
        plan = planner.plan(drone, pred, car0, prm)
        car = np.array([np.interp(plan.t_s, np.r_[T0, pred.t_s], np.r_[car0.p_enu[i], pred.p_enu[:, i]]) for i in range(3)]).T
        res[on] = np.mean(camera_margins(plan.p_enu, plan.v_enu, plan.a_enu, plan.yaw_rad, car, prm)[20:])
    assert res[True] > res[False] + 3.0


def test_uncertainty_lowers_tracking_weight(planner):
    """Higher uncertainty at the horizon end lowers tracking weight, so the tail deviates more from the uncertain target."""
    d0 = None
    ends = {}
    for rate in (0.05, 2.0):
        pred, car0 = make_pred(speed=10.0, omega=0.15, sig_rate=rate)
        d0 = offset_target(car0.p_enu, 0.0, PRM)
        plan = planner.plan(DroneState(T0, d0, np.array([10.0, 0.0, 0.0]), 0.0), pred, car0, replace(PRM, w_fov_slack=0.0))
        tgt = offset_target(pred.p_enu[29], pred.psi_rad[29], PRM)
        ends[rate] = np.linalg.norm(plan.p_enu[-1] - tgt)
    assert ends[2.0] > ends[0.05]


def test_guided_stream_shapes_and_continuity(planner):
    pred, car0 = make_pred(speed=10.0)
    plan = planner.plan(DroneState(T0, np.array([-40.0, -20.0, 20.0]), np.zeros(3), 0.0), pred, car0, PRM)
    st = guided_stream(plan, rate_hz=25.0)
    assert abs(np.diff(st["t_s"]).mean() - 0.04) < 1e-9 and st["p_enu"].shape == (len(st["t_s"]), 3)
    assert np.abs(np.diff(st["p_enu"], axis=0)).max() < 1.5               # 40 ms step <= 25 m/s * 0.04 s plus margin


def test_solver_failure_falls_back_to_brake(planner, monkeypatch):
    import core.planner as pm

    def boom(self, *a, **k):
        raise cp.error.SolverError("simulated")

    monkeypatch.setattr(pm._Run, "run", boom)
    pred, car0 = make_pred()
    drone = DroneState(T0, np.array([-40.0, 0.0, 20.0]), np.array([10.0, 0.0, 0.0]), 0.0)
    plan = planner.plan(drone, pred, car0, PRM)
    assert plan.info["status"] == STATUS_BRAKE
    sp = np.hypot(plan.v_enu[:, 0], plan.v_enu[:, 1])
    assert sp[-1] < 1e-6 and np.all(np.diff(sp) <= 1e-9)


def test_warm_solve_time_is_small(planner):
    pred, car0 = make_pred(speed=12.0, omega=0.05)
    drone = DroneState(T0, np.array([-60.0, -30.0, 22.0]), np.zeros(3), 0.0)
    planner.plan(drone, pred, car0, PRM)
    plan = planner.plan(drone, pred, car0, PRM)
    assert plan.info["solve_ms"] < 1000.0                                # generous ceiling for CI


def test_param_validation():
    with pytest.raises(ValueError):
        PlannerParams(approach_objective="fastest")
    with pytest.raises(ValueError):
        PlannerParams(fov_margin_deg=40.0)
    with pytest.raises(ValueError):
        PlannerParams(plan_margin=0.05)


# ---------------------------------------------------------------------------------------------------------------------
# Fast FPV drone: high tilt, thrust constraint, long-range pursuit
# ---------------------------------------------------------------------------------------------------------------------
FPV = PlannerParams.fpv(20.0, ratio=3.0, tau_link_s=0.0, tau_dyn_s=0.0)


def test_fpv_preset_values_and_validation():
    assert FPV.v_max_mps == pytest.approx(60.0) and FPV.tilt_max_deg == 70.0 and FPV.thrust_acc_max_mps2 > 9.81
    with pytest.raises(ValueError):
        PlannerParams(thrust_acc_max_mps2=5.0)               # TWR < 1 cannot hover


def test_fpv_fast_capture_respects_limits_incl_thrust(planner):
    """Car at 20 m/s ~300 m away, drone at rest: captures within nominal v/a/tilt/thrust/jerk limits."""
    pred, car0 = make_pred(speed=20.0, psi0=0.0, omega=0.0, sig_rate=0.1)
    d0 = offset_target(car0.p_enu, 0.0, FPV)
    drone = DroneState(T0, d0 + np.array([-250.0, -170.0, 20.0]), np.zeros(3), 0.0)
    plan = planner.plan(drone, pred, car0, FPV)
    assert plan.info["status"] == STATUS_OK and plan.info["T_c_s"] < FPV.horizon_s - FPV.min_follow_s
    ta = plan.t_s
    car = np.array([np.interp(ta, np.r_[T0, pred.t_s], np.r_[car0.p_enu[i], pred.p_enu[:, i]]) for i in range(3)]).T
    rep = constraint_report(plan, FPV, car)
    assert rep["v_h_viol"] < 1e-6 and rep["a_h_viol"] < 1e-6 and rep["tilt_viol_deg"] < 0.5 and rep["thrust_viol_mps2"] < 1e-3
    assert rep["safe_viol_m"] == 0.0 and rep["jerk_max"] <= FPV.j_max_mps3 + 1e-6
    assert rep["tilt_max_deg"] > 45.0                       # uses high tilt during acceleration


def test_thrust_constraint_is_active(planner):
    """Lowering TWR to 1.6 significantly reduces achievable acceleration while staying within limits."""
    pred, car0 = make_pred(speed=20.0, sig_rate=0.1)
    d0 = offset_target(car0.p_enu, 0.0, FPV)
    drone = DroneState(T0, d0 + np.array([-250.0, -170.0, 20.0]), np.zeros(3), 0.0)
    weak = replace(FPV, thrust_acc_max_mps2=1.6 * 9.80665)
    plan_w, plan_s = planner.plan(drone, pred, car0, weak), planner.plan(drone, pred, car0, FPV)
    f = lambda pl: np.linalg.norm(pl.a_enu + drag_accel(pl.v_enu, FPV.drag_per_m) + np.array([0, 0, 9.80665]), axis=1).max()
    # frozen drag in SCP allows a small residual near terminal speed
    assert f(plan_w) <= 1.6 * 9.80665 + 2.0 and f(plan_s) > f(plan_w) + 3.0
    assert plan_w.info["T_c_s"] is None or plan_w.info["T_c_s"] >= plan_s.info["T_c_s"] - 1e-6


def test_pursuit_of_far_target_never_exceeds_speed_cap(planner):
    """Car 1 km away with low v_max: soft pursuit must never exceed v_max."""
    prm = replace(FPV, v_max_mps=25.0)
    pred, car0 = make_pred(speed=20.0, sig_rate=0.1)
    d0 = offset_target(car0.p_enu, 0.0, prm)
    drone = DroneState(T0, d0 + np.array([-980.0, -200.0, 20.0]), np.zeros(3), 0.0)
    plan = planner.plan(drone, pred, car0, prm)
    assert plan.info["status"] == STATUS_PURSUIT
    assert np.hypot(plan.v_enu[:, 0], plan.v_enu[:, 1]).max() <= prm.v_max_mps + 1e-6
    assert np.hypot(plan.v_enu[-1, 0], plan.v_enu[-1, 1]) > 0.8 * prm.v_max_mps * prm.plan_margin     # still pursues near full speed


def test_head_on_pass_keeps_safety_sphere(planner):
    """Head-on pass at 50 m/s brakes/evades without entering the safety sphere."""
    pred, car0 = make_pred(speed=20.0, psi0=0.0, sig_rate=0.1)
    drone = DroneState(T0, car0.p_enu + np.array([300.0, 15.0, 25.0]), np.array([-50.0, 0.0, 0.0]), math.pi)
    plan = planner.plan(drone, pred, car0, FPV)
    car = np.array([np.interp(plan.t_s, np.r_[T0, pred.t_s], np.r_[car0.p_enu[i], pred.p_enu[:, i]]) for i in range(3)]).T
    assert constraint_report(plan, FPV, car)["min_dist_m"] > FPV.safe_dist_m - 0.5


def test_effective_limits_explain_binding_constraint():
    from core.planner_api import PlannerParams, effective_limits
    lim = effective_limits(PlannerParams(v_max_mps=60.0, a_max_mps2=10.0))          # tilt 25 deg, c_d 0.005
    g, m = 9.80665, 0.9
    assert lim["a_binding"] == "tilt" and lim["a_h_mps2"] == pytest.approx(m * math.tan(math.radians(25)) * g)
    v_top = 0.97 * math.sqrt(m * math.tan(math.radians(25)) * g / 0.005)        # drag-limited terminal speed at peak throttle
    assert lim["v_binding"] == "drag+tilt" and lim["v_top_mps"] == pytest.approx(v_top)
    assert lim["v_h_mps"] == pytest.approx(0.9 * v_top)                          # default 90% cruise throttle
    fast = effective_limits(PlannerParams(v_max_mps=60.0, a_max_mps2=10.0, tilt_max_deg=65.0, thrust_acc_max_mps2=3 * g))
    v_top = min(60.0, 0.97 * math.sqrt(m * math.tan(math.radians(65)) * g / 0.005))   # ~59.7 m/s: drag binds just below v_max
    assert fast["v_top_mps"] == pytest.approx(v_top) and fast["v_h_mps"] == pytest.approx(0.9 * v_top)
    assert fast["a_binding"] == "a_max" and fast["a_h_mps2"] == pytest.approx(9.0)
    weak = effective_limits(PlannerParams(tilt_max_deg=70.0, thrust_acc_max_mps2=1.2 * g, a_max_mps2=30.0))
    assert weak["a_binding"] == "thrust"
    # cruise at 95% of top speed, peak at 100% acceleration limit, v_max as separate cap
    t = effective_limits(PlannerParams(v_max_mps=50.0, a_max_mps2=30.0, tilt_max_deg=70.0, thrust_acc_max_mps2=6 * g,
                                       drag_per_m=0.006, plan_margin=1.0, cruise_throttle=0.95))
    assert t["v_top_mps"] == pytest.approx(50.0) and t["v_h_mps"] == pytest.approx(47.5)
    assert t["a_h_mps2"] == pytest.approx(min(30.0, math.tan(math.radians(70)) * g))
    with pytest.raises(ValueError):
        PlannerParams(cruise_throttle=0.1)


def test_solver_selection_and_fallback():
    """Auto solver selects MOSEK if available, otherwise falls back cleanly to CLARABEL."""
    import cvxpy as cp
    pred, car0 = make_pred(speed=12.0)
    drone = DroneState(T0, np.array([-60.0, -20.0, 20.0]), np.zeros(3), 0.0)
    ref = SocpPlanner(solver="CLARABEL").plan(drone, pred, car0, PRM)
    assert ref.info["solver"] == "CLARABEL"
    auto = SocpPlanner(solver="auto")
    plan = auto.plan(drone, pred, car0, PRM)
    assert plan.info["solver"] == auto.solver in ("MOSEK", "CLARABEL")
    if "MOSEK" in cp.installed_solvers() and auto.solver == "CLARABEL":
        assert "MOSEK unavailable" in auto.solver_note                     # installed without license: fallback reason recorded
    assert plan.info["T_c_s"] == pytest.approx(ref.info["T_c_s"], abs=0.3)  # both solvers agree within tolerance
    bogus = SocpPlanner(solver="NOPE")
    assert bogus.solver == "CLARABEL" and "not installed" in bogus.solver_note


def test_large_climb_is_capture_not_pursuit():
    """Car at 500 m altitude approaching at 14 m/s: climb (v_z 20 m/s) is the bottleneck, not horizontal flight,
    so the horizon must extend for vertical reach rather than falling back to pursuit."""
    from gui.params import _gui_planner_params
    prm = replace(_gui_planner_params(), a_max_mps2=6.0)
    # mid-approach state (+12 s after go) where vertical reach determines T_c
    pred, car0 = make_pred(p0=(-664.0, 0.0, 500.0), speed=14.0, psi0=0.0, sig_rate=0.05)
    drone = DroneState(T0, np.array([-194.2, 3.3, 198.5]), np.array([-30.8, 0.0, 20.0]), 0.0)
    plan = SocpPlanner(solver="CLARABEL").plan(drone, pred, car0, prm)
    info = plan.info
    climb = 515.0 - 198.5
    t_climb = climb / (prm.vz_up_max_mps * prm.plan_margin)                  # rough lower bound on climb time
    assert info["status"] == STATUS_OK and info["T_c_s"] >= t_climb
    k = int(np.searchsorted(plan.t_s, T0 + info["T_c_s"]))
    t_e = plan.p_enu[k, 0]                                                    # rendezvous East coordinate
    # Car approaches head-on, so the drone must brake and reverse while climbing; overshoot stays bounded.
    assert plan.p_enu[:k + 1, 0].min() >= t_e - 45.0


def test_achievable_velocity_caps_speed_keeps_direction():
    prm = replace(PRM, cruise_throttle=0.8)                                  # cruise 0.8 * 25 = 20 m/s
    v = achievable_velocity(np.array([30.0, 40.0, 0.0]), prm)                # 50 m/s exceeds drone cap
    assert np.hypot(v[0], v[1]) == pytest.approx(0.98 * 20.0) and v[1] / v[0] == pytest.approx(4 / 3)
    slow = np.array([3.0, 4.0, 1.0])
    assert np.allclose(achievable_velocity(slow, prm), slow)                 # slower than drone: target velocity preserved
    up = achievable_velocity(np.array([0.0, 0.0, 99.0]), prm)
    assert up[2] == pytest.approx(0.98 * prm.vz_up_max_mps * prm.plan_margin)


def test_faster_car_head_on_is_intercepted():
    """Car at 20 m/s head-on while drone cruises at 19 m/s: cannot match full speed, but still intercepts
    the follow point in the car's heading direction rather than staying in pursuit."""
    from pathlib import Path
    from gui.session import Session
    from tests.gui_legacy import legacy_settings
    root = Path(__file__).resolve().parents[1]
    s = Session(root, settings=legacy_settings(root))
    s.set_duration(60.0)
    s.load_scenario(s.list_scenarios()["straight"], 7)
    s.set_target(override_start=True, start_frame="enu", e_m=-1000.0, n_m=0.0, u_m=0.0, psi_deg=0.0, v_max_mps=20.0)
    s.set_param("planner.a_max_mps2", 6.0)
    s.set_param("planner.v_max_mps", 20.0)
    s.apply_pending()
    while s.t_now < 12.0:
        s.advance(0.1)
    s.lets_go()
    statuses = []
    while s.t_now < 12.0 + 30.0 and math.isnan(s.t_arrive_pred):
        s.advance(0.1)
        statuses.append(s.plan.info.get("status"))
    # rough lower bound: fly out at 19 m/s, reverse -19 -> +18.6 m/s (~6.3 s at 6 m/s^2) before car arrives (~23.6 s)
    assert 22.0 < s.t_arrive_pred < 26.0
    assert STATUS_PURSUIT not in statuses


def test_capture_matches_acceleration_no_overshoot(planner):
    """Capture matches position, velocity, and acceleration at T_c so the drone tracks smoothly afterward
    without overshooting or jumping across replans."""
    prm = replace(PlannerParams.fpv(20.0), offset_dx_m=-30.0, offset_h_m=0.0, min_clear_over_car_m=0.0, cam_tilt_deg=0.0,
                  tau_link_s=0.0, tau_dyn_s=0.0)
    pred, car0 = make_pred(p0=(400.0, 0.0, 100.0), speed=14.0, psi0=math.pi)
    drone = DroneState(T0, np.array([5.0, 5.0, 100.0]), np.zeros(3), math.pi / 2)
    plan = planner.plan(drone, pred, car0, prm)
    assert plan.info["status"] == STATUS_OK
    tc = plan.info["t_capture_s"]
    tp = np.array([offset_target(pred.p_enu[i], pred.psi_rad[i], prm) for i in range(len(pred))])
    ref = lambda t: np.array([np.interp(t, pred.t_s, tp[:, i]) for i in range(3)])
    assert np.linalg.norm(plan.acc_at(tc)) < 2.5      # straight constant-speed car: acceleration near zero at capture
    after = [t for t in plan.t_s if t >= tc]
    err = np.array([np.linalg.norm(plan.at(t)[0] - ref(t)) for t in after])
    assert err.max() < 2.0                                               # bounded post-capture tracking error
    # replanning while tracking the plan stays consistent (receding horizon)
    t1 = T0 + 1.0
    p1, v1, y1 = plan.at(t1)
    plan2 = planner.plan(DroneState(t1, p1, v1, y1, plan.acc_at(t1)), pred, car0, prm)
    ts = np.arange(t1, min(plan.t_s[-1], plan2.t_s[-1]), 0.25)
    # small residual variation from T_c grid discretization
    assert max(np.linalg.norm(plan.at(t)[0] - plan2.at(t)[0]) for t in ts) < 8.0


def test_auto_cam_tilt_points_optical_axis_at_target():
    """Auto camera tilt compensates steady-state cruise pitch so the optical axis points directly
    from the follow point to the target (both fixed mount and gimbal)."""
    from core.planner import camera_axes
    from core.planner_api import auto_cam_tilt_deg, steady_follow_pitch_deg
    prm = replace(PlannerParams(), offset_dx_m=-30.0, offset_dy_m=0.0, offset_h_m=0.0, drag_per_m=0.01845, drag_lin_per_s=0.0642, tilt_max_deg=78.0,
                  cam_gimbal=False)
    assert steady_follow_pitch_deg(14.0, prm) == pytest.approx(math.degrees(math.atan((0.0642 + 0.01845 * 14) * 14 / 9.80665)), abs=1e-9)
    assert auto_cam_tilt_deg(14.0, prm) == pytest.approx(-24.7, abs=0.05)
    assert auto_cam_tilt_deg(0.0, prm) == 0.0                                       # level hover at same altitude: horizontal look
    assert auto_cam_tilt_deg(20.0, prm) < auto_cam_tilt_deg(14.0, prm)              # faster cruise pitches down more, tilting fixed camera further up
    for dx, dy, h, v, psi in ((-30.0, 0.0, 0.0, 14.0, 0.0), (-20.0, 5.0, 10.0, 12.0, 1.0), (15.0, 0.0, 5.0, 10.0, -2.0)):
        p = replace(prm, offset_dx_m=dx, offset_dy_m=dy, offset_h_m=h)
        g = auto_cam_tilt_deg(v, p)
        c, s = math.cos(psi), math.sin(psi)
        vel = np.array([[v * c, v * s, 0.0]])
        off = np.array([c * dx - s * dy, s * dx + c * dy, h])
        los = -off / np.linalg.norm(off)                                            # line-of-sight unit vector from follow point to target
        yaw = math.atan2(los[1], los[0])
        ux, _, _ = camera_axes(np.zeros((1, 3)), drag_accel(vel, p.drag_per_m, p.drag_lin_per_s), np.array([yaw]), math.radians(g))
        ang = math.degrees(math.acos(np.clip(np.dot(ux[0], los), -1, 1)))
        tol = 0.2 if dy == 0 else 3.0                                                # dy != 0 introduces minor roll misalignment
        assert ang < tol, (dx, dy, h, v, g, ang)
        # gimbal uses pure geometric depression angle and compensates body pitch
        pg = replace(p, cam_gimbal=True)
        gg = auto_cam_tilt_deg(v, pg)
        assert gg == pytest.approx(math.degrees(math.atan2(h, math.hypot(dx, dy))), abs=0.05)
        ux, _, _ = camera_axes(np.zeros((1, 3)), drag_accel(vel, p.drag_per_m, p.drag_lin_per_s), np.array([yaw]), math.radians(gg),
                               gimbal=True)
        ang = math.degrees(math.acos(np.clip(np.dot(ux[0], los), -1, 1)))
        assert ang < (0.2 if dy == 0 else 3.0), ("gimbal", dx, dy, h, v, gg, ang)
    # clamped by tilt_max
    assert steady_follow_pitch_deg(100.0, replace(prm, tilt_max_deg=35.0)) == 35.0


def test_linear_drag_term():
    """Linear plus quadratic drag model d = (c_lin + c_d*|v|)*v; c_lin = 0 preserves pure quadratic drag."""
    from core.planner import drag_accel
    from core.planner_api import drag_terminal_speed, effective_limits
    v = np.array([[14.0, 0.0, 3.0], [0.0, -30.0, 0.0], [0.0, 0.0, 0.0]])
    d = drag_accel(v, 0.01845, 0.0642)
    assert d[0] == pytest.approx([0.0642 * 14 + 0.01845 * 14 ** 2, 0.0, 0.0])          # horizontal components only
    assert d[1, 1] == pytest.approx(-(0.0642 * 30 + 0.01845 * 900)) and np.all(d[2] == 0)
    assert np.array_equal(drag_accel(v, 0.0205), drag_accel(v, 0.0205, 0.0))
    assert np.all(drag_accel(v, 0.0, 0.0) == 0) and drag_accel(v, 0.0, 0.1)[0, 0] == pytest.approx(1.4)
    a_eq = 9.80665 * math.tan(math.radians(78))
    prm = replace(PlannerParams(), drag_per_m=0.01845, drag_lin_per_s=0.0642)
    vt = drag_terminal_speed(a_eq, prm)
    assert 0.0642 * vt + 0.01845 * vt * vt == pytest.approx(a_eq) and vt == pytest.approx(48.29, abs=0.01)
    assert drag_terminal_speed(a_eq, replace(prm, drag_lin_per_s=0.0)) == pytest.approx(math.sqrt(a_eq / 0.01845))
    assert drag_terminal_speed(5.0, replace(prm, drag_per_m=0.0, drag_lin_per_s=0.5)) == pytest.approx(10.0)
    assert drag_terminal_speed(5.0, replace(prm, drag_per_m=0.0, drag_lin_per_s=0.0)) == math.inf
    # adding linear drag reduces terminal speed
    e0, e1 = effective_limits(replace(prm, drag_lin_per_s=0.0, v_max_mps=100)), effective_limits(replace(prm, v_max_mps=100))
    assert e1["v_term_mps"] < e0["v_term_mps"]


def _head_on():
    """Head-on straight approach (car heading 180 deg, 14 m/s, U=100 m) for an FPV interceptor."""
    t0, n = 53.66, 120
    ts = t0 + 0.5 * np.arange(1, n + 1)
    c0 = 1000.0 - 14.0 * (t0 - 50.0)
    p = np.stack([c0 - 14.0 * (ts - t0), 0 * ts, 100 + 0 * ts], 1)
    pred = ENUPrediction(t0, ts, p, np.tile([-14.0, 0, 0], (n, 1)), np.ones((n, 3)), 0.3 * np.ones((n, 3)),
                         np.tile(np.diag([1.0, 1, 0.1, 0.1]), (n, 1, 1)), np.full(n, math.pi), "cv")
    car0 = CarState(t0, np.array([c0, 0, 100.0]), np.array([-14.0, 0, 0]), math.pi)
    prm = PlannerParams(offset_dx_m=-30.0, offset_h_m=0.0, v_max_mps=46.0, a_max_mps2=46.1, vz_up_max_mps=12.0,
                        vz_dn_max_mps=8.0, az_up_max_mps2=20.0, az_dn_max_mps2=8.0, j_max_mps3=80.0, tilt_max_deg=78.0,
                        drag_per_m=0.01845, drag_lin_per_s=0.0642, thrust_acc_max_mps2=53.94, min_clear_over_car_m=0.0,
                        u_min_m=3.0, tau_dyn_s=0.0, cam_tilt_deg=0.0, fov_h_deg=52.62, fov_v_deg=40.7, yaw_rate_max_dps=180.0)
    return DroneState(t0, np.array([5.0, 5, 5]), np.zeros(3), math.pi / 2), pred, car0, prm


def test_approach_from_behind_finishes_reversal_before_rendezvous():
    """With approach_from_behind enabled, the drone stays behind the car moving in the same direction during the final w seconds before T_c."""
    dr, pred, car0, prm = _head_on()
    pl = SocpPlanner()
    base = pl.plan(dr, pred, car0, prm)
    w = 5.0
    pl2 = SocpPlanner()
    plan = pl2.plan(dr, pred, car0, replace(prm, approach_from_behind=True, behind_window_s=w))
    assert base.info["status"] == plan.info["status"] == STATUS_OK
    Tc0, Tc = base.info["T_c_s"], plan.info["T_c_s"]
    assert Tc0 < Tc < Tc0 + 6.0
    tr = plan.t_s - plan.t_s[0]
    win = (tr >= Tc - w + 0.05) & (tr <= Tc)
    car_e = car0.p_enu[0] - 14.0 * (plan.t_s - car0.t_s)
    assert np.all(plan.v_enu[win, 0] <= 0.3)                    # moving in car direction (-East) throughout the final window
    assert np.all(plan.p_enu[win, 0] >= car_e[win] - 0.5)       # stays behind (East of) the car
    trb = base.t_s - base.t_s[0]
    assert np.any(base.v_enu[(trb >= Tc0 - w + 0.05) & (trb <= Tc0), 0] > 5.0)     # baseline still flies head-on during that window


def test_approach_from_behind_off_is_unchanged_and_noop_when_already_behind():
    dr, pred, car0, prm = _head_on()
    a = SocpPlanner().plan(dr, pred, car0, prm)
    b = SocpPlanner().plan(dr, pred, car0, replace(prm, approach_from_behind=False, behind_window_s=9.0))
    assert np.allclose(a.p_enu, b.p_enu) and a.info["T_c_s"] == b.info["T_c_s"]
    # already behind and moving with the car: constraint is inactive, T_c nearly unchanged
    behind = DroneState(dr.t_s, car0.p_enu + np.array([150.0, 0, 0]), np.array([-14.0, 0, 0]), math.pi)
    c = SocpPlanner().plan(behind, pred, car0, prm)
    d = SocpPlanner().plan(behind, pred, car0, replace(prm, approach_from_behind=True))
    assert c.info["status"] == d.info["status"] == STATUS_OK
    assert abs(d.info["T_c_s"] - c.info["T_c_s"]) < 1.0
    with pytest.raises(ValueError):
        PlannerParams(behind_window_s=-1.0)


def test_approach_from_behind_keeps_full_acceleration_before_the_turn():
    """Approach-from-behind uses dedicated tail segments so initial acceleration matches direct approach during the first 12 s."""
    dr, pred, car0, prm = _head_on()
    a = SocpPlanner().plan(dr, pred, car0, prm)
    b = SocpPlanner().plan(dr, pred, car0, replace(prm, approach_from_behind=True))
    ka, kb = (a.t_s - a.t_s[0]) <= 12.0, (b.t_s - b.t_s[0]) <= 12.0
    assert np.max(np.abs(a.v_enu[ka, 0] - b.v_enu[kb, 0])) < 2.5
    i1 = int(np.argmin(np.abs(b.t_s - b.t_s[0] - 1.0)))
    assert b.v_enu[i1, 0] > 15.0                                     # full acceleration at +1 s
    assert b.info["T_c_s"] < a.info["T_c_s"] + 4.5
