from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core.behavior import BEHAVIOR_FOLLOW, BehaviorRunner, R_to_quat_xyzw
from core.planner_api import CarState, DroneState, PlannerParams
from core.visual_follow import MODE_HOLD, MODE_TRACK, VisualFollow
from sim.ideal_bbox import project_bbox

W, H = 1440, 1080
SIZE_M = 0.6
PRM = replace(PlannerParams(), cam_gimbal=False, cam_tilt_deg=0.0, fov_h_deg=90.0, fov_v_deg=73.74, v_max_mps=30.0,
              a_max_mps2=4.0, yaw_rate_max_dps=90.0, safe_dist_m=1.0, offset_dx_m=-20.0, offset_dy_m=0.0, offset_h_m=0.0)


def R_yaw(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def run(target, t_end, zoom=lambda t: None, visible=lambda t: True, p0=(-20.0, 3.0, 50.0), v0=(10.0, 0.0, 0.0),
        yaw0=0.0, dt=0.05, prm=PRM, log=None, prior=None):
    """Ideal drone following the planned trajectory with a 20 Hz camera; returns (runner, final drone state).
    prior overrides breakpoint target velocity (None uses true target velocity)."""
    br = BehaviorRunner(BEHAVIOR_FOLLOW)
    t = 0.0
    p, v, yaw = np.array(p0, float), np.array(v0, float), yaw0
    br.begin(t)
    plan = None
    while t < t_end - 1e-9:
        R = R_yaw(yaw)
        br.add_state(t, p, v, R_to_quat_xyzw(R))
        bb = project_bbox(p, R, target(t), prm, SIZE_M, W, H) if visible(t) else None
        br.add_detection(dict(t=t, state="TRACK" if bb is not None else "LOST", bbox=bb, width=W, height=H))
        tp = target(t)
        vt = (target(t + 0.01) - target(t - 0.01)) / 0.02 if prior is None else np.asarray(prior, float)
        ctx = br.context(t, DroneState(t, p, v, yaw), None, CarState(t, tp, vt, 0.0), prm, plan, zoom_frac=zoom(t))
        plan = br.plan(ctx, lambda: None)
        assert plan is not None and plan.planner == "visual_follow"
        t = round(t + dt, 9)
        p, v, yaw = plan.at(t)
        if log is not None:
            log.append((t, p.copy(), v.copy(), yaw, bb, br.last_phase.mode))
    return br, (p, v, yaw)


def bbox_h(p, yaw, tp, prm=PRM):
    bb = project_bbox(p, R_yaw(yaw), tp, prm, SIZE_M, W, H)
    return None if bb is None else ((bb[3] - bb[1]) / H, 0.5 * (bb[0] + bb[2]) - W / 2)


def test_converges_to_zoom_size_and_centres_moving_target():
    """Straight-line 12 m/s target with initial heading offset converges to 4% zoom height, centered bbox, and matched velocity."""
    tgt = lambda t: np.array([12.0 * t, 8.0 + 1.0 * t, 50.0])                  # noqa: E731
    br, (p, v, yaw) = run(tgt, 40.0, zoom=lambda t: 0.04)
    h, du = bbox_h(p, yaw, tgt(40.0))
    assert h == pytest.approx(0.04, rel=0.08) and abs(du) < 40.0, (h, du)
    assert np.linalg.norm(v[:2] - [12.0, 1.0]) < 0.6 and abs(v[2]) < 1e-9
    assert p[2] == pytest.approx(50.0, abs=1e-6)                                   # holds altitude
    st = br.status()
    assert st["vf_mode"] == MODE_TRACK and st["vf_resync"] == 0 and st["vf_size_rejected"] == 0


def test_raising_zoom_brings_drone_closer():
    tgt = lambda t: np.array([10.0 * t, 0.0, 50.0])                               # noqa: E731
    log = []
    run(tgt, 50.0, zoom=lambda t: 0.03 if t < 20.0 else 0.08, log=log)
    d = {round(t, 2): float(np.linalg.norm(p - tgt(t))) for t, p, *_ in log}
    h20, _ = bbox_h(log[399][1], log[399][3], tgt(log[399][0]))                  # t = 20
    h50, du = bbox_h(log[-1][1], log[-1][3], tgt(log[-1][0]))
    assert h20 == pytest.approx(0.03, rel=0.1) and h50 == pytest.approx(0.08, rel=0.1), (h20, h50)
    assert d[50.0] < 0.5 * d[20.0] and abs(du) < 40.0


def test_zoom_never_closer_than_d_min():
    tgt = lambda t: np.array([8.0 * t, 0.0, 50.0])                                # noqa: E731
    prm = replace(PRM, safe_dist_m=10.0)
    br, (p, v, yaw) = run(tgt, 40.0, zoom=lambda t: 0.9, prm=prm)                   # 90% frame height would require ~0.7 m
    assert br.last_phase.r_target == pytest.approx(10.0)
    assert np.linalg.norm(p - tgt(40.0)) > 9.0


def test_lost_bbox_holds_velocity_heading_altitude_then_recovers():
    """With a 4 s bbox dropout (t=15..19), holds learned target velocity, yaw, and altitude, then recovers to TRACK."""
    tgt = lambda t: np.array([10.0 * t, 0.0, 50.0])                               # noqa: E731
    log = []
    run(tgt, 35.0, zoom=lambda t: 0.04, visible=lambda t: not (15.0 <= t < 19.0), log=log)
    hold = [(t, v, yaw, m) for t, p, v, yaw, bb, m in log if 16.5 <= t < 19.0]      # ~1 s after dropout: settled at feedforward velocity
    assert hold and all(m == MODE_HOLD for *_, m in hold)
    v_ref, yaw_ref = hold[0][1], hold[0][2]
    for t, v, yaw, m in hold:
        np.testing.assert_allclose(v, v_ref, atol=1e-3)          # ideal drone interpolates between rows
        assert yaw == pytest.approx(yaw_ref, abs=1e-12) and v[2] == 0.0
    assert all(p[2] == pytest.approx(50.0, abs=1e-6) for _, p, *_ in log)
    assert log[-1][5] == MODE_TRACK
    h, du = bbox_h(log[-1][1], log[-1][3], tgt(log[-1][0]))
    assert h == pytest.approx(0.04, rel=0.1) and abs(du) < 40.0


def test_no_bbox_at_all_keeps_breakpoint_velocity():
    tgt = lambda t: np.array([10.0 * t, 0.0, 50.0])                               # noqa: E731
    br, (p, v, yaw) = run(tgt, 5.0, visible=lambda t: False, v0=(9.0, 1.0, 0.0), yaw0=0.3)
    np.testing.assert_allclose(v, [9.0, 1.0, 0.0], atol=1e-9)
    assert yaw == pytest.approx(0.3) and not br.check_done(br.context(5.0, DroneState(5.0, p, v, yaw), None, None, PRM, None))


def test_pipeline_routes_detections_and_skips_offset_zoom():
    """After begin_behavior('follow'), ChasePipeline delegates planning to VisualFollow and skips legacy offset zoom."""
    from core.ekf import TrackerConfig
    from core.pipeline import ChasePipeline, PipelineConfig
    from tests.test_approach_lock import CapturingStub
    from tests.test_ros_pure import FRAME, car_stream, drone_at
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), PRM, planner=CapturingStub(),
                         cfg=PipelineConfig(plan_period_s=0.5, lock_approach=False), clock="SIM")
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    pipe.set_zoom(0.05)
    pipe.begin_behavior(BEHAVIOR_FOLLOW, 6.0)
    assert pipe.behavior.visual_follow_running and pipe.fast_replan
    off0 = (pipe.prm.offset_dx_m, pipe.prm.offset_dy_m, pipe.prm.offset_h_m)
    tgt = pipe._frozen_raw(6.0).p_enu
    t, d = 6.0, replace(drone_at(6.0), p_enu=tgt + np.array([-20.0, 0.0, 0.0]))          # 20 m behind target
    yaw = math.atan2(tgt[1] - d.p_enu[1], tgt[0] - d.p_enu[0])
    for k in range(20):
        t = 6.0 + 0.05 * k
        R = R_yaw(yaw)
        pipe.add_drone_state(t, d.p_enu, d.v_enu, R_to_quat_xyzw(R))
        bb = project_bbox(d.p_enu, R, tgt, PRM, SIZE_M, W, H)
        assert bb is not None
        pipe.add_detection(dict(t=t, state="TRACK", bbox=bb, width=W, height=H), (d.p_enu, R))
        pipe.step(t, replace(d, t_s=t, yaw_rad=yaw))
    assert pipe.plan.planner == "visual_follow" and pipe.plan.info["mode"] == MODE_TRACK
    assert pipe.plan.info["h_target"] == pytest.approx(0.05)
    assert (pipe.prm.offset_dx_m, pipe.prm.offset_dy_m, pipe.prm.offset_h_m) == off0
    assert pipe.status()["vf_mode"] == MODE_TRACK


def test_visual_follow_contract():
    vf = VisualFollow()
    assert vf.implemented and vf.plan_period_s == pytest.approx(0.1)


def _fc_run(seed, zoom, v_t=4.0, p_track=0.1, fps=12.0, lat=0.08, noise=0.2, T=60.0, r0_ratio=28.5 / 35.0):
    """Simulated FC with first-order lag (tau=0.4 s), sparse noisy detections (12 Hz, 10% track, 80 ms latency, 20% size noise),
    and biased initial range; returns (runner, array of [t, d, |v_drone|])."""
    prm = replace(PRM, cam_gimbal=True, v_max_mps=46.0, a_max_mps2=3.0, yaw_rate_max_dps=180.0, offset_dx_m=-30.0)
    rng = np.random.default_rng(seed)
    tgt = lambda t: np.array([1000.0 - v_t * t, 0.0, 100.0])                     # noqa: E731
    p, v, yaw = tgt(0) + np.array([35.0, 0.0, 0.0]), np.array([-5.4, 0.0, 0.0]), math.pi
    br = BehaviorRunner(BEHAVIOR_FOLLOW)
    br.begin(0.0)
    tn = CarState(0.0, p + (tgt(0) - p) * r0_ratio, np.array([-v_t, 0.0, 0.0]), math.pi)
    dt, t, plan, next_img, pend, out = 0.02, 0.0, None, 0.0, [], []
    while t < T:
        R = R_yaw(yaw)
        br.add_state(t, p, v, R_to_quat_xyzw(R))
        if t >= next_img:
            next_img += 1.0 / fps
            bb = project_bbox(p, R, tgt(t), prm, SIZE_M, W, H)
            ok = bb is not None and rng.random() < p_track
            if ok:
                cx, cy = 0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])
                h = (bb[3] - bb[1]) * math.exp(noise * rng.standard_normal())
                bb = [cx - h / 2, cy - h / 2, cx + h / 2, cy + h / 2]
            pend.append((t + lat, dict(t=t, state="TRACK" if ok else "LOST", bbox=bb if ok else None, width=W, height=H)))
        while pend and pend[0][0] <= t:
            br.add_detection(pend.pop(0)[1])
        plan = br.plan(br.context(t, DroneState(t, p, v, yaw), None, tn, prm, plan, zoom_frac=zoom), lambda: None)
        pr, vr, yr = plan.at(t + dt)
        acc = plan.acc_at(t + dt) + (vr + (pr - p) - v) / 0.4 - 0.2 * 0.0205 * np.linalg.norm(v) * v
        v, p, yaw, t = v + acc * dt, p + v * dt, yr, round(t + dt, 6)
        out.append((t, float(np.linalg.norm(tgt(t) - p)), float(np.linalg.norm(v[:2]))))
    return br, np.array(out)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_sparse_noisy_detector_keeps_pace_without_slowing_down(seed):
    """With sparse noisy detections and FC lag, drone keeps pace with the target without slowing down or oscillating."""
    br, o = _fc_run(seed, zoom=None)
    late = o[o[:, 0] > 30.0]
    assert np.median(late[:, 2]) == pytest.approx(4.0, abs=0.4) and late[:, 2].std() < 1.0
    sec = [np.median(late[(late[:, 0] > a) & (late[:, 0] <= a + 5.0), 2]) for a in range(30, 60, 5)]
    assert min(sec) > 0.6 * 4.0, sec                                          # no 5 s window drops below 60% of target speed
    assert 20.0 < np.median(late[:, 1]) < 45.0 and o[:, 1].min() > 15.0
    assert br.status()["vf_v_target_enu"][0] == pytest.approx(-4.0, abs=0.6)


@pytest.mark.parametrize("seed,v_t", [(1, 4.0), (2, 4.0), (3, 14.0), (4, 14.0)])
def test_zoom_in_with_sparse_noisy_detector_does_not_hit_target(seed, v_t):
    """Zooming to 5% with sparse noisy detections and biased K approaches safely without colliding."""
    br, o = _fc_run(seed, zoom=0.05, v_t=v_t)
    last = o[o[:, 0] > 50.0]
    assert o[:, 1].min() > 2.0 and np.median(last[:, 1]) < 12.0
    assert np.median(last[:, 2]) == pytest.approx(v_t, abs=0.8)


# ---------------------------------------------------------------------------------------------------------------------
# Kalman-filter visual follow with scale-invariant log range law, altitude control, and center integral
# ---------------------------------------------------------------------------------------------------------------------
from sim.follow_film_sim import SimCfg, metrics, simulate   # noqa: E402


def _true_h(L, t0):
    m = L[:, 0] >= t0
    return L[m, 16], L[m, 14], L[m, 15]


@pytest.mark.parametrize("zoom", [0.05, 0.10, 0.20])
def test_v2_holds_zoom_size_centred_and_smooth(zoom):
    """Maintains target zoom height within +/-5% and centers bbox within +/-10 px smoothly."""
    br, L = simulate(SimCfg(zoom=lambda t: zoom, T=45.0, prior_err=0.7))
    h, cx, cy = _true_h(L, 25.0)
    assert np.median(np.abs(np.log(h / zoom))) < 0.05
    assert np.percentile(np.abs(cx), 90) < 10.0 and np.percentile(np.abs(cy), 90) < 10.0
    m = metrics(L, 25.0)
    assert m["j_rms"] < 4.0 and m["a_rms"] < 0.6 and m["hold"] == 0.0
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    assert r.min() > 0.6 * 0.25 * 1455.0 / (zoom * 1080.0)             # no overshoot past 60% of target range


def test_v2_zoom_steps_in_and_out():
    """Zoom steps 10 -> 5 -> 20 -> 10% each converge within 12 s without losing track or colliding."""
    sched = lambda t: 0.10 if t < 30 else (0.05 if t < 45 else (0.20 if t < 60 else 0.10))      # noqa: E731
    br, L = simulate(SimCfg(zoom=sched, T=75.0))
    t, h = L[:, 0], L[:, 16]
    for t_end, z in ((30.0, 0.10), (45.0, 0.05), (60.0, 0.20), (75.0, 0.10)):
        w = (t > t_end - 3.0) & (t <= t_end)
        assert np.median(np.abs(np.log(h[w] / z))) < 0.08, (t_end, np.median(h[w]))
    assert L[:, 18].max() == 0.0
    assert np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1).min() > 1.0


def test_v2_wrong_K_scale_does_not_rush_into_target():
    """Even when initial range estimate is 0.37x true range (biased K), scale-invariant log law prevents rushing into the target."""
    br, L = simulate(SimCfg(r0=84.0, r0_bias=0.37, zoom=lambda t: 0.05, T=70.0))
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    v_rel = -np.gradient(r, L[:, 0])
    assert np.all(v_rel[r > 10.0] < 0.5 * r[r > 10.0] + 1.0) and v_rel.max() < 9.0
    r_star = 0.25 * 1455.0 / (0.05 * 1080.0)
    assert r.min() > 0.7 * r_star
    h, cx, _ = _true_h(L, 60.0)
    assert np.median(np.abs(np.log(h / 0.05))) < 0.1


def test_v2_target_lower_drone_descends_to_centre_it():
    """When the target is 6.9 m lower with a level camera, the drone descends to center it vertically."""
    br, L = simulate(SimCfg(dz0=6.9, zoom=lambda t: 0.10, T=45.0))
    h, cx, cy = _true_h(L, 35.0)
    assert np.median(np.abs(np.log(h / 0.10))) < 0.06 and np.percentile(np.abs(cy), 90) < 15.0
    assert abs(L[-1, 3] - L[-1, 9]) < 0.5


def test_v2_fc_yaw_offset_removed_by_image_integral():
    """Image center integral removes a 3 deg flight-controller yaw bias so the bbox stays centered."""
    br, L = simulate(SimCfg(yaw_fc_bias_deg=-3.0, zoom=lambda t: 0.05, T=40.0))
    _, cx, _ = _true_h(L, 25.0)
    assert np.percentile(np.abs(cx), 90) < 8.0


def test_v2_lost_when_too_close_backs_off_and_reacquires():
    """When bbox is lost for 3 s at close range (30% zoom), the drone avoids closing blindly and reacquires cleanly."""
    br, L = simulate(SimCfg(zoom=lambda t: 0.30, T=45.0, force_lost=lambda t: 30.0 <= t < 33.0))
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    t = L[:, 0]
    w = (t >= 30.0) & (t < 33.0)
    assert r[w].min() > 0.8 * r[(t > 29.0) & (t < 30.0)].mean()
    assert L[t > 36.0, 18].max() == 0.0 and np.isfinite(L[-1, 16])


def test_v2_target_braking_at_6m_no_collision():
    """Target accelerating 14 -> 20 m/s then braking at -2 m/s^2 to 8 m/s at 5% zoom causes no collision or track loss."""
    prof = lambda t: 14.0 if t < 20 else (min(20.0, 14 + 1.5 * (t - 20)) if t < 35 else max(8.0, 20 - 2.0 * (t - 35)))  # noqa
    br, L = simulate(SimCfg(speed_profile=prof, zoom=lambda t: 0.05, T=50.0))
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    assert r[L[:, 0] > 15.0].min() > 2.5 and L[L[:, 0] > 15.0, 18].max() == 0.0


def test_v2_plan_acceleration_is_continuous():
    """Per-bbox plan shapes acceleration continuously rather than bang-bang."""
    from core.visual_follow import VisualFollow
    v0, vc = np.array([10.0, 0.0, 0.0]), np.array([10.5, 0.2, 0.0])
    tau = np.arange(0.0, 3.0, 0.1)
    v, a = VisualFollow._shape_rows(v0, vc, tau, PRM, 0.35)
    np.testing.assert_allclose(v[0], v0)
    assert np.linalg.norm(a[0]) == pytest.approx(np.linalg.norm(vc - v0) / 0.35, rel=1e-6)
    np.testing.assert_allclose(v[-1], vc, atol=0.01)
    vbig = np.array([20.0, 0.0, 0.0])                                          # large velocity step stays within a_max
    v, a = VisualFollow._shape_rows(v0, vbig, tau, PRM, 0.35)
    assert np.all(np.linalg.norm(a, axis=1) <= PRM.a_max_mps2 + 1e-9)
    assert np.all(np.abs(np.diff(np.linalg.norm(a, axis=1))) <= PRM.a_max_mps2 * 0.3 + 1e-9)


def test_v2_K_estimated_online_from_relative_motion():
    """Online EKF estimates ln(K) from relative motion when initial K is biased while still converging to target zoom."""
    K_true = 0.25 * 1455.6 / 1080.0
    br, L = simulate(SimCfg(r0=84.0, r0_bias=0.37, zoom=lambda t: 0.05 if t < 40 else 0.10, T=60.0))
    assert 0.55 < br.last_phase.K / K_true < 1.3, br.last_phase.K / K_true
    h, _, _ = _true_h(L, 52.0)
    assert np.median(np.abs(np.log(h / 0.10))) < 0.08


@pytest.mark.parametrize("seed", [1, 2])
def test_v2_very_close_noisy_bbox_no_collision(seed):
    """At close range (30% zoom) with +/-30% bbox jitter, avoids collision and errs on the safe side."""
    br, L = simulate(SimCfg(zoom=lambda t: 0.30, T=45.0, near_noise_rel=0.3, seed=seed))
    r = np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
    assert r.min() > 0.7 and L[:, 18].max() == 0.0
    h, _, _ = _true_h(L, 30.0)
    assert -0.25 < np.median(np.log(h / 0.30)) < 0.03


def test_v2_bearing_update_moves_target_only_across_line_of_sight():
    """Bearing updates adjust target position only perpendicular to the line of sight, leaving range and ln(K) unchanged."""
    import math as _m
    from core.visual_follow import _TargetKF, _rot_cov
    pd = np.zeros(2)
    e_old = np.array([_m.cos(_m.radians(4.0)), _m.sin(_m.radians(4.0))])
    P0 = np.zeros((5, 5))
    P0[:2, :2] = _rot_cov(e_old, 6.0, 0.1)
    P0[2:4, 2:4] = np.eye(2) * 2.0
    P0[4, 4] = 0.16
    P0[:2, 4] = P0[4, :2] = 16.0 * 0.16 * e_old
    kf = _TargetKF(0.0, np.array([16.0, 0.0, -10.0, 0.0, -1.3]), P0, 0.2, 0.0)
    e_m = np.array([1.0, 0.0])
    y, H = kf.bearing_innov(pd, _m.radians(1.0))
    x0 = kf.x.copy()
    kf.update(y, H, 0.006 ** 2, freeze_lam=True, perp_to=e_m)
    d = kf.x[:2] - x0[:2]
    assert abs(d @ e_m) < 1e-9 and abs(d[1]) == pytest.approx(16.0 * _m.radians(1.0), rel=0.2)
    assert kf.x[4] == x0[4]


def test_v2_tilted_camera_keeps_target_vertically_centred_while_zooming():
    """With a tilted camera (9.5 deg), vertical feedforward keeps the target vertically centered across zoom steps."""
    from sim.follow_film_sim import gz_prm
    sched = lambda t: 0.1 if t < 30 else (0.2 if t < 50 else 0.05)                # noqa: E731
    br, L = simulate(SimCfg(zoom=sched, T=70.0, dz0=5.0, prm=gz_prm(cam_tilt_deg=9.5)))
    cy = L[L[:, 0] > 2.0, 15]
    assert np.nanpercentile(np.abs(cy), 90) < 30.0 and np.isfinite(cy).all()


def _zoom_out_fast(t):
    """Rapid zoom-out schedule: 7% -> 6% -> 4% -> 3% -> 1%."""
    if t < 18.0:
        return 0.07
    if t < 18.5:
        return 0.06
    if t < 19.0:
        return 0.04
    if t < 19.5:
        return 0.03
    return 0.01


def test_v2_stale_drone_position_does_not_fake_a_slow_target():
    """Stalled GPS position fixes (1.6 s) are extrapolated by StateHistory so target velocity estimate stays accurate without entering HOLD."""
    vts = []

    def rec(t, br):
        vf = br.last_phase
        if vf is not None and vf.kf is not None and 17.0 <= t <= 22.0:
            vts.append(float(vf.v_ff[0]))

    br, L = simulate(SimCfg(T=45.0, zoom=_zoom_out_fast, pos_stall=(17.6, 19.2), on_step=rec))
    vf = br.last_phase
    t = L[:, 0]
    assert min(vts) > -15.0 and max(vts) < -13.0
    assert L[t > 17.0, 18].max() == 0                          # never enters HOLD
    r = np.linalg.norm(L[:, 7:9] - L[:, 1:3], axis=1)
    r_star = vf.K / 0.01
    assert abs(np.median(r[t > 40.0]) - r_star) < 0.25 * r_star   # backs off to 1% zoom range accurately


def test_v2_prediction_behind_drone_recovers_instead_of_holding_forever():
    """If filter prediction jumps behind the drone, consecutive bearing-gate rejections trigger a resync instead of permanent HOLD."""
    from dataclasses import replace
    from core.visual_follow import VisualFollowConfig
    done = []

    def corrupt(t, br):
        vf = br.last_phase
        if not done and t >= 25.0 and vf is not None and vf.kf is not None:
            vf.kf.x[0] += 15.0                                   # push predicted target ~10 m behind drone (moving -East)
            vf.kf.x[2] += 7.0                                    # and 7 m/s slower than true speed
            done.append(t)

    res = {}
    for name, kw in (("fix", {}), ("old", dict(bearing_resync_n=10 ** 9))):
        done.clear()
        br, L = simulate(SimCfg(T=45.0, zoom=lambda t: 0.07, on_step=corrupt, vf_cfg=replace(VisualFollowConfig(), **kw)))
        res[name] = (br.last_phase, L)
    vf, L = res["fix"]
    t = L[:, 0]
    r = np.linalg.norm(L[:, 7:9] - L[:, 1:3], axis=1)
    assert vf.n_resync >= 1 and vf.mode == MODE_TRACK
    assert L[t > 27.0, 18].max() == 0 and abs(L[-1, 14]) < 30.0  # no HOLD after 2 s and bbox re-centered
    assert abs(r[-1] - vf.K / 0.07) < 1.5 and r[t > 25.0].min() > 2.0
    vf_old, L_old = res["old"]
    assert vf_old.mode == MODE_HOLD                               # without resync: stuck in HOLD
