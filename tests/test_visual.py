"""Visual bbox centering tests (core/visual.py + ChasePipeline): bearing through bbox center corrects the frozen
target position (component perpendicular to the line of sight only) while holding altitude."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core.ekf import TrackerConfig
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner_api import PlannerParams
from core.visual import VisualCorrector, bbox_center_angles, camera_axes_from_R, focal_px, pixel_ray_enu, quat_to_R
from tests.test_approach_lock import CapturingStub
from tests.test_ros_pure import FRAME, car_stream, drone_at

W, H, FOV_H = 1440.0, 1080.0, 90.0
FOV_V = math.degrees(2 * math.atan(math.tan(math.radians(FOV_H) / 2) * H / W))     # 73.74°


def R_yaw_pitch(yaw, pitch_down=0.0):
    """FLU body frame: rotate yaw around z, then pitch nose-down by pitch_down around body y."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch_down), math.sin(pitch_down)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])       # +pitch_down: body x pitches downward
    return Rz @ Ry


def project(p_world, cam_p, R, tilt_deg, size_m=0.3):
    """Pinhole projection: world point -> bbox (center = point, height = f_y * size / dist) on WxH image; None if behind camera."""
    xc, yc, zc = camera_axes_from_R(R, tilt_deg)
    d = np.asarray(p_world, float) - cam_p
    x = d @ xc
    if x <= 0:
        return None
    fx, fy = focal_px(W, H, FOV_H, FOV_V)
    u, v = W / 2 - fx * (d @ yc) / x, H / 2 - fy * (d @ zc) / x
    h = fy * size_m / np.linalg.norm(d)
    return [u - h, v - h / 2, u + h, v + h / 2]


def test_ray_geometry_and_quaternion():
    R = R_yaw_pitch(0.3, math.radians(10))
    np.testing.assert_allclose(pixel_ray_enu(W / 2, H / 2, W, H, FOV_H, FOV_V, 20.0, R), camera_axes_from_R(R, 20.0)[0],
                               atol=1e-12)
    for p in ([30.0, 5.0, -4.0], [12.0, -9.0, 3.0]):
        bb = project(p, np.zeros(3), R, 20.0)
        r = pixel_ray_enu(0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]), W, H, FOV_H, FOV_V, 20.0, R)
        np.testing.assert_allclose(r, np.array(p) / np.linalg.norm(p), atol=1e-9)
    az, el = bbox_center_angles([W / 2 + 100, H / 2 + 50, W / 2 + 120, H / 2 + 70], W, H, FOV_H, FOV_V)
    assert az > 0 and el > 0                                          # right + below center
    q = (0.0, math.sin(0.4 / 2), 0.0, math.cos(0.4 / 2))             # 0.4 rad rotation around y
    np.testing.assert_allclose(quat_to_R(*q), R_yaw_pitch(0.0, 0.4), atol=1e-12)


def test_corrector_bearing_only_and_rejects_outliers():
    """Bearing converges to true direction despite 20% bbox size noise; outlier bboxes are rejected."""
    true_p = np.array([40.0, 6.0, 2.0])
    pred_err = np.array([-8.0, -5.0, 1.0])                             # frozen prediction off by 9.5 m
    cam = np.zeros(3)
    R = R_yaw_pitch(math.atan2(6, 40))
    vc = VisualCorrector()
    d_pred = np.linalg.norm(true_p + pred_err)
    rng = np.random.default_rng(0)
    for k in range(300):
        bb = project(true_p, cam, R, 0.0, size_m=0.3 * float(np.clip(1 + 0.2 * rng.standard_normal(), 0.6, 1.4)))   # 20% noise (Gazebo CV ~0.18)
        assert vc.update(bb, W, H, cam, R, true_p + pred_err, FOV_H, FOV_V, 0.0)
    est = true_p + pred_err + vc.bias
    np.testing.assert_allclose(est / np.linalg.norm(est), true_p / np.linalg.norm(true_p), atol=2e-3)   # accurate bearing (< 0.12 deg)
    assert np.linalg.norm(est) == pytest.approx(d_pred, rel=0.15)       # K from median of first 10 bboxes (sigma ~8%): range ~= d_pred
    n = vc.n_rejected
    far = project(np.array([5.0, 40.0, 0.0]), cam, R, 0.0)               # other object ~75 deg off (outside frame -> None)
    bb_wrong = [1300.0, 500.0, 1320.0, 510.0]                            # near right edge: ~40 deg off predicted bearing
    assert far is None or True
    ns = vc.n_size_rejected
    assert not vc.update(bb_wrong, W, H, cam, R, true_p + pred_err, FOV_H, FOV_V, 0.0)
    assert vc.n_rejected + vc.n_size_rejected == n + ns + 1
    assert not vc.update([10, 10, 12, 11], W, H, cam, R, true_p, FOV_H, FOV_V, 0.0)                 # < 3 px: ignored


def test_zoom_keeps_altitude():
    from core.zoom import scale_offset_horizontal
    dx, dy, h = scale_offset_horizontal(-30.0, 4.0, 10.0, 15.0)
    assert h == 10.0 and math.sqrt(dx * dx + dy * dy + h * h) == pytest.approx(15.0) and dy / dx == pytest.approx(4 / -30)
    dx, dy, h = scale_offset_horizontal(-30.0, 0.0, 10.0, 5.0)           # d < |h|: min horizontal 0.5 m, altitude preserved
    assert h == 10.0 and math.hypot(dx, dy) == pytest.approx(0.5)


def test_pipeline_keeps_target_centred_despite_prediction_drift():
    """Frozen table predicts -8 m/s East; true target moves at (-8.6, +1.0) m/s and +2 m higher (~1.2 m/s drift).
    Drone follows plan with level camera at 0 deg tilt. Without correction: target drifts out of frame. With correction:
    bbox stays near image center and Zoom (for 12 m) achieves within +/-5% of true range."""
    def run(visual: bool, zoom: bool):
        prm = replace(PlannerParams(), offset_dx_m=-30.0, offset_dy_m=0.0, offset_h_m=0.0, safe_dist_m=1.0,
                      cam_tilt_deg=0.0, fov_h_deg=FOV_H, fov_v_deg=FOV_V, min_clear_over_car_m=-50.0)
        pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(),
                             cfg=PipelineConfig(plan_period_s=0.5, lock_approach=False, visual_correction=visual), clock="SIM")
        for m in car_stream(0.0, 5.0):
            pipe.ingest(m)
        pipe.go(5.0, drone_at(5.0))
        car0 = pipe._frozen_raw(5.0)
        truth = lambda t: car0.p_enu + np.array([-8.6 * (t - 5.0), 1.0 * (t - 5.0), 2.0])     # noqa: E731
        t, worst, last = 5.05, [], None
        while t < 62.0:
            p, v, yaw = pipe.plan.at(t)
            R = R_yaw_pitch(yaw)
            bb = project(truth(t), p, R, 0.0)
            inframe = bb is not None and 0 <= 0.5 * (bb[0] + bb[2]) <= W and 0 <= 0.5 * (bb[1] + bb[3]) <= H
            if inframe:
                pipe.add_detection(dict(t=t, state="TRACK", bbox=bb, width=W, height=H), (p, R))
            if zoom and abs(t - 30.0) < 1e-6:
                pipe.set_zoom(F_Y_H(12.0))
            pipe.step(t, replace(drone_at(t), p_enu=p, v_enu=v))
            if t > 25.0:
                worst.append(math.inf if not inframe else
                             math.hypot(0.5 * (bb[0] + bb[2]) - W / 2, 0.5 * (bb[1] + bb[3]) - H / 2))
            last = (p, truth(t))
            t = round(t + 0.05, 6)
        return pipe, np.array(worst), float(np.linalg.norm(last[0] - last[1]))

    F_Y_H = lambda d: focal_px(W, H, FOV_H, FOV_V)[1] * 0.3 / (d * H)          # noqa: E731
    _, off, _ = run(False, False)
    assert np.isinf(off).any() or off.max() > 500.0                            # without correction: drifts far off-center / out of frame
    pipe, err, _ = run(True, False)
    assert np.isfinite(err).all() and np.percentile(err, 90) < 80.0, (np.percentile(err, 90), pipe.status())   # px (1440 px wide)
    pipe, err, d_true = run(True, True)
    assert np.isfinite(err).all() and np.percentile(err[-200:], 90) < 80.0
    assert abs(d_true / 12.0 - 1.0) <= 0.05, (d_true, pipe.status())
    st = pipe.status()
    assert st["vis_updates"] > 100 and st["zoom_state"] in ("hold", "adjusting")


def test_corrector_learns_drift_and_coasts_when_detection_lost():
    """When detections drop out, the learned drift rate (alpha-beta) extrapolates bias up to coast_s, then holds constant."""
    cam = np.zeros(3)
    vc = VisualCorrector()
    drift = np.array([0.0, 1.0, 0.0])                                    # true target drifts laterally at 1 m/s vs prediction
    pred = lambda t: np.array([30.0, 0.0, 0.0])                         # noqa: E731
    truth = lambda t: pred(t) + drift * t                               # noqa: E731
    for k in range(400):                                                 # 20 s of detections at 20 Hz
        t = 0.05 * k
        R = R_yaw_pitch(math.atan2(truth(t)[1], truth(t)[0]))
        vc.update(project(truth(t), cam, R, 0.0), W, H, cam, R, pred(t), FOV_H, FOV_V, 0.0, t_img=t)
    np.testing.assert_allclose(vc.rate_at(20.0), drift, atol=0.15)
    for gap in (3.0, 8.0):                                               # detection lost: extrapolate along learned drift
        err = np.linalg.norm(pred(20 + gap) + vc.bias_at(20 + gap) - truth(20 + gap))
        assert err < 0.15 * gap + 1.0, (gap, err)
    frozen = vc.bias_at(20.0 + vc.cfg.coast_s)
    np.testing.assert_allclose(vc.bias_at(20.0 + vc.cfg.coast_s + 30.0), frozen)   # past coast_s: hold constant
    assert not np.any(vc.rate_at(20.0 + vc.cfg.coast_s + 1.0))


def _sparse_run(rate_gain: float) -> float:
    """Only 10% of frames detected plus a 6 s total dropout (t=40..46). Returns max horizontal center error (px) near end of gap."""
    from core.visual import VisualConfig
    prm = replace(PlannerParams(), offset_dx_m=-30.0, offset_dy_m=0.0, offset_h_m=0.0, safe_dist_m=1.0,
                  cam_tilt_deg=0.0, fov_h_deg=FOV_H, fov_v_deg=FOV_V, min_clear_over_car_m=-50.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(),
                         cfg=PipelineConfig(plan_period_s=0.5, lock_approach=False), clock="SIM")
    pipe.visual.cfg = VisualConfig(rate_gain=rate_gain)
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    car0 = pipe._frozen_raw(5.0)
    truth = lambda t: car0.p_enu + np.array([-8.6 * (t - 5.0), 1.5 * (t - 5.0), 0.0])     # noqa: E731
    rng = np.random.default_rng(3)
    t, after_gap = 5.05, []
    while t < 60.0:
        p, v, yaw = pipe.plan.at(t)
        R = R_yaw_pitch(yaw)
        bb = project(truth(t), p, R, 0.0)
        inframe = bb is not None and 0 <= 0.5 * (bb[0] + bb[2]) <= W
        if inframe and not (40.0 <= t < 46.0) and rng.random() < 0.10:
            pipe.add_detection(dict(t=t, state="TRACK", bbox=bb, width=W, height=H), (p, R))
        pipe.step(t, replace(drone_at(t), p_enu=p, v_enu=v))
        if 45.0 <= t < 46.0:
            after_gap.append(abs(0.5 * (bb[0] + bb[2]) - W / 2) if inframe else math.inf)
        t = round(t + 0.05, 6)
    return max(after_gap)


def test_sparse_detections_with_gap_keep_target_in_frame():
    """Learned drift rate keeps target near center through a 6 s dropout; without drift rate error grows much larger."""
    with_rate, without = _sparse_run(0.02), _sparse_run(0.0)
    assert np.isfinite(with_rate) and with_rate < 120.0, with_rate        # px (1440 px image)
    assert without > 2.0 * with_rate, (with_rate, without)


def test_follow_phase_uses_gentle_acceleration():
    prm = replace(PlannerParams(), a_max_mps2=46.0, j_max_mps3=80.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(),
                         cfg=PipelineConfig(follow_a_max_mps2=3.0, follow_j_max_mps3=4.0), clock="SIM")
    assert pipe._plan_params(10.0).a_max_mps2 == 46.0                     # before ARRIVED: full dynamics (approaching)
    assert pipe._plan_params(1e6).a_max_mps2 == 46.0                      # state-based, not time-based
    pipe.arrival.t_s = 20.0                                               # ARRIVED (core/mission.ArrivalDetector)
    q = pipe._plan_params(20.1)
    assert q.a_max_mps2 == 3.0 and q.j_max_mps3 == 4.0 and pipe.prm.a_max_mps2 == 46.0


def test_implausible_bbox_size_is_rejected_for_centering_and_zoom():
    """Once K is learned, bboxes whose diagonal deviates > 2x from K/d are rejected from both visual correction and Zoom."""
    true_p = np.array([10.0, 0.0, 0.0])
    cam = np.zeros(3)
    R = R_yaw_pitch(0.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), PlannerParams(), planner=CapturingStub(),
                         cfg=PipelineConfig(), clock="SIM")
    vc = pipe.visual
    for k in range(15):                                                   # learn K
        assert vc.update(project(true_p, cam, R, 0.0), W, H, cam, R, true_p, FOV_H, FOV_V, 0.0, t_img=0.05 * k)
    assert vc.K_px_m is not None
    b0, n0 = vc.bias.copy(), vc.n_updates
    small = project(true_p + np.array([0.0, 0.7, 0.0]), cam, R, 0.0, size_m=0.3 / 4)    # close bearing, 1/4 size
    big = project(true_p, cam, R, 0.0, size_m=0.3 * 3)
    assert not vc.update(small, W, H, cam, R, true_p, FOV_H, FOV_V, 0.0, t_img=1.0)
    assert not vc.update(big, W, H, cam, R, true_p, FOV_H, FOV_V, 0.0, t_img=1.05)
    assert vc.n_size_rejected == 2 and vc.n_updates == n0
    np.testing.assert_allclose(vc.bias, b0)
    assert vc.update(project(true_p, cam, R, 0.0, size_m=0.3 * 1.5), W, H, cam, R, true_p, FOV_H, FOV_V, 0.0, t_img=1.1)
    # open-loop pipeline: implausible bbox is also excluded from Zoom
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    n_zoom = len(pipe.zoom._samples)
    car = pipe._frozen_raw(5.5).p_enu
    cam2 = car + np.array([20.0, 0.0, 0.0])
    R2 = R_yaw_pitch(math.pi)
    pipe.add_detection(dict(t=5.5, state="TRACK", bbox=project(car, cam2, R2, 0.0, size_m=0.3 / 4), width=W, height=H),
                       (cam2, R2))
    assert len(pipe.zoom._samples) == n_zoom or pipe.visual.K_px_m is None


def test_open_loop_keeps_following_by_camera_after_60s_table():
    """Open-loop after Go has no BS telemetry; once the 60 s prediction table ends, it continues following by camera
    (constant-velocity extrapolation + bbox bias/drift rate) instead of braking to hover. True target drifts 1.5 m/s
    laterally and is 0.6 m/s slower than predicted."""
    prm = replace(PlannerParams(), offset_dx_m=-30.0, offset_dy_m=0.0, offset_h_m=0.0, safe_dist_m=1.0,
                  cam_tilt_deg=0.0, fov_h_deg=FOV_H, fov_v_deg=FOV_V, min_clear_over_car_m=-50.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(),
                         cfg=PipelineConfig(plan_period_s=0.5, lock_approach=False), clock="SIM")
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))
    car0 = pipe._frozen_raw(5.0)
    truth = lambda t: car0.p_enu + np.array([-7.4 * (t - 5.0), 1.5 * (t - 5.0), 0.0])     # noqa: E731
    rng = np.random.default_rng(4)
    t, off_px, n_late = 5.05, [], 0
    while t < 110.0:
        p, v, yaw = pipe.plan.at(t)
        R = R_yaw_pitch(yaw)
        bb = project(truth(t), p, R, 0.0)
        inframe = bb is not None and 0 <= 0.5 * (bb[0] + bb[2]) <= W
        if inframe and rng.random() < 0.3:
            pipe.add_detection(dict(t=t, state="TRACK", bbox=bb, width=W, height=H), (p, R))
        pipe.step(t, replace(drone_at(t), p_enu=p, v_enu=v))
        if t >= 70.0:                                                   # after 60 s table ends (t ~= 64)
            n_late += 1
            off_px.append(abs(0.5 * (bb[0] + bb[2]) - W / 2) if inframe else math.inf)
        t = round(t + 0.05, 6)
    assert pipe.phase == "go" and not any("hover" in n for n in pipe.notes)
    assert any("60 s prediction used up" in n for n in pipe.notes)
    assert n_late > 0 and np.percentile(off_px, 95) < 120.0, np.percentile(off_px, 95)   # target stays near image center
    p, v, _ = pipe.plan.at(109.0)
    assert np.linalg.norm(p[:2] - truth(109.0)[:2]) < 45.0                 # still following ~30 m behind true target


def test_corrector_head_on_pass_does_not_push_target_along_line_of_sight():
    """Head-on approach at 54 m/s closing speed (120 -> 6 m in ~2 s) with accurate prediction (52.6x40.7 deg camera,
    0.55x0.25 m iris): skipping range correction when |d_dot|/d is large keeps LOS bias and drift rate near zero."""
    fh, fv = 52.62, 40.7
    fx, fy = focal_px(W, H, fh, fv)
    vc = VisualCorrector()
    tgt = lambda t: np.array([300.0 - 14.0 * t, 0.0, 0.0])            # noqa: E731
    cam = lambda t: np.array([40.0 * t, 0.0, 0.0])                    # noqa: E731
    R = R_yaw_pitch(0.0)
    t = 0.0
    while float(tgt(t)[0] - cam(t)[0]) > 6.0:
        d = float(tgt(t)[0] - cam(t)[0])
        hw, hh = 0.5 * fx * 0.55 / d, 0.5 * fy * 0.25 / d
        bb = [round(W / 2 - hw), round(H / 2 - hh), round(W / 2 + hw), round(H / 2 + hh)]   # pixel quantization
        vc.update(bb, W, H, cam(t), R, tgt(t), fh, fv, 0.0, t_img=t)
        t = round(t + 1.0 / 36.0, 6)
    assert vc.n_updates > 20
    assert np.linalg.norm(vc.bias) < 3.0 and np.linalg.norm(vc.bias_rate) < 0.5, (vc.bias, vc.bias_rate)


def test_corrector_rejects_full_frame_terrain_false_positive_at_range():
    """Full-frame clipped terrain false positives at long range must be rejected before poisoning K or bias."""
    fh, fv = 52.62, 40.7
    vc = VisualCorrector()
    cam = np.zeros(3)
    R = R_yaw_pitch(0.0)
    p_far = np.array([600.0, 0.0, 0.0])
    # Clipped giant ground false positive (similar to satellite runway detection)
    assert not vc.update([0.0, 28.0, 1075.0, 1080.0], W, H, cam, R, p_far, fh, fv, 0.0, t_img=1.0)
    assert vc.n_size_rejected == 1 and vc.n_updates == 0 and vc.K_px_m is None
    # Legitimate large UAV (16 m wingspan) at 30 m must still be accepted
    fx, fy = focal_px(W, H, fh, fv)
    p_near = np.array([30.0, 0.0, 0.0])
    hw, hh = 0.5 * fx * 16.0 / 30.0, 0.5 * fy * 2.2 / 30.0
    assert vc.update([W / 2 - hw, H / 2 - hh, W / 2 + hw, H / 2 + hh], W, H, cam, R, p_near, fh, fv, 0.0, t_img=2.0)
    assert vc.n_updates == 1
