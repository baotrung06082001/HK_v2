from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from core.ekf import TrackerConfig
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner_api import PlannerParams
from core.zoom import Z_HOLD, Z_IDLE, Z_LIMIT_MIN, Z_NO_BBOX, Z_WAIT, ZoomController, offset_norm, scale_offset
from tests.test_approach_lock import CapturingStub
from tests.test_ros_pure import FRAME, car_stream, drone_at

IMG_H, F_Y, H_TGT = 1080.0, 720.0, 0.3          # 1440x1080 camera, 73.7 deg vertical FOV (f_y ~ 720 px), 0.3 m target height


def bbox_at(d):
    h = F_Y * H_TGT / d
    return [720.0 - h, 540.0 - h / 2, 720.0 + h, 540.0 + h / 2]      # width = 2 * height (diagonal proportional to height)


def feed(z, t0, d, n=40, dt=0.05):
    """Feed n consecutive bboxes (default 2 s) of a target at range d."""
    for k in range(n):
        z.add_bbox(t0 + k * dt, bbox_at(d), IMG_H)
    return t0 + (n - 1) * dt


G = 0.7     # ZoomConfig.step_gain


def test_ratio_law_deadband_dwell_and_limits():
    z = ZoomController()
    t = feed(z, 0.0, 30.0)
    assert z.update(t, 30.0, True, 1.0) is None and z.state == Z_IDLE            # no zoom target set: idle
    want = F_Y * H_TGT / (10.0 * IMG_H)                                           # bbox height at 10 m
    z.set_target(want)
    t = feed(z, 5.0, 30.0)
    assert z.update(t, 30.0, False, 1.0) is None and z.state == Z_WAIT           # not settled at follow point yet
    t = feed(z, 10.0, 30.0, n=20)
    assert z.update(t, 30.0, True, 1.0) is None                                   # samples span 0.95 s < 1.5 s minimum
    t = feed(z, t + 0.05, 30.0, n=20)
    d1 = z.update(t, 30.0, True, 1.0)
    assert d1 == pytest.approx(30.0 + G * 30.0 * (10.0 / 30.0 - 1.0))             # 70% step: 30 -> 16 m
    t2 = feed(z, t + 0.05, d1)
    assert z.update(t2, d1, True, 1.0) is None                                    # 3 s dwell after adjustment
    t = feed(z, 20.0, d1)
    d2 = z.update(t, d1, True, 1.0)
    assert d2 == pytest.approx(d1 + G * d1 * (10.0 / d1 - 1.0))                   # converges toward 10 m
    t = feed(z, 30.0, 10.3)                                                       # 3% error < 5% deadband: hold
    assert z.update(t, 10.0, True, 1.0) is None and z.state == Z_HOLD
    t = feed(z, 40.0, 11.0)                                                       # 9% error: adjusts using d_act
    assert z.update(t, 10.0, True, 1.0, d_act=11.0) == pytest.approx(10.0 + G * 11.0 * (10.0 / 11.0 - 1.0))
    z.set_target(1.0)                                                             # 100% zoom steps down and clamps at d_min
    d, t0 = 10.0, 50.0
    for _ in range(10):
        t = feed(z, t0, d)
        d = z.update(t, d, True, 1.0) or d
        t0 += 5.0
    assert d == pytest.approx(1.0) and z.state == Z_LIMIT_MIN
    t = feed(z, t0, 1.0)
    assert z.update(t, 1.0, True, 1.0) is None and z.state == Z_LIMIT_MIN
    assert z.update(t + 2.0, 1.0, True, 1.0) is None and z.state == Z_NO_BBOX    # lost bbox: hold current range
    z.set_target(None)
    assert z.target is None and z.update(t, 1.0, True, 1.0) is None


def test_median_rejects_outliers_and_needs_samples():
    z = ZoomController()
    z.set_target(F_Y * H_TGT / (20.0 * IMG_H))
    t = feed(z, 0.0, 30.0, n=3)
    assert z.update(t, 30.0, True, 1.0) is None                                   # fewer than 5 samples
    t = feed(z, 0.2, 30.0)
    z.add_bbox(t + 0.01, [600.0, 300.0, 610.0, 900.0], IMG_H)                    # single oversized outlier bbox
    assert z.update(t + 0.01, 30.0, True, 1.0) == pytest.approx(30.0 + G * 30.0 * (20.0 / 30.0 - 1.0), rel=1e-6)
    z.add_bbox(t + 0.1, [0.0, 300.0, 50.0, 400.0], IMG_H, 1440.0)                # touches left border: clipped and ignored
    assert len(z._samples) == 0


def test_scale_offset_keeps_viewing_direction():
    dx, dy, h = scale_offset(-30.0, 4.0, 10.0, 8.0)
    assert offset_norm(dx, dy, h) == pytest.approx(8.0)
    np.testing.assert_allclose(np.array([dx, dy, h]) / 8.0, np.array([-30.0, 4.0, 10.0]) / offset_norm(-30, 4, 10))
    with pytest.raises(ValueError):
        scale_offset(0.0, 0.0, 0.0, 5.0)


def test_pipeline_zoom_closes_in_then_backs_off_open_loop():
    """Open-loop pipeline zoom: keeps default 30 m when unset, closes in and backs off within +/-5% when zoom target changes."""
    prm = replace(PlannerParams(), offset_dx_m=-30.0, offset_dy_m=0.0, offset_h_m=0.0, safe_dist_m=1.0)
    pipe = ChasePipeline(FRAME, TrackerConfig(model="cv"), prm, planner=CapturingStub(),
                         cfg=PipelineConfig(plan_period_s=0.5, lock_approach=False), clock="SIM")
    for m in car_stream(0.0, 5.0):
        pipe.ingest(m)
    pipe.go(5.0, drone_at(5.0))

    def run(t0, t1):
        t = t0
        while t < t1:
            p, v, y = pipe.plan.at(t)
            f = pipe.follow_point(t)
            d = float(np.linalg.norm(p - f[2]))
            pipe.add_detection(dict(t=t, state="TRACK", bbox=bbox_at(d), height=IMG_H))
            pipe.step(t, replace(drone_at(t), p_enu=p, v_enu=f[1]))
            t = round(t + 0.05, 6)
        return d

    d = run(5.05, 25.0)
    assert pipe.follow_dist_m == pytest.approx(30.0) and pipe.zoom.n_updates == 0     # unset zoom keeps initial offset
    f = pipe.follow_point(25.0)
    assert pipe.settled(25.0, replace(drone_at(25.0), p_enu=f[0], v_enu=f[1]))
    assert abs(d - 30.0) < 1.5
    for d_want, t0, t1 in ((12.0, 25.0, 47.0), (20.0, 47.0, 62.0)):                  # close in, then back off
        pipe.set_zoom(F_Y * H_TGT / (d_want * IMG_H))
        d = run(t0, t1)
        assert abs(d / d_want - 1.0) <= 0.05, (d_want, d, pipe.status())
        assert pipe.status()["zoom_state"] in (Z_HOLD, "adjusting")
    assert pipe.zoom.n_updates >= 2 and any("zoom bbox" in n for n in pipe.notes)


def test_model_mode_needs_no_fresh_bbox():
    """With sparse detections, K (diagonal * range) plus historical height/diagonal ratio predicts bbox height without needing 5 fresh samples."""
    z = ZoomController()
    feed(z, 0.0, 30.0, n=6)                                       # older bboxes establish height/diagonal = 1/sqrt(5) (width = 2*height)
    z.set_target(F_Y * H_TGT / (10.0 * IMG_H))                    # target bbox at 10 m
    K = math.sqrt(5.0) * F_Y * H_TGT                              # diagonal * range constant for this target
    d = z.update(100.0, 30.0, True, 1.0, d_act=30.0, K_px_m=K, img_h=IMG_H)      # last bbox was 100 s ago
    assert d == pytest.approx(30.0 + G * 30.0 * (10.0 / 30.0 - 1.0))
    assert z.update(101.0, d, True, 1.0, d_act=d, K_px_m=K, img_h=IMG_H) is None    # dwell
    assert z.update(110.0, 10.2, True, 1.0, d_act=10.2, K_px_m=K, img_h=IMG_H) is None and z.state == Z_HOLD
