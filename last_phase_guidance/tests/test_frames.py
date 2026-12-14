from __future__ import annotations

import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import frames  # noqa: E402
from interceptor_guidance.guidance import Camera, InterceptorState, TargetObservation, default_params  # noqa: E402
from interceptor_guidance.guidance import TTSplitAccelerationGuidance  # noqa: E402
from interceptor_guidance.interception import RecoveryCamera  # noqa: E402


def _drone_chase_dir():
    for c in (os.environ.get("DRONE_CHASE_DIR"), HERE.parent):
        if c and (Path(c) / "core" / "camera_mount.py").is_file():
            return Path(c)
    return None


def body_enu(yaw, pitch_down=0.0, roll_right=0.0):
    """Build R_body_enu (FLU columns in ENU) from ENU yaw (CCW from East), pitch_down, and roll_right."""
    # Construct FRD->NED via aerospace ZYX Euler (positive pitch = nose up), then convert to FLU/ENU.
    heading = math.pi / 2 - yaw
    R_ned_frd = Rotation.from_euler("ZYX", [heading, -pitch_down, roll_right]).as_matrix()
    return frames.T_ENU_NED @ R_ned_frd @ frames.F_FLU_FRD


def axes_fixed(R_body, tilt_down_rad):
    """Fixed-mount camera axes (gimbal=False) matching core.camera_mount.camera_axes_body."""
    xb, yb, zb = R_body[:, 0], R_body[:, 1], R_body[:, 2]
    c, s = math.cos(tilt_down_rad), math.sin(tilt_down_rad)
    return c * xb - s * zb, yb, s * xb + c * zb


def test_library_unchanged():
    for line in (HERE / "interceptor_guidance" / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name


def test_forward_level_camera_gives_library_R_bc():
    for yaw in (0.0, 0.7, math.pi / 2, -2.0):
        R = body_enu(yaw)
        assert np.allclose(frames.R_bc_from_axes(R, axes_fixed(R, 0.0)), frames.R_BC_FORWARD, atol=1e-12)


def test_R_eb_maps_forward_axis():
    R = body_enu(math.pi / 2, pitch_down=0.3, roll_right=0.2)      # Nose pointing North
    fwd_ned = frames.R_eb_ned(R) @ np.array([1.0, 0, 0])
    assert np.allclose(fwd_ned, frames.vec_enu_to_ned(R[:, 0]))
    assert fwd_ned[2] > 0                                          # Nose-down pitch gives positive Down component


@pytest.mark.parametrize("pitch_down,roll,tilt", [(0.0, 0.0, 0.0), (0.4, 0.0, 0.3), (0.3, 0.25, -0.2), (-0.2, -0.4, 0.6)])
def test_pixel_ray_through_R_bc_matches_enu_ray(pitch_down, roll, tilt):
    """Verify NED LOS ray via R_eb @ R_bc matches the ENU ray constructed from camera axes."""
    R = body_enu(0.4, pitch_down, roll)
    ax = axes_fixed(R, tilt)
    fx = fy = 1000.0
    cx, cy = 720.0, 540.0
    for u, v in ((720.0, 540.0), (900.0, 400.0), (300.0, 1000.0)):
        ex, ey = (u - cx) / fx, (v - cy) / fy
        los_c = np.array([ex, ey, 1.0])
        los_ned = frames.R_eb_ned(R) @ frames.R_bc_from_axes(R, ax) @ los_c
        # ENU camera axes: x_cam optical axis, +ex right = -y_cam, +ey down = -z_cam
        ray_enu = ax[0] - ex * ax[1] - ey * ax[2]
        assert np.allclose(los_ned, frames.vec_enu_to_ned(ray_enu), atol=1e-12)


def test_recovery_camera_ray_with_camera_attitude():
    R = body_enu(-1.0, 0.35, 0.1)
    ax = axes_fixed(R, 0.5)
    cam = RecoveryCamera(1000.0, 1000.0, 720.0, 540.0, 1440, 1080)
    u, v = 1000.0, 300.0
    ray_ned = Rotation.from_matrix(frames.R_e_camfrd_ned(ax)).apply(cam.ray((u, v)))
    ex, ey = (u - 720.0) / 1000.0, (v - 540.0) / 1000.0
    assert np.allclose(ray_ned, frames.vec_enu_to_ned(ax[0] - ex * ax[1] - ey * ax[2]), atol=1e-12)


def test_guidance_core_runs_with_converted_inputs():
    """Target straight ahead while flying North at 10 m/s: frame 2 yields valid Northward desired velocity."""
    prm = default_params()
    prm.mass, prm.max_lift = 3.5, 3.5 * 9.80665 * 1.1575
    g = TTSplitAccelerationGuidance(prm)
    R = body_enu(math.pi / 2)
    cam = Camera(1000.0, 1000.0, 720.0, 540.0, frames.R_bc_from_axes(R, axes_fixed(R, 0.0)))
    v_ned = frames.vec_enu_to_ned([0.0, 10.0, 0.0])
    out = None
    for k, t in enumerate((10.0, 10.05, 10.10)):
        g.speed_control.observe_bbox((700.0, 530.0, 740.0, 550.0), 1440, 1080, t, 10.0)
        out = g.update(TargetObservation(7, t, 720.0, 540.0), cam,
                       InterceptorState(t, v_ned, frames.R_eb_ned(R)))
        if k == 0:
            assert not out.valid
    assert out.valid
    v_enu = frames.vec_ned_to_enu(out.desired_velocity_e)
    assert v_enu[1] > 9.0 and abs(v_enu[0]) < 0.5 and abs(v_enu[2]) < 0.5
    assert np.all(np.isfinite(out.desired_acceleration_e))


def _run_core(prm, speed=10.0, frames_n=40):
    g = TTSplitAccelerationGuidance(prm)
    R = body_enu(math.pi / 2)
    cam = Camera(1000.0, 1000.0, 720.0, 540.0, frames.R_bc_from_axes(R, axes_fixed(R, 0.0)))
    v_ned = frames.vec_enu_to_ned([0.0, speed, 0.0])
    outs = []
    for k in range(frames_n):
        t = 10.0 + 0.05 * k
        g.speed_control.observe_bbox((700.0, 530.0, 740.0, 550.0), 1440, 1080, t, speed)
        outs.append(g.update(TargetObservation(7, t, 720.0, 540.0), cam,
                             InterceptorState(t, v_ned, frames.R_eb_ned(R))))
    return g, outs


def test_speed_schedule_params_default_to_original_constants():
    from interceptor_guidance import guidance as G
    p = default_params()
    assert (p.track_speed, p.speed_accel, p.speed_accel_jerk, p.allocated_accel_jerk,
            p.hold_bbox_size, p.hold_confirm_s) == (
        G.TT_TRACK_SPEED_M_S, G.TT_SPEED_ACCEL_M_S2, G.TT_SPEED_ACCEL_JERK_M_S3,
        G.TT_ALLOCATED_ACCEL_JERK_M_S3, G.TT_HOLD_BBOX_SIZE, G.TT_HOLD_CONFIRM_S)
    g, _ = _run_core(p, frames_n=2)
    assert g.speed_control.target_speed == 20.0


def test_speed_schedule_params_follow_integrator_limits():
    """Verify speed schedule limits follow GuidanceParams rather than hardcoded module constants."""
    prm = default_params()
    prm.track_speed, prm.speed_accel = 12.0, 1.0
    g, outs = _run_core(prm, speed=5.0)
    assert g.speed_control.target_speed == 12.0 or g.speed_control.phase == "HOLD"
    assert g.speed_control.acceleration_request <= 1.0 + 1e-9
    a_speed = max(float(np.linalg.norm(o.desired_acceleration_e)) for o in outs if o.valid)
    assert a_speed <= prm.max_acceleration + 1e-9
    # Transition to HOLD when hold_bbox_size is below the test bbox size (41/1440 ~ 0.028) for hold_confirm_s
    prm2 = default_params()
    prm2.hold_bbox_size, prm2.hold_confirm_s = 0.5, 0.1
    g2, _ = _run_core(prm2)
    assert g2.speed_control.phase == "ACCELERATE"
    prm3 = default_params()
    prm3.hold_bbox_size, prm3.hold_confirm_s = 0.01, 0.1
    g3, _ = _run_core(prm3)
    assert g3.speed_control.phase == "HOLD"


@pytest.mark.skipif(_drone_chase_dir() is None, reason="drone_chase repository not found")
def test_matches_drone_chase_camera_mount_with_gimbal():
    root = str(_drone_chase_dir())
    if root not in sys.path:
        sys.path.insert(0, root)
    from core.camera_mount import camera_axes_R
    from core.visual import quat_to_R
    for pitch_down, roll in ((0.0, 0.0), (0.5, 0.0), (0.4, 0.3), (-0.3, -0.2)):
        R = body_enu(1.1, pitch_down, roll)
        assert np.allclose(quat_to_R(*Rotation.from_matrix(R).as_quat()), R, atol=1e-12)   # (x, y, z, w) convention
        ax = camera_axes_R(R, 10.0, gimbal=True)
        assert abs(math.degrees(math.asin(-ax[0][2])) - 10.0) < 1e-6    # Optical axis pitched 10 deg below horizon
        Rbc = frames.R_bc_from_axes(R, ax)
        assert np.allclose(Rbc @ Rbc.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(Rbc) - 1) < 1e-12
        fixed = camera_axes_R(R, 25.0, gimbal=False)
        assert all(np.allclose(a, b) for a, b in zip(fixed, axes_fixed(R, math.radians(25.0))))
