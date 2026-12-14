import math

import numpy as np
import pytest

from core.camera_mount import camera_axes_R, gimbal_angle_rad, mount_kw
from core.planner_api import PlannerParams
from core.visual import camera_axes_from_R, pixel_ray_enu, quat_to_R


def R_zyx(yaw, pitch_down, roll):
    """Body FLU-to-ENU rotation: yaw about z, pitch about y (+ nose down), roll about x."""
    cz, sz, cy, sy, cx, sx = math.cos(yaw), math.sin(yaw), math.cos(pitch_down), math.sin(pitch_down), math.cos(roll), math.sin(roll)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return Rz @ Ry @ Rx


def elev_deg(v):
    return math.degrees(math.asin(np.clip(v[2] / np.linalg.norm(v), -1, 1)))


@pytest.mark.parametrize("tilt", [0.0, 20.0, -15.0, 60.0])
@pytest.mark.parametrize("yaw,pitch,roll", [(0.0, 0.0, 0.0), (1.0, 0.5, 0.0), (-2.0, -0.4, 0.3), (0.3, 1.2, -0.5),
                                            (2.5, 0.2, 0.9)])
def test_gimbal_holds_optical_axis_elevation(tilt, yaw, pitch, roll):
    R = R_zyx(yaw, pitch, roll)
    xc, yc, zc = camera_axes_R(R, tilt, gimbal=True)
    reach = math.hypot(R[2, 0], R[2, 2])                                     # max |sin(elevation)| reachable about body y
    if reach >= abs(math.sin(math.radians(tilt))):
        assert elev_deg(xc) == pytest.approx(-tilt, abs=1e-9)                # exact downward pitch relative to horizon
    else:                                                                    # extreme roll: closest reachable elevation
        assert elev_deg(xc) == pytest.approx(-math.copysign(math.degrees(math.asin(reach)), tilt), abs=1e-6)
    np.testing.assert_allclose(np.c_[xc, yc, zc].T @ np.c_[xc, yc, zc], np.eye(3), atol=1e-12)   # orthonormal
    np.testing.assert_allclose(yc, R[:, 1], atol=1e-12)                       # single-axis rotation about body y
    assert np.dot(np.cross(xc, yc), zc) == pytest.approx(1.0)


def test_no_roll_reduces_to_tilt_minus_body_pitch():
    for th in (-0.6, 0.0, 0.3, 1.0):
        R = R_zyx(0.7, th, 0.0)
        g = float(gimbal_angle_rad(R[2, 0], R[2, 2], math.radians(10.0)))
        assert math.degrees(g) == pytest.approx(10.0 - math.degrees(th), abs=1e-9)
    # level body: gimbal matches fixed camera
    R = R_zyx(0.4, 0.0, 0.0)
    for a, b in zip(camera_axes_R(R, 25.0, gimbal=True), camera_axes_R(R, 25.0, gimbal=False)):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_fixed_camera_unchanged_and_follows_body():
    R = R_zyx(0.0, 0.5, 0.0)                                                 # 28.6 deg nose-down pitch
    xc, _, _ = camera_axes_from_R(R, 10.0)                                   # fixed camera by default
    assert elev_deg(xc) == pytest.approx(-10.0 - math.degrees(0.5), abs=1e-9)


def test_gimbal_mechanical_limit():
    R = R_zyx(0.0, math.radians(70.0), 0.0)                                  # 70 deg nose-down requires 70 deg upward pitch
    xc, _, _ = camera_axes_R(R, 0.0, gimbal=True, gimbal_min_deg=-45.0)
    assert elev_deg(xc) == pytest.approx(-25.0, abs=1e-9)                    # clamped at 45 deg compensation


def test_vectorized_matches_scalar():
    Rs = [R_zyx(y, p, r) for y, p, r in ((0.1, 0.2, 0.3), (1.0, -0.5, 0.1), (-2.0, 0.9, -0.4))]
    xb = np.array([R[:, 0] for R in Rs]); yb = np.array([R[:, 1] for R in Rs]); zb = np.array([R[:, 2] for R in Rs])
    from core.camera_mount import camera_axes_body
    X, Y, Z = camera_axes_body(xb, yb, zb, 12.0, gimbal=True)
    for i, R in enumerate(Rs):
        x, y, z = camera_axes_R(R, 12.0, gimbal=True)
        np.testing.assert_allclose(X[i], x, atol=1e-12); np.testing.assert_allclose(Z[i], z, atol=1e-12)


def test_pixel_ray_center_on_horizon_with_gimbal():
    """Image center ray lies on the horizon with gimbal enabled at zero tilt regardless of body pitch/roll."""
    q = (0.1, 0.3, 0.2, 0.92)
    R = quat_to_R(*q)
    ray = pixel_ray_enu(720, 540, 1440, 1080, 52.6, 40.7, 0.0, R, gimbal=True)
    assert abs(elev_deg(ray)) < 1e-9
    ray_fixed = pixel_ray_enu(720, 540, 1440, 1080, 52.6, 40.7, 0.0, R)
    assert abs(elev_deg(ray_fixed)) > 5.0


def test_mount_kw_from_params():
    assert PlannerParams().cam_gimbal is True
    assert mount_kw(PlannerParams(cam_gimbal=False, gimbal_min_deg=-30.0)) == dict(gimbal=False, gimbal_min_deg=-30.0,
                                                                                   gimbal_max_deg=90.0)
