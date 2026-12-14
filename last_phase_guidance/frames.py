from __future__ import annotations

import numpy as np

# ENU <-> NED: (N, E, D) = (y, x, -z); symmetric and self-inverse.
T_ENU_NED = np.array([[0.0, 1.0, 0.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 0.0, -1.0]])
# FLU <-> FRD: (x, -y, -z); self-inverse.
F_FLU_FRD = np.diag([1.0, -1.0, -1.0])

# Default library R_bc for a forward-looking, unrotated camera.
R_BC_FORWARD = np.array([[0.0, 0.0, 1.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0]])


def vec_enu_to_ned(v) -> np.ndarray:
    return T_ENU_NED @ np.asarray(v, float)


def vec_ned_to_enu(v) -> np.ndarray:
    return T_ENU_NED @ np.asarray(v, float)


def R_eb_ned(R_body_enu) -> np.ndarray:
    """Body FRD to Earth NED rotation (InterceptorState.R_eb) from R_body_enu (body FLU to ENU)."""
    return T_ENU_NED @ np.asarray(R_body_enu, float) @ F_FLU_FRD


def R_e_optical_ned(cam_axes_enu) -> np.ndarray:
    """Optical camera frame (x right, y down, z forward) to Earth NED rotation."""
    x_cam, y_cam, z_cam = (np.asarray(a, float) for a in cam_axes_enu)
    return T_ENU_NED @ np.column_stack([-y_cam, -z_cam, x_cam])


def R_bc_from_axes(R_body_enu, cam_axes_enu) -> np.ndarray:
    """Per-frame optical-to-body-FRD rotation (Camera.R_bc); recomputed per frame for gimbaled mounts."""
    return R_eb_ned(R_body_enu).T @ R_e_optical_ned(cam_axes_enu)


def R_e_camfrd_ned(cam_axes_enu) -> np.ndarray:
    """Camera-attached FRD frame (x optical axis, y image right, z image down) to NED rotation.

    Used by RecoveryCamera bearing memory when the camera is tilted or gimbaled.
    """
    x_cam, y_cam, z_cam = (np.asarray(a, float) for a in cam_axes_enu)
    return T_ENU_NED @ np.column_stack([x_cam, -y_cam, -z_cam])
