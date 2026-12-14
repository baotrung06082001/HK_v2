from __future__ import annotations

import math

import numpy as np

from .geo import wrap_pi
from .planner_api import (PHASE_APPROACH, PHASE_FOLLOW, CarState, DroneState, PlanTable, Planner, PlannerParams)
from .predictor import ENUPrediction


def _fill_psi(psi: np.ndarray, v_enu: np.ndarray, psi0: float) -> np.ndarray:
    """Fill NaN headings using velocity direction when moving, then forward-fill the last valid value."""
    out = psi.copy()
    speed = np.hypot(v_enu[:, 0], v_enu[:, 1])
    bad = ~np.isfinite(out)
    use_v = bad & (speed > 0.5)
    out[use_v] = np.arctan2(v_enu[use_v, 1], v_enu[use_v, 0])
    last = psi0 if math.isfinite(psi0) else 0.0
    for i in range(out.size):
        if np.isfinite(out[i]):
            last = out[i]
        else:
            out[i] = last
    return out


class StraightLineStubPlanner(Planner):
    name = "stub-straight-line"

    def plan(self, drone: DroneState, car: ENUPrediction, car0: CarState, prm: PlannerParams) -> PlanTable:
        dt = prm.dt_s
        n = int(round(prm.horizon_s / dt)) + 1
        t = drone.t_s + dt * np.arange(n)

        # Target trajectory (k = 0 + prediction) and offset follow point
        tc = np.concatenate([[car0.t_s], car.t_s])
        pc = np.vstack([car0.p_enu, car.p_enu])
        psi_pred = _fill_psi(car.psi_rad, car.v_enu, car0.psi_rad)
        psi0 = car0.psi_rad if math.isfinite(car0.psi_rad) else psi_pred[0]
        psic = np.unwrap(np.concatenate([[psi0], psi_pred]))
        P = np.column_stack([np.interp(t, tc, pc[:, i]) for i in range(3)])
        psi = np.interp(t, tc, psic)
        c, s = np.cos(psi), np.sin(psi)
        T = P + np.column_stack([c * prm.offset_dx_m - s * prm.offset_dy_m,
                                 s * prm.offset_dx_m + c * prm.offset_dy_m,
                                 np.full(n, prm.offset_h_m)])

        # Approach phase: straight line accelerating up to v_max
        p0, v0 = np.asarray(drone.p_enu, float), np.asarray(drone.v_enu, float)
        D = np.linalg.norm(T - p0, axis=1)
        # Use |v0| instead of projecting onto the target line so speed does not drop to 0 near the goal
        vs = np.minimum(prm.v_max_mps, float(np.linalg.norm(v0)) + prm.a_max_mps2 * (t - t[0]))
        sdist = np.concatenate([[0.0], np.cumsum(0.5 * (vs[1:] + vs[:-1]) * dt)])
        hit = np.nonzero(sdist >= D)[0]
        j = int(hit[0]) if hit.size else n - 1
        aim = T[j]
        frac = np.clip(sdist / max(float(np.linalg.norm(aim - p0)), 1e-6), 0.0, 1.0)
        Pd = p0 + (aim - p0) * frac[:, None]
        phase = np.full(n, PHASE_APPROACH, dtype=int)
        if hit.size:  # Follow target from rendezvous onward
            Pd[j:] = T[j:]
            phase[j:] = PHASE_FOLLOW

        vel = np.gradient(Pd, dt, axis=0)
        acc = np.gradient(vel, dt, axis=0)

        # Yaw toward the target (no offset); fall back to target heading when directly overhead
        d = P[:, :2] - Pd[:, :2]
        yaw = np.where(np.hypot(d[:, 0], d[:, 1]) > 1.0, np.arctan2(d[:, 1], d[:, 0]), psi)
        return PlanTable(t_s=t, p_enu=Pd, v_enu=vel, a_enu=acc, yaw_rad=wrap_pi(yaw), phase=phase,
                         t_ref_s=drone.t_s, planner=self.name, clock=car.clock)
