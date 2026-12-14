from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from core.io_schema import MeasurementENU


def ctrv_truth(t: np.ndarray, p0=(0.0, 0.0), v=10.0, psi0=0.0, omega=0.0):
    """Exact CTRV trajectory; returns (pos (n, 2), vel (n, 2), psi (n,))."""
    t = np.asarray(t, float)
    psi = psi0 + omega * t
    if abs(omega) < 1e-12:
        pos = np.column_stack([p0[0] + v * t * math.cos(psi0), p0[1] + v * t * math.sin(psi0)])
    else:
        pos = np.column_stack([p0[0] + v / omega * (np.sin(psi) - math.sin(psi0)),
                               p0[1] - v / omega * (np.cos(psi) - math.cos(psi0))])
    vel = np.column_stack([v * np.cos(psi), v * np.sin(psi)])
    return pos, vel, psi


def make_meas(t, pos, vel, sig_p=0.5, sig_v=0.2, rng: Optional[np.random.Generator] = None, rho=0.0,
              up=None, vup=None, sig_up=1.0, sig_vup=0.3, with_pos=True, with_vel=True, delay=0.0) -> MeasurementENU:
    rng = rng or np.random.default_rng(0)
    Rp = np.array([[sig_p ** 2, rho * sig_p ** 2], [rho * sig_p ** 2, sig_p ** 2]])
    Rv = np.eye(2) * sig_v ** 2
    return MeasurementENU(
        t_meas_s=float(t), t_rx_s=float(t) + delay,
        pos_en=(np.asarray(pos) + rng.multivariate_normal([0, 0], Rp)) if with_pos else None,
        up=None if up is None else float(up + sig_up * rng.standard_normal()),
        R_pos_en=Rp if with_pos else None,
        sigma_up=None if up is None else sig_up,
        vel_en=(np.asarray(vel) + rng.normal(0, sig_v, 2)) if with_vel else None,
        vel_up=None if vup is None else float(vup + sig_vup * rng.standard_normal()),
        R_vel_en=Rv if with_vel else None,
        sigma_vel_up=None if vup is None else sig_vup,
        clock="SIM",
    )


def stream(t_end=30.0, rate=10.0, seed=0, **truth_kw) -> List[MeasurementENU]:
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, t_end, 1.0 / rate)
    pos, vel, _ = ctrv_truth(t, **{k: v for k, v in truth_kw.items() if k in ("p0", "v", "psi0", "omega")})
    kw = {k: v for k, v in truth_kw.items() if k not in ("p0", "v", "psi0", "omega")}
    return [make_meas(t[i], pos[i], vel[i], rng=rng, **kw) for i in range(len(t))]
