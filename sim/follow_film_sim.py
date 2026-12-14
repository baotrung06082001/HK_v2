from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

from core.behavior import BEHAVIOR_FOLLOW, BehaviorRunner, R_to_quat_xyzw
from core.camera_mount import camera_axes_R, mount_kw
from core.planner_api import CarState, DroneState, PlannerParams
from core.visual import focal_px

W, H = 1440, 1080
G = 9.81


def gz_prm(**kw) -> PlannerParams:
    """Chase-node planner parameters matching the Gazebo KSISR configuration."""
    base = replace(PlannerParams(), offset_dx_m=-30.0, offset_h_m=0.0, v_max_mps=46.0, a_max_mps2=46.1, vz_up_max_mps=12.0,
                   vz_dn_max_mps=8.0, az_up_max_mps2=20.0, az_dn_max_mps2=8.0, j_max_mps3=80.0, tilt_max_deg=78.0,
                   drag_per_m=0.01845, drag_lin_per_s=0.0642, thrust_acc_max_mps2=53.94, cam_tilt_deg=0.0,
                   fov_h_deg=52.62, fov_v_deg=40.7, yaw_rate_max_dps=180.0)
    return replace(base, **kw)


@dataclass
class SimCfg:
    T: float = 60.0
    dt: float = 0.01
    v_t: float = 14.0                      # Target speed (m/s), flying along -E
    turn_rate_dps: float = 0.0             # Constant target turn rate (deg/s)
    speed_profile: object = None           # Optional callable t -> speed (m/s) along straight path
    tgt_u: float = 100.0
    vz_profile: object = None              # Optional callable t -> vertical speed (m/s, positive up)
    r0: float = 30.0                       # Initial follow distance behind target (m)
    lat0: float = 0.0                      # Initial lateral offset (m)
    dz0: float = 0.0                       # Initial altitude offset above target (m)
    v0_rel: float = 0.0                    # Initial longitudinal velocity relative to target (m/s)
    prior_err: float = 0.0                 # Longitudinal target-velocity prior error at breakpoint (m/s)
    r0_bias: float = 1.0                   # Ratio of predicted r0 to true range
    zoom: Callable[[float], Optional[float]] = lambda t: 0.10
    # FC
    kp_pos: float = 1.0
    kp_vel: float = 2.0
    ki_vel: float = 1.0
    tau_att: float = 0.15
    tau_yaw: float = 0.25
    yaw_rate_fc_dps: float = 120.0
    yaw_fc_bias_deg: float = 0.0           # True yaw = commanded yaw + bias (Gazebo: ~-3 deg)
    state_lat: float = 0.08                # Drone state latency to chase_node (s)
    state_hz: float = 20.0
    sp_hz: float = 20.0
    # detector
    fps: float = 36.0
    det_lat: float = 0.04
    sigma_px: float = 0.6
    sigma_rel: float = 0.03
    near_noise_rel: float = 0.0            # Extra bbox scale jitter for h > 15% frame height: size *= exp(N(0, sigma))
    p_lose: float = 0.02
    p_recover: float = 0.35
    box_w_m: float = 0.55
    box_h_m: float = 0.25
    max_h_frac: float = 0.6                # Detector drops track when bbox height exceeds this fraction
    force_lost: Optional[Callable[[float], bool]] = None   # Optional predicate t -> True to force LOST detections
    pos_stall: Optional[tuple] = None      # (t0, t1): freeze published drone position at its t0 value (timestamps and velocity still update)
    pos_slow: Optional[tuple] = None       # (t0, t1): publish position advancing at half speed from t0 until snapping back at t1
    size_ar_sigma: float = 0.0             # Correlated AR(1) bbox scale noise (multiplies size by exp(n))
    size_ar_rho: float = 0.9
    on_step: Optional[Callable] = None     # Optional per-step callback (t, br) for fault-injection tests
    behavior_factory: Optional[Callable] = None   # Optional () -> LastPhase factory replacing VisualFollow
    seed: int = 1
    prm: PlannerParams = field(default_factory=gz_prm)
    vf_cfg: object = None


def R_from_acc_yaw(a: np.ndarray, yaw: float) -> np.ndarray:
    f = a + np.array([0.0, 0.0, G])
    zb = f / np.linalg.norm(f)
    xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    yb = np.cross(zb, xc)
    yb /= np.linalg.norm(yb)
    xb = np.cross(yb, zb)
    return np.column_stack([xb, yb, zb])


def project(cam_p, R, tgt_p, prm, wm, hm):
    xc, yc, zc = camera_axes_R(R, prm.cam_tilt_deg, **mount_kw(prm))
    r = tgt_p - cam_p
    x = float(r @ xc)
    if x <= 0.3:
        return None
    fx, fy = focal_px(W, H, prm.fov_h_deg, prm.fov_v_deg)
    u = 0.5 * W - fx * float(r @ yc) / x
    v = 0.5 * H - fy * float(r @ zc) / x
    hw, hh = 0.5 * wm * fx / x, 0.5 * hm * fy / x
    return u, v, hw, hh


def simulate(c: SimCfg):
    rng = np.random.default_rng(c.seed)
    prm = c.prm
    om = math.radians(c.turn_rate_dps)
    psi0 = math.pi

    if c.speed_profile is not None:
        _tg = np.arange(0.0, c.T + 1.0, 0.005)
        _sp = np.array([c.speed_profile(x) for x in _tg])
        _sg = np.concatenate([[0.0], np.cumsum(0.5 * (_sp[1:] + _sp[:-1]) * 0.005)])

    if c.vz_profile is not None:
        _tz = np.arange(0.0, c.T + 1.0, 0.005)
        _vz = np.array([c.vz_profile(x) for x in _tz])
        _zz = np.concatenate([[0.0], np.cumsum(0.5 * (_vz[1:] + _vz[:-1]) * 0.005)])

    def tgt(t):
        p, v = _tgt_h(t)
        if c.vz_profile is not None:
            p = p + np.array([0.0, 0.0, float(np.interp(t, _tz, _zz))])
            v = v + np.array([0.0, 0.0, float(c.vz_profile(t))])
        return p, v

    def _tgt_h(t):
        if c.speed_profile is not None:
            s_ = float(np.interp(t, _tg, _sg))
            return np.array([1000.0 - s_, 0.0, c.tgt_u]), np.array([-c.speed_profile(t), 0.0, 0.0])
        if abs(om) < 1e-9:
            return np.array([1000.0 - c.v_t * t, 0.0, c.tgt_u]), np.array([-c.v_t, 0.0, 0.0])
        psi = psi0 + om * t
        R = c.v_t / om
        p = np.array([1000.0 + R * (math.sin(psi) - math.sin(psi0)), -R * (math.cos(psi) - math.cos(psi0)), c.tgt_u])
        return p, c.v_t * np.array([math.cos(psi), math.sin(psi), 0.0])

    tp, tv = tgt(0.0)
    e = tv / np.linalg.norm(tv)
    n = np.array([-e[1], e[0], 0.0])
    p = tp - c.r0 * e + c.lat0 * n + np.array([0, 0, c.dz0])
    v = tv + c.v0_rel * e
    yaw = math.atan2(tp[1] - p[1], tp[0] - p[0])
    a_act = np.zeros(3)
    integ = np.zeros(3)
    drag = lambda v: prm.drag_per_m * np.linalg.norm(v) * v + prm.drag_lin_per_s * v   # noqa: E731
    integ[:] = drag(v) / max(c.ki_vel, 1e-6)                       # Pre-load integrator to compensate initial drag
    a_act[:] = 0.0
    br = BehaviorRunner(BEHAVIOR_FOLLOW)
    if c.vf_cfg is not None:
        from core.visual_follow import VisualFollow
        br._follow_factory = lambda: VisualFollow(c.vf_cfg)
    if c.behavior_factory is not None:
        br._follow_factory = c.behavior_factory
    br.begin(0.0)
    prior = tv + c.prior_err * e
    tn = CarState(0.0, p + (tp - p) * c.r0_bias, prior, math.atan2(tv[1], tv[0]))
    t, plan = 0.0, None
    next_img, next_state, next_sp, next_plan = 0.0, 0.0, 0.0, 0.0
    pend_det, pend_state = [], []
    lost = False
    n_ar = 0.0
    sp = None
    last_state = None
    p_stall = None
    p_hist = deque(maxlen=200)
    log = []
    while t < c.T:
        R = R_from_acc_yaw(a_act, yaw)
        tp, tv = tgt(t)
        if t >= next_state - 1e-9:
            next_state += 1.0 / c.state_hz
            p_pub = p.copy()
            if c.pos_stall is not None and c.pos_stall[0] <= t < c.pos_stall[1]:
                if p_stall is None:
                    p_stall = p.copy()
                p_pub = p_stall.copy()
            p_hist.append((t, p.copy()))
            if c.pos_slow is not None and c.pos_slow[0] <= t < c.pos_slow[1]:
                ts_ = c.pos_slow[0] + 0.5 * (t - c.pos_slow[0])
                p_pub = min(p_hist, key=lambda x: abs(x[0] - ts_))[1].copy()
            pend_state.append((t + c.state_lat, (t, p_pub, v.copy(), R_to_quat_xyzw(R), yaw)))
        while pend_state and pend_state[0][0] <= t + 1e-9:
            ts, ps, vs, qs, ys = pend_state.pop(0)[1]
            br.add_state(ts, ps, vs, qs)
            last_state = (ts, ps, vs, ys)
        det_now = None
        if t >= next_img - 1e-9:
            next_img += 1.0 / c.fps
            pr = project(p, R, tp, prm, c.box_w_m, c.box_h_m)
            lost = (rng.random() < c.p_lose) if not lost else (rng.random() >= c.p_recover)
            d = dict(t=t, state="LOST", bbox=None, width=W, height=H)
            if pr is not None:
                u, vv, hw, hh = pr
                bb = [u - hw, vv - hh, u + hw, vv + hh]
                inside = bb[2] > 0 and bb[0] < W - 1 and bb[3] > 0 and bb[1] < H - 1
                forced = c.force_lost is not None and c.force_lost(t)
                if inside and not lost and not forced and 2 * hh / H <= c.max_h_frac and 2 * hh >= 3.0:
                    if c.size_ar_sigma > 0:
                        n_ar = c.size_ar_rho * n_ar + math.sqrt(1 - c.size_ar_rho ** 2) * c.size_ar_sigma * rng.standard_normal()
                        f_ar = math.exp(n_ar)
                        bb = [u - f_ar * hw, vv - f_ar * hh, u + f_ar * hw, vv + f_ar * hh]
                    s = c.sigma_px + c.sigma_rel * 2 * hh
                    if c.near_noise_rel > 0 and 2 * hh / H > 0.15:     # Near-range bbox scale jitter around center
                        f = math.exp(c.near_noise_rel * (2 * hh / H - 0.15) / 0.15 * rng.standard_normal())
                        bb = [u - f * hw, vv - f * hh, u + f * hw, vv + f * hh]
                    bb = [b + s * rng.standard_normal() for b in bb]
                    bb = [float(np.clip(round(x), 0, (W - 1) if i % 2 == 0 else (H - 1))) for i, x in enumerate(bb)]
                    if bb[2] > bb[0] + 1 and bb[3] > bb[1] + 1:
                        d.update(state="TRACK", bbox=bb)
            det_now = (u - W / 2, vv - H / 2, 2 * hh / H) if pr is not None else (math.nan, math.nan, math.nan)
            pend_det.append((t + c.det_lat, d))
        new_det = False
        while pend_det and pend_det[0][0] <= t + 1e-9:
            br.add_detection(pend_det.pop(0)[1])
            new_det = True
        if c.on_step is not None:
            c.on_step(t, br)
        if (new_det or t >= next_plan - 1e-9) and last_state is not None:
            if t >= next_plan - 1e-9:
                next_plan += 0.1
            ts, ps, vs, ys = last_state
            ctx = br.context(t, DroneState(t, ps, vs, ys), None, tn, prm, plan, zoom_frac=c.zoom(t))
            plan = br.plan(ctx, lambda: None) or plan
        # 20 Hz setpoint
        if plan is not None and t >= next_sp - 1e-9:
            next_sp += 1.0 / c.sp_hz
            sp = (plan, t)
        if sp is not None:
            pl = sp[0]
            pr_, vr_, yr_ = pl.at(t)
            ar_ = pl.acc_at(t)
            vsp = vr_ + c.kp_pos * (pr_ - p)
            ev = vsp - v
            integ += ev * c.dt
            a_cmd = ar_ + c.kp_vel * ev + c.ki_vel * integ
            # ArduPilot FC: a_cmd is desired acceleration after drag compensation (I term learns drag)
            dyaw = (yr_ + math.radians(c.yaw_fc_bias_deg) - yaw + math.pi) % (2 * math.pi) - math.pi
            yr = max(-math.radians(c.yaw_rate_fc_dps), min(math.radians(c.yaw_rate_fc_dps), dyaw / c.tau_yaw))
            yaw = yaw + yr * c.dt
        else:
            a_cmd = drag(v)
            yr = 0.0
        a_act = a_act + (a_cmd - a_act) * (c.dt / c.tau_att)
        acc = a_act - drag(v)
        v = v + acc * c.dt
        p = p + v * c.dt
        if det_now is not None:
            vf = br.last_phase
            log.append((t, *p, *v, *tp, *tv, yaw, det_now[0], det_now[1], det_now[2],
                        c.zoom(t) if c.zoom(t) is not None else math.nan,
                        getattr(vf, "mode", "") == "hold", *acc, yr))
        t = round(t + c.dt, 9)
    L = np.array(log, float)
    return br, L


def metrics(L: np.ndarray, t_skip: float = 0.0) -> dict:
    t = L[:, 0]
    m = t >= t_skip
    P, V, TP, TV = L[:, 1:4], L[:, 4:7], L[:, 7:10], L[:, 10:13]
    cx, cy, h, z = L[:, 14], L[:, 15], L[:, 16], L[:, 17]
    A = L[:, 19:22]
    yr = L[:, 22]
    r = np.linalg.norm(TP - P, axis=1)
    vis = np.isfinite(cx) & (np.abs(cx) < W / 2) & (np.abs(cy) < H / 2)
    le = np.where(vis, np.abs(np.log(np.clip(np.nan_to_num(h, nan=1e-6), 1e-6, None) / z)), 5.0)
    cx = np.where(vis, cx, W / 2)
    cy = np.where(vis, cy, H / 2)
    dtv = np.diff(t)
    J = np.diff(A, axis=0) / dtv[:, None]
    return dict(logh_med=float(np.median(le[m])), logh_p90=float(np.percentile(le[m], 90)),
                cx_p90=float(np.percentile(np.abs(cx[m]), 90)), cy_p90=float(np.percentile(np.abs(cy[m]), 90)),
                a_rms=float(np.sqrt(np.mean(np.sum(A[m, :2] ** 2, axis=1)))),
                j_rms=float(np.sqrt(np.mean(np.sum(J[m[1:], :2] ** 2, axis=1)))),
                yaw_rate_rms=float(np.degrees(np.sqrt(np.mean(yr[m] ** 2)))),
                d_min=float(r.min()), hold=float(L[m, 18].mean()), r_end=float(r[-1]), out=float(1 - vis[m].mean()))
