from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from core.behavior import BehaviorContext, LastPhase
from core.camera_mount import mount_kw
from core.geo import wrap_pi
from core.planner_api import PHASE_FOLLOW, PlanTable
from core.visual import bbox_center_angles, pixel_ray_enu


@dataclass(frozen=True)
class SimpleFollowConfig:
    k_r: float = 0.4              # 1/s: range-error proportional gain
    u_max: float = 4.0            # m/s: max relative forward/backward speed
    k_z: float = 0.6              # 1/s: altitude gain
    vz_max: float = 2.0
    k_yaw: float = 2.0            # 1/s: yaw gain toward bbox center
    k_yaw_i: float = 0.3          # 1/s: integral gain on horizontal bbox offset (removes ~3 deg FC yaw bias)
    yaw_i_max_deg: float = 10.0   # deg: yaw integrator clamp
    tau_v: float = 0.5            # s: velocity smoothing time constant
    a_max: float = 3.0            # m/s^2: max horizontal acceleration
    d_min: float = 3.0            # m: minimum follow distance
    lost_after_s: float = 0.5
    plan_period_s: float = 0.1    # 10 Hz planning rate (plus immediate replan on detection)
    # ---- optional heading-and-altitude-hold acceleration mode (off by default)
    accel: bool = False
    accel_enter_deg: float = 1.0  # Enter accel when horizontal and vertical bbox offset stay within this angle
    accel_hold_s: float = 0.3     # Continuous centered duration required to enter accel (s)
    accel_exit_deg: float = 3.0   # Exit accel when horizontal bbox offset exceeds this angle (hysteresis)
    accel_reenter_frac: float = 0.3   # Enter accel only when rho > (1 + frac) * rho_star
    a_accel: float = 2.0          # m/s^2: forward acceleration along flight heading
    j_accel: float = 1.0          # m/s^3: forward jerk limit for smooth pitch-down
    v_accel_goal: float = 20.0    # m/s: target speed (clamped by prm.v_max_mps)
    accel_brake: float = 2.0      # m/s^2: assumed braking deceleration for exit margin
    accel_react_s: float = 0.5    # s: reaction time margin for braking distance
    accel_cooldown_s: float = 2.0 # s: minimum cooldown before re-entering accel
    horizon_s: float = 3.0
    dt_s: float = 0.1


class SimpleFollow(LastPhase):
    implemented = True            # False falls back to default tracking behavior

    def __init__(self, cfg: Optional[SimpleFollowConfig] = None) -> None:
        self.cfg = cfg or SimpleFollowConfig()
        self.plan_period_s = self.cfg.plan_period_s
        self.K: Optional[float] = None          # Calibrated optical scale h * r (m)
        self.t_bbox: Optional[float] = None     # Timestamp of latest valid bbox
        self.rho = math.nan                     # Estimated horizontal range (m)
        self.e = np.array([1.0, 0.0])           # Horizontal unit vector toward target
        self.el = 0.0                           # Elevation angle of LOS ray (rad, + = target higher)
        self.yaw_goal: Optional[float] = None
        self.yaw_i = 0.0                        # rad: horizontal bbox offset integral
        self.h = math.nan
        self.mode = "acquire"
        self.ax = self.ay = math.nan            # Bbox center offset angles (rad): + = right / below center
        self.accel_on = False
        self._t_cen: Optional[float] = None
        self._t_exit: Optional[float] = None
        self.yaw_hold: Optional[float] = None
        self.e_hold = np.array([1.0, 0.0])      # Locked horizontal acceleration direction on ACCEL entry
        self.z_hold: Optional[float] = None
        self._a_s = 0.0                         # Ongoing forward acceleration during ACCEL
        self._t_plan: Optional[float] = None
        self.n_accel = 0
        self.rho_star = math.nan
        self.v_cmd = np.zeros(3)
        self.v_base = np.zeros(2)
        self._notes: List[str] = []

    # ---------------------------------------------------------------- contract
    def start(self, ctx: BehaviorContext) -> None:
        self._notes.append(f"t = {ctx.t_now_s:.2f} s: SimpleFollow start")

    def done(self, ctx: BehaviorContext) -> bool:
        return False                            # Runs until stopped by user (True triggers brake + hover)

    def status(self) -> dict:                   # Published to /chase/status with vf_ or lp_ prefix
        f = lambda x, k=4: None if x is None or not math.isfinite(x) else round(float(x), k)   # noqa: E731
        return dict(mode=self.mode, h_meas=f(self.h), h_target=f(self.K / self.rho_star) if self.K and
                    math.isfinite(self.rho_star) else None, r_target_m=f(self.rho_star, 2), rho_m=f(self.rho, 2),
                    err_m=f(self.rho - self.rho_star, 2), K=self.K, accel=self.accel_on, n_accel=self.n_accel,
                    v_target_enu=[round(float(x), 2) for x in self.v_base],
                    v_cmd_enu=[round(float(x), 2) for x in self.v_cmd])

    def pop_notes(self) -> List[str]:           # Forwarded to chase_node / GUI logs
        n, self._notes = self._notes, []
        return n

    def plan(self, ctx: BehaviorContext) -> Optional[PlanTable]:
        st = ctx.states.latest() if ctx.states is not None else None
        if st is None:
            return None                         # None defers to default follow plan
        c, prm = self.cfg, ctx.prm
        for d in ctx.detections:                # New detections since previous call in timestamp order
            self._measure(ctx, d)
        tgt = ctx.target_now
        v_base = (np.asarray(tgt.v_enu[:2], float) if tgt is not None else np.asarray(st.v_enu[:2], float)).copy()
        fresh = self.t_bbox is not None and ctx.t_now_s - self.t_bbox <= c.lost_after_s
        yaw0 = float(st.yaw_rad)
        z = ctx.zoom_frac if ctx.zoom_frac else 0.10
        if self.K:
            self.rho_star = max(self.K / z, c.d_min)
        if fresh:
            self.mode = "track"
            u = float(np.clip(c.k_r * (self.rho - self.rho_star), -c.u_max, c.u_max))
            v_cmd_xy = v_base + u * self.e
            vz = float(np.clip(c.k_z * self.rho * math.tan(self.el), -c.vz_max, c.vz_max))
            yaw_goal = self.yaw_goal
        else:
            self.mode = "hold" if self.t_bbox is not None else "acquire"
            v_cmd_xy, vz, yaw_goal = v_base, 0.0, yaw0
        v_cmd = np.array([*v_cmd_xy, vz])
        self.v_base = v_base
        # ---- PlanTable rollout: first-order velocity convergence toward v_cmd, then integrate p
        n = int(round(c.horizon_s / c.dt_s)) + 1
        ts = ctx.t_now_s + c.dt_s * np.arange(n)
        p0 = st.p_enu + st.v_enu * max(ctx.t_now_s - st.t_s, 0.0)
        v0 = np.asarray(st.v_enu, float)
        # Continue from previous plan reference while drone tracks closely to avoid yaw-offset drift
        pl = ctx.follow_plan
        if pl is not None and pl.planner == "simple_follow" and pl.t_s[0] <= ctx.t_now_s <= pl.t_s[-1]:
            pr, vr, yr = pl.at(ctx.t_now_s)
            if np.linalg.norm(pr - p0) < 3.0 and np.linalg.norm(vr - v0) < 2.0 and abs(float(wrap_pi(yr - yaw0))) < 0.3:
                p0, v0, yaw0 = pr, vr, float(yr)
        if not fresh:
            yaw_goal = yaw0
        dt_plan = 0.0 if self._t_plan is None else min(max(ctx.t_now_s - self._t_plan, 0.0), 0.5)
        self._t_plan = ctx.t_now_s
        if c.accel:
            self._accel_switch(ctx.t_now_s, fresh, yaw0, float(p0[2]), v0, v_base)
            if self.accel_on:
                self.mode = "accel"
                self._a_s = min(min(c.a_accel, prm.a_max_mps2), self._a_s + c.j_accel * dt_plan)
                p, v, a, yaw = self._accel_rows(p0, v0, n, prm)
                self.v_cmd = v[min(5, n - 1)].copy()
                return PlanTable(t_s=ts, p_enu=p, v_enu=v, a_enu=a, yaw_rad=yaw, phase=np.full(n, PHASE_FOLLOW),
                                 t_ref_s=ctx.t_now_s, planner="simple_follow", info=dict(status="ok", mode=self.mode))
        self.v_cmd = v_cmd
        a_max = min(c.a_max, prm.a_max_mps2)
        v = np.zeros((n, 3))
        v[0] = v0
        for i in range(1, n):
            dv = (v_cmd - v[i - 1]) * (1.0 - math.exp(-c.dt_s / c.tau_v))
            nh = float(np.linalg.norm(dv[:2]))
            if nh > a_max * c.dt_s:
                dv[:2] *= a_max * c.dt_s / nh
            v[i] = v[i - 1] + dv
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.dt_s, axis=0)])
        a = np.vstack([np.diff(v, axis=0) / c.dt_s, np.zeros((1, 3))])
        lim = math.radians(prm.yaw_rate_max_dps)
        dyaw = float(wrap_pi(yaw_goal - yaw0))
        tau = ts - ts[0]
        yaw = wrap_pi(yaw0 + np.clip(dyaw * (1.0 - np.exp(-c.k_yaw * tau)), -lim * tau, lim * tau))
        return PlanTable(t_s=ts, p_enu=p, v_enu=v, a_enu=a, yaw_rad=np.asarray(yaw, float),
                         phase=np.full(n, PHASE_FOLLOW), t_ref_s=ctx.t_now_s, planner="simple_follow",
                         info=dict(status="ok", mode=self.mode))

    # ---------------------------------------------------------------- heading-and-altitude-hold accel mode
    def _accel_switch(self, t: float, fresh: bool, yaw0: float, z0: float, v0: np.ndarray, v_base: np.ndarray) -> None:
        c = self.cfg
        enter, leave = math.radians(c.accel_enter_deg), math.radians(c.accel_exit_deg)
        v_c = max(float((np.asarray(v0[:2], float) - v_base) @ self.e), 0.0)     # Closing speed toward target
        stop = v_c * v_c / (2.0 * c.accel_brake) + v_c * c.accel_react_s        # Stopping distance to follow point
        if not self.accel_on:
            ok = (fresh and math.isfinite(self.ax) and abs(self.ax) < enter and abs(self.ay) < enter
                  and self.rho > (1.0 + c.accel_reenter_frac) * self.rho_star
                  and self.rho - self.rho_star > 2.0 * stop                      # Ensure sufficient braking margin
                  and (self._t_exit is None or t - self._t_exit >= c.accel_cooldown_s))
            self._t_cen = (self._t_cen if self._t_cen is not None else t) if ok else None
            if self._t_cen is not None and t - self._t_cen >= c.accel_hold_s:
                self.accel_on, self.yaw_hold, self.z_hold, self._a_s = True, yaw0, z0, 0.0
                # Lock acceleration along current ground velocity to avoid sudden lateral roll on entry;
                # fall back to horizontal LOS when nearly stationary.
                vh = np.asarray(v0[:2], float)
                self.e_hold = vh / np.linalg.norm(vh) if np.linalg.norm(vh) > 1.0 else self.e.copy()
                self.n_accel += 1
                self._notes.append(f"t = {t:.2f} s: SimpleFollow: bbox centred -> ACCEL (hold yaw {math.degrees(yaw0):.1f}°, "
                                   f"alt {z0:.1f} m, range {self.rho:.1f} m > follow point {self.rho_star:.1f} m)")
            return
        why = None
        if not fresh:
            why = "bbox lost"
        elif abs(self.ax) > leave:
            why = f"bbox off-centre {math.degrees(self.ax):+.1f}°"
        elif self.rho - self.rho_star <= stop:
            why = f"brake to the follow point (range {self.rho:.1f} m, closing {v_c:.1f} m/s, stop {stop:.1f} m)"
        if why is not None:
            self.accel_on, self._t_cen, self._a_s, self._t_exit = False, None, 0.0, t
            self._notes.append(f"t = {t:.2f} s: SimpleFollow: ACCEL end: {why}")

    def _accel_rows(self, p0: np.ndarray, v0: np.ndarray, n: int, prm):
        """Generate acceleration rollout: hold yaw and altitude, ramp speed along e_hold, and damp cross-track velocity."""
        c = self.cfg
        e = self.e_hold
        v_goal = min(c.v_accel_goal, prm.v_max_mps)
        a_lim = min(c.a_accel, prm.a_max_mps2)
        s = float(np.asarray(v0[:2], float) @ e)
        lat = np.asarray(v0[:2], float) - s * e
        self._a_s = min(self._a_s, math.sqrt(2.0 * c.j_accel * max(v_goal - s, 0.0)))   # Smoothly taper accel near v_goal
        a_s, z = self._a_s, float(p0[2])
        v = np.zeros((n, 3))
        v[0] = v0
        for i in range(1, n):
            a_s = min(a_lim, a_s + c.j_accel * c.dt_s, math.sqrt(2.0 * c.j_accel * max(v_goal - s, 0.0)))
            s = min(s + a_s * c.dt_s, v_goal)
            lat = lat * math.exp(-c.dt_s / c.tau_v)
            vz = float(np.clip(c.k_z * (self.z_hold - z), -c.vz_max, c.vz_max))
            z += vz * c.dt_s
            v[i] = [*(s * e + lat), vz]
        p = np.vstack([p0, p0 + np.cumsum(0.5 * (v[1:] + v[:-1]) * c.dt_s, axis=0)])
        a = np.vstack([np.diff(v, axis=0) / c.dt_s, np.zeros((1, 3))])
        return p, v, a, np.full(n, float(self.yaw_hold))

    # ---------------------------------------------------------------- bbox measurement update
    def _measure(self, ctx: BehaviorContext, d: dict) -> None:
        if d.get("state") != "TRACK" or d.get("bbox") is None:
            return
        t = float(d["t"])
        st = ctx.states.at(t) or ctx.states.latest()    # Interpolated drone state at image timestamp
        if st is None:
            return
        x0, y0, x1, y1 = (float(b) for b in d["bbox"])
        W, H = float(d.get("width") or 1440), float(d.get("height") or 1080)
        prm = ctx.prm
        h = (y1 - y0) / H
        if h <= 0.0:
            return
        ray = pixel_ray_enu(0.5 * (x0 + x1), 0.5 * (y0 + y1), W, H, prm.fov_h_deg, prm.fov_v_deg, prm.cam_tilt_deg,
                            st.R_body, **mount_kw(prm))
        nh = math.hypot(ray[0], ray[1])
        if nh < 1e-6:
            return
        if self.K is None:                       # Calibrate K from first bbox and predicted target distance
            tgt = ctx.target_now
            r0 = float(np.linalg.norm(tgt.p_enu - st.p_enu)) if tgt is not None else 30.0
            self.K = h * r0
            self._notes.append(f"t = {t:.2f} s: SimpleFollow K = {self.K:.3f} m (r0 {r0:.1f} m)")
        self.h = h
        self.e = ray[:2] / nh
        self.el = math.atan2(float(ray[2]), nh)
        self.rho = self.K / h * math.cos(self.el)          # Horizontal range
        ax, ay = bbox_center_angles((x0, y0, x1, y1), W, H, prm.fov_h_deg, prm.fov_v_deg)
        self.ax, self.ay = ax, ay
        if self.t_bbox is not None and self.cfg.k_yaw_i > 0 and not self.accel_on:   # Freeze yaw integrator during ACCEL
            lim = math.radians(self.cfg.yaw_i_max_deg)
            self.yaw_i = float(np.clip(self.yaw_i + self.cfg.k_yaw_i * ax * min(max(t - self.t_bbox, 0.0), 0.5), -lim, lim))
        self.yaw_goal = float(st.yaw_rad) - ax - self.yaw_i  # Target right (ax > 0) -> decrease ENU yaw (turn right)
        self.t_bbox = t


def make_simple_follow_accel() -> SimpleFollow:
    """Factory for SimpleFollow with heading-hold acceleration enabled."""
    return SimpleFollow(SimpleFollowConfig(accel=True))
