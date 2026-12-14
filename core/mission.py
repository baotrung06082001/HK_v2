"""core/mission.py — mission state flow: TRACKING -> Go -> FOLLOW (frozen prediction) -> HOVER.

Pure Python (no GUI/ROS/MAVLink) so both the GUI and ROS nodes share the same mission logic.

  * tracking : EKF ingests measurements continuously and the predictor generates fresh 60 s tables;
               the drone holds at its initial position (plans are preview-only).
  * go       : at t_go, the prediction table and k = 0 state estimate are frozen and EKF ingestion stops
               in open-loop mode. The planner runs receding-horizon updates at 1-2 Hz against the
               remaining slice of the frozen table (from t_now), computing safety clearance relative to
               the predicted target position.
  * beyond 60 s: when the original 60 s frozen table expires, FrozenTarget.extend appends constant-
               velocity extrapolation from the final row (with growing position covariance) while the
               camera-based corrector (core/visual.py) keeps the target centered without ISAC updates.
  * hover    : entered when a post-breakpoint behavior finishes (e.g., LAST_PHASE done) or when no
               target prediction remains.

All quantities are in ENU (m, m/s, rad) per docs/CONVENTIONS.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .geo import wrap_pi
from .planner_api import PHASE_FOLLOW, CarState, DroneState, PlannerParams, PlanTable
from .predictor import ENUPrediction

PHASE_TRACKING, PHASE_GO, PHASE_HOVER = "tracking", "go", "hover"
STATUS_HOVER = "hover"
G = 9.80665


def slice_prediction(pred: ENUPrediction, t_now: float, min_rows: int = 2) -> Optional[ENUPrediction]:
    """Return the portion of the prediction table with t > t_now and t_ref_s = t_now, or None if < min_rows remain."""
    keep = pred.t_s > t_now + 1e-9
    if int(keep.sum()) < min_rows:
        return None
    return replace(pred, t_ref_s=float(t_now), t_s=pred.t_s[keep], p_enu=pred.p_enu[keep], v_enu=pred.v_enu[keep],
                   sigma_p_enu=pred.sigma_p_enu[keep], sigma_v_enu=pred.sigma_v_enu[keep],
                   cov_pv_en=pred.cov_pv_en[keep], psi_rad=pred.psi_rad[keep])


def car_state_at(pred: ENUPrediction, car0: CarState, t: float) -> CarState:
    """Predicted target state at t, linearly interpolated across car0 (k = 0) and prediction rows, clamped to [car0.t, t_last]."""
    ts = np.concatenate([[car0.t_s], pred.t_s])
    ps = np.vstack([car0.p_enu, pred.p_enu])
    vs = np.vstack([car0.v_enu, pred.v_enu])
    t = float(np.clip(t, ts[0], ts[-1]))
    p = np.array([np.interp(t, ts, ps[:, i]) for i in range(3)])
    v = np.array([np.interp(t, ts, vs[:, i]) for i in range(3)])
    psi_all = np.concatenate([[car0.psi_rad], pred.psi_rad])
    ok = np.isfinite(psi_all)
    psi = math.nan
    if ok.any():
        psi = float(wrap_pi(np.interp(t, ts[ok], np.unwrap(psi_all[ok]))))
    return CarState(t_s=t, p_enu=p, v_enu=v, psi_rad=psi)


class ArrivalDetector:
    """Detects arrival at the follow point (end of approach, start of follow phase) from the MEASURED
    drone state relative to the estimated follow point (predicted/frozen target + visual bias + offset),
    rather than the planner's nominal rendezvous time T_c. Shared by chase_node and the GUI simulator.

      * capture: |p - follow_point| <= pos_tol and |v - v*| <= vel_tol (matching planner capture tolerances);
      * steady (fallback): |v - v*| <= vel_tol, |p - follow_point| <= steady_max_m, and position error
        stays within steady_band_m for steady_hold_s (handles cases where altitude, FOV, or d_min
        constraints hold the drone slightly outside pos_tol).
    The approach phase does not falsely trigger steady because |v - v*| remains large."""

    def __init__(self, pos_tol_m: float, vel_tol_mps: float, steady_hold_s: float = 3.0, steady_band_m: float = 1.0,
                 steady_max_m: float = 15.0) -> None:
        self.pos_tol_m, self.vel_tol_mps = pos_tol_m, vel_tol_mps
        self.steady_hold_s, self.steady_band_m, self.steady_max_m = steady_hold_s, steady_band_m, steady_max_m
        self.reset()

    def reset(self) -> None:
        self.t_s: Optional[float] = None          # arrival timestamp (caller's clock); None = not yet arrived
        self.mode = ""                            # "capture" | "steady"
        self.d_m = self.dv_mps = math.nan         # position / velocity error at arrival
        self._t0 = self._d0 = math.nan

    @property
    def arrived(self) -> bool:
        return self.t_s is not None

    def update(self, t: float, d: float, dv: float) -> bool:
        """Update with d = |p - follow_point| and dv = |v - v*|. Returns True once on first arrival."""
        if self.t_s is not None or not (math.isfinite(d) and math.isfinite(dv)):
            return False
        if d <= self.pos_tol_m and dv <= self.vel_tol_mps:
            self.t_s, self.mode, self.d_m, self.dv_mps = t, "capture", d, dv
            return True
        if dv > self.vel_tol_mps or d > self.steady_max_m:
            self._t0 = math.nan
            return False
        if math.isnan(self._t0) or abs(d - self._d0) > self.steady_band_m:
            self._t0, self._d0 = t, d
        elif t - self._t0 >= self.steady_hold_s:
            self.t_s, self.mode, self.d_m, self.dv_mps = t, "steady", d, dv
            return True
        return False


def tail_chase_handoff_ready(
    drone_p: np.ndarray,
    drone_v: np.ndarray,
    target_p: np.ndarray,
    target_v: np.ndarray,
    d_follow_m: float,
    pos_tol_m: float,
    t_now: float,
    t_capture_s: Optional[float],
    n_fresh_dets: int,
    behind_mode: bool = False,
) -> bool:
    """True when DnB / UtI has reached the tail-chase entry aligned toward the target and should hand off
    seamlessly to LAST_PHASE without waiting for final velocity-matching braking at the follow point.

    Always requires forward alignment along the target LOS (never hands off while flying backwards through
    the follow point during a head-on overshoot/turnaround) and bounded perpendicular drift."""
    if not math.isfinite(d_follow_m):
        return False
    dp = np.asarray(drone_p, float)
    dv = np.asarray(drone_v, float)
    tp = np.asarray(target_p, float)
    tv = np.asarray(target_v, float)
    rel = tp - dp
    r_dist = float(np.linalg.norm(rel))
    if r_dist <= 1e-6:
        return True
    u_los = rel / r_dist
    v_along = float(np.dot(u_los, dv))
    v_rel = dv - tv
    v_close = float(np.dot(v_rel, u_los))
    v_perp = float(np.linalg.norm(v_rel - v_close * u_los))
    vh_t = float(math.hypot(float(tv[0]), float(tv[1])))
    h_tgt = np.array([float(tv[0]) / vh_t, float(tv[1]) / vh_t, 0.0]) if vh_t > 1.0 else None

    # Never hand off while flying away from the target or opposite to target heading (incomplete head-on turnaround)
    if v_along < 0.0:
        return False
    if h_tgt is not None and float(np.dot(h_tgt, dv)) < -0.5:
        return False

    # Follow-point / T_c handoff (can trigger before visual lock): also require closing or matched speed
    # (v_close >= -2 m/s) so we never interrupt SOCP mid-turnaround while still rapidly opening.
    if v_close >= -2.0 and v_perp <= 8.0:
        if d_follow_m <= max(float(pos_tol_m), 4.5):
            return True
        if (t_capture_s is not None and math.isfinite(float(t_capture_s))
                and t_now >= float(t_capture_s) - 0.05 and d_follow_m <= 12.0):
            return True

    # Early visual tail-chase handoff: drone is already behind the target, aligned forward with low lateral
    # slip, and holding >= 2 fresh camera detections -> seamlessly enter visual PN without waiting out a
    # coarse behind-window glide.
    if n_fresh_dets < 2:
        return False
    if not (14.0 <= r_dist <= (160.0 if behind_mode else 90.0)):
        return False
    if v_perp > 5.0:
        return False
    if behind_mode:
        if v_along < 0.25 * vh_t:
            return False
    elif v_close < -2.0:
        return False
    if h_tgt is not None:
        if float(np.dot(h_tgt, dp - tp)) > -12.0:
            return False
        if float(np.dot(h_tgt, dv)) < 0.0:
            return False
    return True


@dataclass
class ApproachLock:
    """Locks the open-loop approach trajectory until rendezvous (`t_capture_s`).

    On a frozen prediction table, replanning during approach adds no new target information and can
    cause trajectory jumps from T_c grid/horizon discretization changes, inducing unnecessary pitch
    and camera oscillation. Holding the first valid capture plan (`status == "ok"`) lets the flight
    controller track smooth (p, v, a) setpoints directly.

    Safety net: if measured drone state deviates from the locked reference by more than `abort_m`
    or `abort_mps`, the lock is released and the planner replans from the measured state. After
    `t_capture_s`, the lock expires and receding-horizon replanning resumes for the follow phase."""

    abort_m: float = 15.0
    abort_mps: float = 6.0
    t_until_s: Optional[float] = None     # locked until this timestamp (t_capture of the locked plan)
    n_locks: int = 0
    n_aborts: int = 0
    last_abort: str = ""

    @property
    def active(self) -> bool:
        return self.t_until_s is not None

    def reset(self) -> None:
        self.t_until_s = None

    def hold(self, plan: Optional[PlanTable], drone: DroneState) -> bool:
        """Return True to keep `plan` without replanning. Releases lock and returns False if expired, missing, or off-track."""
        if self.t_until_s is None or plan is None:
            return False
        t = float(drone.t_s)
        if t >= self.t_until_s or not (plan.t_s[0] <= t <= plan.t_s[-1]):
            self.t_until_s = None
            return False
        p, v, _ = plan.at(t)
        dp, dv = float(np.linalg.norm(p - drone.p_enu)), float(np.linalg.norm(v - drone.v_enu))
        if dp > self.abort_m or dv > self.abort_mps:
            self.t_until_s = None
            self.n_aborts += 1
            self.last_abort = f"t={t:.2f}: drone {dp:.1f} m / {dv:.1f} m/s off the locked approach -> replan from measured state"
            return False
        return True

    def offer(self, plan: PlanTable, t_now: float) -> bool:
        """Lock a newly computed plan if it has a valid future capture time inside its horizon. Returns True if locked."""
        tc = plan.info.get("t_capture_s")
        if plan.info.get("status") != "ok" or tc is None or not math.isfinite(tc) or not (t_now < tc <= plan.t_s[-1]):
            return False
        self.t_until_s = float(tc)
        self.n_locks += 1
        return True


def brake_plan(drone: DroneState, prm: PlannerParams, horizon_s: Optional[float] = None) -> PlanTable:
    """Brake to a stop and hover in place. Horizontal deceleration is capped at
    min(a_max, g * tan(tilt_max)) * plan_margin opposite horizontal velocity; vertical deceleration
    uses az_dn / az_up * plan_margin. Analytic (solver-free), always feasible."""
    H = prm.horizon_s if horizon_s is None else float(horizon_s)
    n = int(round(H / prm.dt_s)) + 1
    trel = prm.dt_s * np.arange(n)
    p0 = np.asarray(drone.p_enu, float)
    v0 = np.asarray(drone.v_enu, float)
    a_h = prm.plan_margin * min(prm.a_max_mps2, G * math.tan(math.radians(prm.tilt_max_deg)))
    p = np.repeat(p0[None, :], n, axis=0)
    v = np.zeros((n, 3))
    a = np.zeros((n, 3))
    vh = v0[:2]
    sh = float(np.linalg.norm(vh))
    if sh > 1e-9:
        d = vh / sh
        ts = sh / a_h
        tt = np.minimum(trel, ts)
        p[:, :2] += d[None, :] * (sh * tt - 0.5 * a_h * tt * tt)[:, None]
        v[:, :2] = d[None, :] * np.maximum(sh - a_h * trel, 0.0)[:, None]
        a[:, :2] = np.where((trel < ts)[:, None], -a_h * d[None, :], 0.0)
    vz = float(v0[2])
    if abs(vz) > 1e-9:
        az = prm.plan_margin * (prm.az_dn_max_mps2 if vz > 0 else prm.az_up_max_mps2)   # climbing -> decelerate downward
        ts = abs(vz) / az
        tt = np.minimum(trel, ts)
        sgn = math.copysign(1.0, vz)
        p[:, 2] += sgn * (abs(vz) * tt - 0.5 * az * tt * tt)
        v[:, 2] = sgn * np.maximum(abs(vz) - az * trel, 0.0)
        a[:, 2] = np.where(trel < ts, -sgn * az, 0.0)
    info = dict(status=STATUS_HOVER, solve_ms=0.0)
    return PlanTable(t_s=drone.t_s + trel, p_enu=p, v_enu=v, a_enu=a, yaw_rad=np.full(n, float(drone.yaw_rad)),
                     phase=np.full(n, PHASE_FOLLOW), t_ref_s=drone.t_s, planner="brake-hover", info=info)


def extrapolate_cv(pred: ENUPrediction, t_until: float) -> ENUPrediction:
    """Append constant-velocity rows past the last row of `pred` up to `t_until` (using the table's
    final step size): p = p_L + v_L * dt, v = v_L, psi = psi_L, and propagate [pE, pN, vE, vN]
    covariance via P = F P_L F^T with F = [[I, dt*I], [0, I]]. Returns `pred` unchanged if long enough."""
    tL = float(pred.t_s[-1])
    if t_until <= tL + 1e-9:
        return pred
    dt = float(pred.t_s[-1] - pred.t_s[-2]) if len(pred) >= 2 else 0.5
    dt = dt if dt > 1e-6 else 0.5
    dts = dt * np.arange(1, int(math.ceil((t_until - tL) / dt)) + 1)
    pL, vL = pred.p_enu[-1], pred.v_enu[-1]
    sp, sv, PL = pred.sigma_p_enu[-1], pred.sigma_v_enu[-1], pred.cov_pv_en[-1]
    I2 = np.eye(2)
    covs = []
    for d in dts:
        F = np.block([[I2, d * I2], [np.zeros((2, 2)), I2]])
        covs.append(F @ PL @ F.T)
    covs = np.array(covs)
    sig_p = np.column_stack([np.sqrt(np.maximum(covs[:, 0, 0], 0)), np.sqrt(np.maximum(covs[:, 1, 1], 0)),
                             np.sqrt(sp[2] ** 2 + (sv[2] * dts) ** 2)])
    return replace(pred, t_s=np.concatenate([pred.t_s, tL + dts]),
                   p_enu=np.vstack([pred.p_enu, pL + dts[:, None] * vL]), v_enu=np.vstack([pred.v_enu, np.tile(vL, (dts.size, 1))]),
                   sigma_p_enu=np.vstack([pred.sigma_p_enu, sig_p]), sigma_v_enu=np.vstack([pred.sigma_v_enu, np.tile(sv, (dts.size, 1))]),
                   cov_pv_en=np.concatenate([pred.cov_pv_en, covs]), psi_rad=np.concatenate([pred.psi_rad, np.full(dts.size, pred.psi_rad[-1])]))


@dataclass
class FrozenTarget:
    """Prediction table and k = 0 state estimate frozen at t_go, supplying target slices for t_now >= t_go.

    When `extend=True` (default), once the original 60 s table nears exhaustion, constant-velocity
    extrapolation (`extrapolate_cv`) keeps at least `extend_horizon_s` ahead while visual correction
    compensates drift. When `extend=False`, `at()` returns None past `t_end_s` (triggering brake + hover)."""

    pred: ENUPrediction
    car0: CarState
    t_go_s: float
    end_margin_s: float = 1.0           # remaining prediction below this threshold marks end of original table (t_end_s)
    extend: bool = True
    extend_horizon_s: float = 60.0      # when extending: maintain at least this much horizon ahead of t_now

    def __post_init__(self) -> None:
        self._ext = self.pred

    @property
    def t_end_s(self) -> float:
        """End of the original 60 s prediction table (extrapolated beyond this if `extend=True`)."""
        return float(self.pred.t_s[-1]) - self.end_margin_s

    def past_table(self, t_now: float) -> bool:
        return t_now >= self.t_end_s - 1e-9

    def exhausted(self, t_now: float) -> bool:
        return (not self.extend) and self.past_table(t_now)

    def table_until(self, t_until: float) -> ENUPrediction:
        """Frozen table (extended if `extend=True`) covering at least up to `t_until`."""
        if self.extend and float(self._ext.t_s[-1]) < t_until:
            self._ext = extrapolate_cv(self._ext, t_until + self.extend_horizon_s)   # extend in chunks rather than row-by-row
        return self._ext

    def state_at(self, t: float) -> CarState:
        """Frozen target state (without visual bias) at `t`, including constant-velocity extension past the table."""
        return car_state_at(self.table_until(t + self.end_margin_s), self.car0, t)

    def at(self, t_now: float):
        """Return (prediction slice from t_now, predicted CarState at t_now), or None if exhausted (`extend=False`)."""
        if self.exhausted(t_now):
            return None
        pr = self.table_until(t_now + self.extend_horizon_s) if self.extend else self.pred
        sl = slice_prediction(pr, t_now)
        if sl is None:
            return None
        return sl, car_state_at(pr, self.car0, t_now)
