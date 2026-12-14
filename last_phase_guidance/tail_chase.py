from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np

from core.behavior import BehaviorContext, LastPhase, StateSample
from core.camera_mount import camera_axes_R, mount_kw
from core.geo import wrap_pi
from core.planner_api import PHASE_FOLLOW, PlannerParams, PlanTable
from core.visual import focal_px

from . import frames
from .interceptor_guidance import guidance as lib
from .interceptor_guidance.guidance import (Camera, GuidanceParams, InterceptorState, TargetObservation,
                                            TTSplitAccelerationGuidance)

G = 9.80665
MODE_FALLBACK, MODE_GUIDANCE = "FALLBACK", "GUIDANCE"


@dataclass(frozen=True)
class TailChaseConfig:
    a_max_mps2: Optional[float] = 5.0      # Optional horizontal acceleration cap (m/s^2); None uses PlannerParams.a_max_mps2
    plan_period_s: float = 0.05          # ~20 Hz planning rate (plus immediate replan on detection)
    plan_dt_s: float = 0.05
    plan_horizon_s: float = 2.0
    accel_hold_s: float = 0.25           # Max hold duration for a_cmd after frame timestamp
    frame_gap_s: float = lib.TT_MAX_OBSERVATION_AGE_S     # Reset PNG history on frame gap above threshold
    max_cmd_age_s: float = lib.TT_RATE_MAX_SETPOINT_AGE_S # Fall back if latest guidance command is stale
    pending_max_age_s: float = 0.5       # Drop detections waiting too long for bracketing state
    acquire_timeout_s: float = 3.0
    lost_timeout_s: float = 2.0
    max_duration_s: float = 60.0
    default_width: int = 1440
    default_height: int = 1080


def guidance_params(prm: PlannerParams) -> GuidanceParams:
    """Build GuidanceParams from default gains and kinematic limits in PlannerParams."""
    p = lib.default_params()
    p.mass = 1.0
    v_max, a_max, j_max = float(prm.v_max_mps), float(prm.a_max_mps2), float(prm.j_max_mps3)
    p.max_lift = (float(prm.thrust_acc_max_mps2) if prm.thrust_acc_max_mps2 > 0
                  else math.hypot(a_max, G + float(prm.az_up_max_mps2)))
    p.max_speed = v_max
    p.max_acceleration = a_max
    p.track_speed = v_max
    p.speed_accel = a_max
    p.speed_accel_jerk = j_max
    p.allocated_accel_jerk = j_max
    return p


def limit_accel(a: np.ndarray, prm: PlannerParams) -> np.ndarray:
    """Clamp acceleration to drone limits: horizontal <= min(a_max, (g + a_z)*tan(tilt_max)), vertical in [-az_dn, az_up]."""
    a = np.asarray(a, float).copy()
    a[2] = float(np.clip(a[2], -prm.az_dn_max_mps2, prm.az_up_max_mps2))
    ah = min(prm.a_max_mps2, (G + a[2]) * math.tan(math.radians(prm.tilt_max_deg)))
    n = math.hypot(a[0], a[1])
    if n > ah > 0:
        a[:2] *= ah / n
    return a


def limit_velocity(v: np.ndarray, prm: PlannerParams) -> np.ndarray:
    v = np.asarray(v, float).copy()
    n = math.hypot(v[0], v[1])
    if n > prm.v_max_mps:
        v[:2] *= prm.v_max_mps / n
    v[2] = float(np.clip(v[2], -prm.vz_dn_max_mps, prm.vz_up_max_mps))
    return v


def _slew(v0: np.ndarray, target: np.ndarray, rate: float, dt: float) -> np.ndarray:
    d = target - v0
    n = float(np.linalg.norm(d))
    step = rate * max(dt, 0.0)
    return target.copy() if n <= step else v0 + d * (step / n)


def effective_params(prm: PlannerParams, cfg: TailChaseConfig) -> PlannerParams:
    """Return PlannerParams with a_max_mps2 capped by cfg.a_max_mps2 if set and lower."""
    if cfg.a_max_mps2 is None or float(cfg.a_max_mps2) >= float(prm.a_max_mps2):
        return prm
    return replace(prm, a_max_mps2=float(cfg.a_max_mps2))


class TailChaseLastPhase(LastPhase):
    implemented = True

    def __init__(self, cfg: Optional[TailChaseConfig] = None) -> None:
        self.cfg = cfg or TailChaseConfig()
        self.plan_period_s = self.cfg.plan_period_s
        self._notes: List[str] = []
        self._gp: Optional[GuidanceParams] = None
        self.core: Optional[TTSplitAccelerationGuidance] = None
        self.mode = MODE_FALLBACK
        self.t_start: Optional[float] = None
        self.t_used = -math.inf              # Last processed or discarded frame timestamp
        self.t_good_img: Optional[float] = None
        self.t_good_proc: Optional[float] = None
        self.t_last_track: Optional[float] = None
        self.a_cmd = np.zeros(3)
        self.yaw_goal: Optional[float] = None
        self.fb_v: Optional[np.ndarray] = None
        self.fb_t: Optional[float] = None
        self._waiting: List[dict] = []
        self._last_ctx = None
        self.done_reason = ""
        self.last_reason = ""
        self.n_frames = self.n_valid = self.n_no_state = self.n_resets = self.n_lost = 0
        self.last_result: Optional[lib.GuidanceResult] = None

    # ------------------------------------------------------------------ LastPhase contract
    def start(self, ctx: BehaviorContext) -> None:
        self._gp = guidance_params(effective_params(ctx.prm, self.cfg))
        self.core = TTSplitAccelerationGuidance(self._gp)
        self.t_start = ctx.t_breakpoint_s
        self._note(f"t = {ctx.t_now_s:.2f} s: LAST_PHASE tail_chase start (PNG Ky={self._gp.Ky} Kz={self._gp.Kz}, "
                   f"v ≤ {self._gp.max_speed:.1f} m/s, a ≤ {self._gp.max_acceleration:.1f} m/s², no d_min)")

    def plan(self, ctx: BehaviorContext) -> Optional[PlanTable]:
        self._sync(ctx)
        st = ctx.states.latest() if ctx.states is not None else None
        if st is None:
            return None                                   # Defer to default follow plan until state arrives
        prm, t_now = effective_params(ctx.prm, self.cfg), ctx.t_now_s
        if self.mode == MODE_GUIDANCE and self.t_good_proc is not None and t_now - self.t_good_proc > self.cfg.max_cmd_age_s:
            self._to_fallback(t_now, "STALE_GUIDANCE_FRAME")
        n = max(2, int(round(self.cfg.plan_horizon_s / self.cfg.plan_dt_s)) + 1)
        ts = t_now + self.cfg.plan_dt_s * np.arange(n)
        yaw0 = st.yaw_rad
        if self.mode == MODE_GUIDANCE:
            v, a = self._rows_guidance(st, ts, prm)
            goal = self.yaw_goal if self.yaw_goal is not None else yaw0
        else:
            v, a = self._rows_fallback(st, ts, t_now, prm)
            goal = yaw0
        p = self._integrate(st, ts, v)
        lim = math.radians(prm.yaw_rate_max_dps)
        dyaw = float(wrap_pi(goal - yaw0))
        yaw = wrap_pi(yaw0 + np.clip(dyaw, -lim * (ts - st.t_s), lim * (ts - st.t_s)))
        sc = self.core.speed_control
        info = dict(status="ok", mode=self.mode, speed_phase=sc.phase, speed_target_mps=float(sc.target_speed),
                    hold_bbox_size=sc.bbox_size, n_frames=self.n_frames, n_valid=self.n_valid, n_resets=self.n_resets,
                    reason=self.last_reason, a_cmd_enu=[float(x) for x in a[0]])
        return PlanTable(t_s=ts, p_enu=p, v_enu=v, a_enu=a, yaw_rad=np.asarray(yaw, float),
                         phase=np.full(n, PHASE_FOLLOW), t_ref_s=t_now, planner="last_phase", info=info)

    def done(self, ctx: BehaviorContext) -> bool:
        self._sync(ctx)
        t = ctx.t_now_s
        el = t - (self.t_start if self.t_start is not None else t)
        if el > self.cfg.max_duration_s:
            self.done_reason = f"max duration {self.cfg.max_duration_s:.0f} s"
        elif self.t_last_track is None and el > self.cfg.acquire_timeout_s:
            self.done_reason = f"target never seen in {self.cfg.acquire_timeout_s:.1f} s"
        elif self.t_last_track is not None and t - self.t_last_track > self.cfg.lost_timeout_s:
            self.done_reason = f"target lost > {self.cfg.lost_timeout_s:.1f} s (last bbox t = {self.t_last_track:.2f} s)"
        else:
            return False
        self._note(f"t = {t:.2f} s: LAST_PHASE end: {self.done_reason}; frames {self.n_frames}, valid {self.n_valid}, "
                   f"resets {self.n_resets}, speed phase {self.core.speed_control.phase}")
        return True

    def status(self) -> dict:
        sc = self.core.speed_control if self.core is not None else None
        return dict(mode=self.mode, speed_phase=None if sc is None else sc.phase,
                    speed_target_mps=None if sc is None else float(sc.target_speed),
                    hold_bbox_size=None if sc is None else sc.bbox_size, frames=self.n_frames, valid=self.n_valid,
                    no_state=self.n_no_state, resets=self.n_resets, reason=self.last_reason, done_reason=self.done_reason)

    def pop_notes(self) -> List[str]:
        out, self._notes = self._notes, []
        return out

    # ------------------------------------------------------------------ frame processing
    def _sync(self, ctx: BehaviorContext) -> None:
        """Feed new detections into the core in timestamp order (idempotent per ctx)."""
        if ctx is self._last_ctx:
            return
        self._last_ctx = ctx
        if self.core is None:
            self.start(ctx)
        self._waiting.extend(d for d in ctx.detections if float(d.get("t", -math.inf)) > self.t_used)
        self._waiting.sort(key=lambda d: float(d["t"]))
        keep: List[dict] = []
        for i, d in enumerate(self._waiting):
            t = float(d["t"])
            if t <= self.t_used:
                continue
            res = self._frame(d, ctx)
            if res == "NO_STATE":
                if ctx.t_now_s - t <= self.cfg.pending_max_age_s:
                    keep = self._waiting[i:]                 # Wait for bracketing drone state on next cycle
                    break
                self.n_no_state += 1
                self.t_used = t
        self._waiting = keep

    def _frame(self, d: dict, ctx: BehaviorContext) -> str:
        t = float(d["t"])
        bb = d.get("bbox")
        if d.get("state") != "TRACK" or bb is None:
            self.n_lost += 1
            self.t_used = t
            if self.mode == MODE_GUIDANCE or self.core.previous_timestamp is not None:
                self._to_fallback(ctx.t_now_s, "NO_BBOX")
            return "LOST"
        st = ctx.states.at(t) if ctx.states is not None else None
        if st is None:
            return "NO_STATE"
        self.t_used = t
        self.t_last_track = t
        self.n_frames += 1
        prm = effective_params(ctx.prm, self.cfg)
        W = float(d.get("width") or self.cfg.default_width)
        H = float(d.get("height") or self.cfg.default_height)
        if self.core.previous_timestamp is not None and t - self.core.previous_timestamp > self.cfg.frame_gap_s:
            self._to_fallback(ctx.t_now_s, "FRAME_GAP")
        R = st.R_body
        axes = camera_axes_R(R, prm.cam_tilt_deg, **mount_kw(prm))
        fx, fy = focal_px(W, H, prm.fov_h_deg, prm.fov_v_deg)
        cam = Camera(fx, fy, 0.5 * W, 0.5 * H, frames.R_bc_from_axes(R, axes))
        v_ned = frames.vec_enu_to_ned(st.v_enu)
        state = InterceptorState(t, v_ned, frames.R_eb_ned(R))
        box = tuple(float(x) for x in bb)
        self.core.speed_control.observe_bbox(box, W, H, t, float(np.linalg.norm(v_ned)))
        tid = d.get("track_id")
        res = self.core.update(TargetObservation(0 if tid is None else tid, t, 0.5 * (box[0] + box[2]),
                                                 0.5 * (box[1] + box[3])), cam, state)
        self.last_result = res
        if res.valid:
            self.n_valid += 1
            self.a_cmd = limit_accel(frames.vec_ned_to_enu(res.desired_acceleration_e), prm)
            self.yaw_goal = float(res.qz)              # qz = atan2(N, E) of LOS = ENU yaw
            self.t_good_img, self.t_good_proc = t, ctx.t_now_s
            if self.mode != MODE_GUIDANCE:
                self._note(f"t = {ctx.t_now_s:.2f} s: LAST_PHASE -> GUIDANCE (PNG), speed phase "
                           f"{self.core.speed_control.phase}")
            self.mode = MODE_GUIDANCE
            self.fb_v = self.fb_t = None
            self.last_reason = ""
        else:
            self.last_reason = res.reason
            if self.mode == MODE_GUIDANCE:
                self._to_fallback(ctx.t_now_s, f"INVALID_OUTPUT: {res.reason}")
        return "OK"

    def _to_fallback(self, t_now: float, reason: str) -> None:
        sc = self.core.speed_control
        sc.pause_observation()
        self.core = TTSplitAccelerationGuidance(self._gp)
        self.core.speed_control = sc                       # Preserve ACCELERATE/HOLD speed phase across reset
        if self.mode == MODE_GUIDANCE:
            self._note(f"t = {t_now:.2f} s: LAST_PHASE {reason} -> FALLBACK (reset PNG history, keep speed phase {sc.phase})")
        self.mode = MODE_FALLBACK
        self.n_resets += 1
        self.last_reason = reason
        self.t_good_img = self.t_good_proc = None

    # ------------------------------------------------------------------ PlanTable rollout rows
    def _rows_guidance(self, st: StateSample, ts: np.ndarray, prm: PlannerParams):
        a = self.a_cmd
        t_end = max(st.t_s, (self.t_good_img if self.t_good_img is not None else st.t_s) + self.cfg.accel_hold_s)
        tau = np.clip(ts - st.t_s, 0.0, t_end - st.t_s)
        v = np.array([limit_velocity(st.v_enu + a * x, prm) for x in tau])
        acc = np.where(((ts < t_end) & np.isclose(np.linalg.norm(v - (st.v_enu + a * tau[:, None]), axis=1), 0.0))[:, None],
                       a[None, :], 0.0)
        return v, acc

    def _rows_fallback(self, st: StateSample, ts: np.ndarray, t_now: float, prm: PlannerParams):
        prm = effective_params(prm, self.cfg)
        sc = self.core.speed_control
        psi = st.yaw_rad
        target = limit_velocity(np.array([math.cos(psi), math.sin(psi), 0.0]) * float(sc.target_speed), prm)
        rate = float(prm.a_max_mps2)                     # Slew rate capped by effective a_max_mps2
        if self.fb_v is None:
            self.fb_v, self.fb_t = st.v_enu.copy(), t_now
        dt = min(max(t_now - self.fb_t, 0.0), lib.TT_SPEED_SLEW_MAX_DT_S)
        prev = self.fb_v.copy()
        self.fb_v = _slew(self.fb_v, target, rate, dt)
        if dt > 1e-6:
            sc.synchronize_fallback(frames.vec_enu_to_ned((self.fb_v - prev) / dt), frames.vec_enu_to_ned(st.v_enu),
                                    dt, self._gp)
        self.fb_t = t_now
        v = np.array([_slew(self.fb_v, target, rate, float(x - t_now)) for x in ts])
        d = target - self.fb_v
        nd = float(np.linalg.norm(d))
        a_dir = d / nd * rate if nd > 1e-9 else np.zeros(3)
        acc = np.where((np.linalg.norm(target[None, :] - v, axis=1) > 1e-9)[:, None], a_dir[None, :], 0.0)
        return v, acc

    @staticmethod
    def _integrate(st: StateSample, ts: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Extrapolate p(t0) from st.p_enu + st.v_enu * (t0 - st.t_s), then trapezoid-integrate v."""
        p0 = st.p_enu + st.v_enu * max(ts[0] - st.t_s, 0.0)
        dp = 0.5 * (v[1:] + v[:-1]) * np.diff(ts)[:, None]
        return np.vstack([p0, p0 + np.cumsum(dp, axis=0)])

    def _note(self, s: str) -> None:
        self._notes.append(s)
        del self._notes[:-50]
