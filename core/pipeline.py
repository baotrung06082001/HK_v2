"""core/pipeline.py — onboard drone processing pipeline, pure Python (no ROS/GUI/MAVLink):

    Measurement (ISAC) -> Tracker (EKF) -> TrajectoryPredictor (120-row table + sigma) -> SocpPlanner -> PlanTable
                                         +------------------- mission (core/mission.py) -------------------+

The ROS node `ros2_nodes/chase_node.py` translates messages to and from this pipeline; the GUI
(`gui/session.py`) runs its own loop with the same mission logic.

Phases (core/mission.py): tracking -> go -> hover.
  * closed_loop = False (default): after Go, EKF stops ingesting target measurements and the
    planner tracks the frozen prediction table plus visual bbox bias correction (core/visual.py).
    Once the initial 60 s table expires, `FrozenTarget` extends it with constant-velocity
    extrapolation while camera feedback maintains tracking.
  * closed_loop = True: after Go, EKF continues ingesting measurements and the planner tracks the
    latest prediction table.

Replan initial state: because a real/SITL drone lags setpoints, when the measured drone state lies
within `replan_ref_tol_m` / `replan_ref_tol_mps` of the active plan reference, replanning starts
from that reference (keeping p, v, a continuous and jerk-free); otherwise it resets from the
measured state. All timestamps use the message clock consistently throughout a session.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Deque, List, Optional

import numpy as np

from .behavior import BEHAVIOR_LAST_PHASE, BehaviorRunner
from .camera_mount import mount_kw
from .direct_intercept import DirectInterceptV1
from .ekf import Tracker, TrackerConfig, UpdateInfo
from .geo import GeoFrame
from .io_schema import Measurement, PredictionTable
from .mission import PHASE_GO, PHASE_HOVER, PHASE_TRACKING, ApproachLock, ArrivalDetector, FrozenTarget, brake_plan, tail_chase_handoff_ready
from .planner_api import (APPROACH_BEHIND_MODES, APPROACH_DIRECT, APPROACH_DIRECT_INTCPTV_1, APPROACH_DNB,
                          APPROACH_SEAMLESS_INTERCEPT_MODES, CarState, DroneState, Planner, PlannerParams, PlanTable,
                          auto_behavior_for_approach)
from .predictor import ENUPrediction, TrajectoryPredictor
from .visual import VisualCorrector
from .zoom import ZoomController, offset_norm, scale_offset_horizontal


@dataclass(frozen=True)
class PipelineConfig:
    predict_period_s: float = 0.1        # 10 Hz prediction table rate
    plan_period_s: float = 1.0 / 1.5     # 1.5 Hz receding-horizon replanning
    closed_loop: bool = False
    replan_ref_tol_m: float = 3.0        # replan from active plan reference when within this position tolerance (continuous)
    replan_ref_tol_mps: float = 2.0
    bias_sigma_pos_m: float = 0.5        # TrajectoryPredictor position uncertainty floor
    bias_sigma_vel_mps: float = 0.1
    v_max_target_mps: Optional[float] = None   # predictor sigma cap (v_max * horizon); None = disabled
    preview_plan: bool = True            # before Go: compute preview plans from the waiting drone position
    lock_approach: bool = True           # open-loop: lock the approach trajectory until rendezvous (core/mission.ApproachLock)
    lock_abort_m: float = 15.0           # release lock and replan from measured state if position error exceeds this
    lock_abort_mps: float = 6.0
    zoom_settle_m: float = 2.0           # Zoom adjusts follow distance only when settled within this position error
    zoom_settle_mps: float = 1.0
    follow_a_max_mps2: float = 3.0       # post-arrival (follow/Zoom) horizontal accel cap for low tilt and stable footage
    follow_j_max_mps3: float = 4.0       # post-arrival jerk cap; <= 0 uses full drone kinematics
    visual_correction: bool = True       # open-loop post-Go: correct frozen target position via camera bbox (core/visual.py)


@dataclass
class PipelineCounters:
    n_meas: int = 0
    n_gated: int = 0
    n_ignored: int = 0       # measurements arriving after Go when closed_loop = False
    n_dropped: int = 0       # malformed or wrong-clock measurements
    n_plans: int = 0
    n_plan_errors: int = 0


class ChasePipeline:
    def __init__(self, frame: GeoFrame, tracker_cfg: TrackerConfig, planner_params: PlannerParams,
                 planner: Optional[Planner] = None, cfg: Optional[PipelineConfig] = None, clock: Optional[str] = None) -> None:
        self.frame = frame
        self.cfg = cfg or PipelineConfig()
        self.prm = planner_params
        if planner is None:
            from .planner import SocpPlanner
            planner = SocpPlanner()
        self.planner = planner
        self.tracker = Tracker(tracker_cfg, clock=clock)
        self.predictor = TrajectoryPredictor(bias_sigma_pos_m=self.cfg.bias_sigma_pos_m,
                                             bias_sigma_vel_mps=self.cfg.bias_sigma_vel_mps,
                                             v_max_mps=self.cfg.v_max_target_mps)
        self.phase = PHASE_TRACKING
        self.frozen: Optional[FrozenTarget] = None
        self.t_go: Optional[float] = None
        self.pred: Optional[ENUPrediction] = None
        self.pred_version = 0
        self.plan: Optional[PlanTable] = None
        self.plan_version = 0
        self.plan_error = ""
        self.preview: Optional[PlanTable] = None      # preview plan during tracking; NOT executed as flight commands
        self.preview_version = 0
        self.last_info: Optional[UpdateInfo] = None
        self.count = PipelineCounters()
        self.notes: List[str] = []
        self.n_notes = 0                              # total note count (used by nodes to log only new entries)
        self._next_pred = self._next_plan = -math.inf
        self.lock = ApproachLock(abort_m=self.cfg.lock_abort_m, abort_mps=self.cfg.lock_abort_mps)
        self.zoom = ZoomController()                  # active only after set_zoom() and during the follow phase
        # Arrival transition from full-kinematics approach to follow phase (gentle kinematics, Zoom, post-breakpoint
        # behavior) is triggered from measured drone state via ArrivalDetector rather than nominal plan T_c.
        self.arrival = ArrivalDetector(planner_params.capture_pos_tol_m, planner_params.capture_vel_tol_mps)
        self.visual = VisualCorrector()               # open-loop target position bias estimator from bbox
        self._img_h = 0.0                             # image height of the most recent bbox
        self.behavior = BehaviorRunner()              # post-breakpoint behavior manager (core/behavior.py)
        self.direct_icpt = DirectInterceptV1()        # Direct Intcptv_1 closed-loop PN + miss recovery coordinator
        self._dnb_pre_dets: Deque[dict] = deque(maxlen=12)   # recent pre-arrival TRACK detections for warm DnB -> LAST_PHASE handoff
        self._past_table_noted = False                # whether expiry of the initial 60 s table has been logged

    @property
    def _dnb_mode(self) -> bool:
        return self.prm.effective_approach_mode == APPROACH_DNB

    @property
    def _auto_behavior(self) -> Optional[str]:
        return auto_behavior_for_approach(self.prm.effective_approach_mode)

    @property
    def _seamless_intercept(self) -> bool:
        return self.prm.effective_approach_mode in APPROACH_SEAMLESS_INTERCEPT_MODES

    @property
    def _direct_icpt_mode(self) -> bool:
        return self.prm.effective_approach_mode == APPROACH_DIRECT_INTCPTV_1

    @property
    def _direct_icpt_on(self) -> bool:
        return self._direct_icpt_mode and not self.direct_icpt.handed_off

    @property
    def _di_fallback_active(self) -> bool:
        return self._direct_icpt_mode and self.direct_icpt.handed_off

    def _effective_prm(self, prm: PlannerParams) -> PlannerParams:
        if self._di_fallback_active:
            return replace(prm, approach_mode=APPROACH_DIRECT, approach_from_behind=False)
        return prm

    # ------------------------------------------------------------------ measurements
    def ingest(self, m: Measurement) -> Optional[UpdateInfo]:
        if self.phase != PHASE_TRACKING and not self.cfg.closed_loop:
            self.count.n_ignored += 1
            return None
        try:
            info = self.tracker.update(m.to_enu(self.frame))
        except ValueError as e:
            self.count.n_dropped += 1
            self._note(f"dropped measurement t={m.t_meas_s:.3f}: {e}")
            return None
        self.count.n_meas += 1
        self.count.n_gated += info.status == "gated"
        self.last_info = info
        return info

    # ------------------------------------------------------------------ estimation / prediction
    def estimate(self, t_now: float) -> Optional[CarState]:
        """Target state at t_now: live EKF (tracking / closed-loop) or frozen table + visual bias (open-loop Go)."""
        if self._open_loop_go:
            c = self._frozen_raw(t_now)
            return replace(c, p_enu=c.p_enu + self.visual.bias_at(t_now), v_enu=c.v_enu + self.visual.rate_at(t_now))
        tr = self.tracker
        if not tr.initialized:
            return None
        ekf = tr.ekf
        t = max(t_now, ekf.t)
        x, P = ekf.state_at(t)
        z, _ = ekf.pos_vel(x, P)
        up = vup = 0.0
        if tr.alt.initialized:
            xa, _ = tr.alt.state_at(max(t, tr.alt.t))
            up, vup = float(xa[0]), float(xa[1])
        hd = ekf.model.heading(x)
        return CarState(t_s=t, p_enu=np.array([z[0], z[1], up]), v_enu=np.array([z[2], z[3], vup]),
                        psi_rad=math.nan if hd is None else float(hd))

    @property
    def _open_loop_go(self) -> bool:
        return self.phase != PHASE_TRACKING and not self.cfg.closed_loop and self.frozen is not None

    def _frozen_raw(self, t: float) -> CarState:
        """Frozen-table target state without visual bias."""
        return self.frozen.state_at(t)                # extends past the initial 60 s table via constant velocity

    def table(self) -> Optional[PredictionTable]:
        return None if self.pred is None else self.predictor.to_table(self.pred, self.frame)

    def _predict(self, t_now: float, force: bool = False) -> bool:
        live = self.phase == PHASE_TRACKING or self.cfg.closed_loop
        if not live or not self.tracker.initialized:
            return False
        if not force and t_now < self._next_pred:
            return False
        self.pred = self.predictor.predict_enu(self.tracker, t_now)
        self.pred_version += 1
        self._next_pred = t_now + self.cfg.predict_period_s
        return True

    # ------------------------------------------------------------------ mission
    @property
    def can_go(self) -> bool:
        return self.phase == PHASE_TRACKING and self.tracker.initialized

    def go(self, t_now: float, drone: DroneState) -> str:
        if self.phase != PHASE_TRACKING:
            raise ValueError("already in Go phase")
        if not self.tracker.initialized:
            raise ValueError("EKF not initialized: no prediction available")
        self._predict(t_now, force=True)
        self.frozen = FrozenTarget(self.pred, self.estimate(t_now), t_now)
        self.phase, self.t_go = PHASE_GO, t_now
        self.preview = None
        self._dnb_pre_dets.clear()
        self._next_plan = -math.inf
        if self._direct_icpt_on:
            self.direct_icpt.start(t_now)
            for n_ in self.direct_icpt.pop_notes():
                self._note(n_)
        self.step(t_now, drone)
        msg = f"Go t={t_now:.2f}: " + ("closed loop (EKF keeps tracking)" if self.cfg.closed_loop
                                        else "open loop on the frozen 60 s prediction")
        self._note(msg)
        return msg

    def _plan_params(self, t_now: float) -> PlannerParams:
        """Full kinematics during initial approach; gentler horizontal accel/jerk caps after arrival."""
        c = self.cfg
        base = self._effective_prm(self.prm)
        if not self.arrived or c.follow_a_max_mps2 <= 0:
            return base
        return replace(base, a_max_mps2=min(base.a_max_mps2, c.follow_a_max_mps2),
                       j_max_mps3=min(base.j_max_mps3, c.follow_j_max_mps3) if c.follow_j_max_mps3 > 0 else base.j_max_mps3)

    def _start_state(self, drone: DroneState) -> DroneState:
        """Initial state for replanning: active plan reference when tracking within tolerance, else measured state."""
        if self.plan is None or self.phase == PHASE_TRACKING:
            return drone
        t = drone.t_s
        if not (self.plan.t_s[0] <= t <= self.plan.t_s[-1]):
            return drone
        p, v, yaw = self.plan.at(t)
        if np.linalg.norm(p - drone.p_enu) <= self.cfg.replan_ref_tol_m and \
                np.linalg.norm(v - drone.v_enu) <= self.cfg.replan_ref_tol_mps:
            return DroneState(t_s=t, p_enu=p, v_enu=v, yaw_rad=yaw, a_enu=self.plan.acc_at(t))
        return drone

    def step(self, t_now: float, drone: DroneState) -> bool:
        """Periodic tick (>= 10 Hz). Updates predictions and (after Go) plans on schedule. Returns True on new plan."""
        self._predict(t_now)
        if self.phase == PHASE_TRACKING:
            self._preview(t_now, drone)
            return False
        if self.phase == PHASE_HOVER:
            return False
        if self.cfg.closed_loop:
            if self.pred is None:
                return False
            target = (self.pred, self.estimate(t_now))
        else:
            target = self.frozen.at(t_now)
            if target is not None and self.visual.t_bias is not None and not self._direct_icpt_on:   # frozen target + visual bias & drift
                pr, c0 = target
                B = np.array([self.visual.bias_at(float(t)) for t in pr.t_s])
                V = np.array([self.visual.rate_at(float(t)) for t in pr.t_s])
                target = (replace(pr, p_enu=pr.p_enu + B, v_enu=pr.v_enu + V),
                          replace(c0, p_enu=c0.p_enu + self.visual.bias_at(t_now), v_enu=c0.v_enu + self.visual.rate_at(t_now)))
            if target is None:                         # only reachable when FrozenTarget.extend = False
                self.phase = PHASE_HOVER
                self.plan = brake_plan(drone, self.prm)
                self.plan_version += 1
                self._note(f"t={t_now:.2f}: prediction exhausted -> brake + hover")
                return True
            if not self._past_table_noted and self.frozen.past_table(t_now):
                self._past_table_noted = True
                self._note(f"t={t_now:.2f}: frozen 60 s prediction used up -> keep following by camera "
                           f"(constant-velocity extrapolation + bbox correction, {self.visual.n_updates} bbox updates so far)")
        if self._direct_icpt_on:
            if self.direct_icpt.ingest_detections(t_now, drone, target[0], target[1], self.prm, self.behavior.states):
                self.lock.reset()
                self._next_plan = -math.inf
            for n_ in self.direct_icpt.pop_notes():
                self._note(n_)
            if t_now < self._next_plan:
                return False
            di_p = self.direct_icpt.plan_period_s
            self._next_plan = t_now + (self.cfg.plan_period_s if di_p is None else di_p)
            locking = self.cfg.lock_approach and not self.cfg.closed_loop and self.direct_icpt.uses_socp_lock
            if locking:
                n_ab = self.lock.n_aborts
                if self.lock.hold(self.plan, drone):
                    return False
                if self.lock.n_aborts != n_ab:
                    self._note(self.lock.last_abort)
            socp_fn = lambda st_d, p_: self.planner.plan(st_d, target[0], target[1], p_)  # noqa: E731
            try:
                new_plan, switched = self.direct_icpt.plan(
                    t_now, drone, self._start_state(drone), target[0], target[1], self.prm,
                    self.behavior.states, self.plan, socp_fn
                )
                for n_ in self.direct_icpt.pop_notes():
                    self._note(n_)
                if switched:
                    self.lock.reset()
                    di_p = self.direct_icpt.plan_period_s
                    self._next_plan = t_now + (self.cfg.plan_period_s if di_p is None else di_p)
                if self.direct_icpt.handed_off:
                    self.lock.reset()
                    self.arrival.reset()
                    self._next_plan = -math.inf
                else:
                    self.plan = new_plan
                    self.plan_error = ""
                    self.count.n_plans += 1
                    self.plan_version += 1
                    locking_after = self.cfg.lock_approach and not self.cfg.closed_loop and self.direct_icpt.uses_socp_lock
                    if locking_after and self.lock.offer(self.plan, t_now):
                        self._note(f"t={t_now:.2f}: direct approach locked until t={self.lock.t_until_s:.2f} "
                                   f"(T_c {self.lock.t_until_s - t_now:.1f} s)")
                    return True
            except Exception as e:
                self.plan_error = f"{type(e).__name__}: {e}"
                self.count.n_plan_errors += 1
                return False

        self._check_arrival(t_now, drone)
        if not (self.behavior.visual_follow_running or self._seamless_intercept or self.behavior.last_phase_running):
            self._zoom_step(t_now, drone)
        if t_now < self._next_plan:
            return False
        bp = self.behavior.plan_period_s                 # active behavior custom period (e.g. ~20 Hz for LAST_PHASE)
        self._next_plan = t_now + (self.cfg.plan_period_s if bp is None else bp)
        # Lock only during initial approach (until ARRIVED); in the follow phase the planner must
        # respond to visual correction and Zoom via receding-horizon replanning.
        locking = self.cfg.lock_approach and not self.cfg.closed_loop and not self.arrived
        if locking:
            n_ab = self.lock.n_aborts
            if self.lock.hold(self.plan, drone):
                return False                         # locked approach trajectory held without replanning
            if self.lock.n_aborts != n_ab:
                self._note(self.lock.last_abort)
        follow = lambda: self.planner.plan(self._start_state(drone), target[0], target[1], self._plan_params(t_now))  # noqa: E731
        try:
            if self.behavior.active is not None:      # post-breakpoint behavior (falls back to follow if unimplemented)
                # LAST_PHASE uses full drone kinematics (self.prm) without follow_a_max/j_max clipping
                prm_b = self._effective_prm(self.prm) if self.behavior.last_phase_running else self._plan_params(t_now)
                ctx = self.behavior.context(t_now, self._start_state(drone), target[0], target[1], prm_b, self.plan,
                                            zoom_frac=self.zoom.target)
                if self.behavior.check_done(ctx):
                    for n_ in self.behavior.pop_notes():
                        self._note(n_)
                    self.phase = PHASE_HOVER
                    self.plan = brake_plan(drone, self.prm)
                    self.plan_version += 1
                    self._note(f"t={t_now:.2f}: LAST_PHASE done -> brake + hover")
                    return True
                self.plan = self.behavior.plan(ctx, follow)
                for n_ in self.behavior.pop_notes():
                    self._note(n_)
            else:
                self.plan = follow()
            self.plan_error = ""
            self.count.n_plans += 1
        except Exception as e:                       # keep previous plan alive on planner error
            self.plan_error = f"{type(e).__name__}: {e}"
            self.count.n_plan_errors += 1
            return False
        self.plan_version += 1
        if locking and self.lock.offer(self.plan, t_now):
            self._note(f"t={t_now:.2f}: approach locked until rendezvous t={self.lock.t_until_s:.2f} "
                       f"(T_c {self.lock.t_until_s - t_now:.1f} s)")
        return True

    # ------------------------------------------------------------------ arrival (end of approach)
    @property
    def arrived(self) -> bool:
        return self.arrival.arrived

    @property
    def t_arrive_s(self) -> Optional[float]:
        """Seconds elapsed from Go to ARRIVED; None while still approaching."""
        return None if self.arrival.t_s is None or self.t_go is None else self.arrival.t_s - self.t_go

    def arrival_errors(self, t_now: float, drone: DroneState):
        """Return (|p - follow_point|, |v - v*|) from measured drone state, where v* = achievable_velocity(v_target)."""
        f = self.follow_point(t_now)
        if f is None:
            return math.nan, math.nan
        from .planner import achievable_velocity
        v_star = achievable_velocity(np.asarray(f[1], float), self.prm)
        return float(np.linalg.norm(drone.p_enu - f[0])), float(np.linalg.norm(drone.v_enu - v_star))

    def _dnb_fresh_dets(self, t_now: float, max_age_s: float = 0.40) -> List[dict]:
        return [d for d in self._dnb_pre_dets if (t_now - float(d.get("t", -math.inf))) <= max_age_s]

    def _check_arrival(self, t_now: float, drone: DroneState) -> None:
        if self.phase != PHASE_GO or self.arrived:
            return
        if self._seamless_intercept:
            d, dv = self.arrival_errors(t_now, drone)
            car = self.estimate(t_now)
            if car is None or not math.isfinite(d):
                return
            fresh = self._dnb_fresh_dets(t_now)
            tc = self.plan.info.get("t_capture_s") if self.plan is not None else None
            behind_m = self.prm.effective_approach_mode in APPROACH_BEHIND_MODES
            if not tail_chase_handoff_ready(
                drone.p_enu, drone.v_enu, car.p_enu, car.v_enu,
                d, self.prm.capture_pos_tol_m, t_now, tc, len(fresh), behind_mode=behind_m,
            ):
                return
            mode_tag = self.prm.effective_approach_mode.upper()
            self.arrival.t_s = t_now
            self.arrival.mode = "tail_chase_handoff"
            self.arrival.d_m = d
            self.arrival.dv_mps = dv
            self.lock.reset()
            self._next_plan = -math.inf
            self._note(f"t={t_now:.2f}: {mode_tag} tail-chase handoff (d_fp={d:.1f} m, {len(fresh)} fresh dets, "
                       f"{self.t_arrive_s:.2f} s after Go) -> LAST_PHASE (no-brake tail chase)")
            if self.behavior.active is None:
                self.begin_behavior(BEHAVIOR_LAST_PHASE, t_now, dnb=True)
                for d_pre in fresh:
                    self.behavior.add_detection(d_pre)
                self._dnb_pre_dets.clear()
            return
        d, dv = self.arrival_errors(t_now, drone)
        if not self.arrival.update(t_now, d, dv):
            return
        self.lock.reset()                               # follow phase: immediate receding-horizon replanning with gentle kinematics
        self._next_plan = -math.inf
        self._note(f"t={t_now:.2f}: ARRIVED at the follow point {self.t_arrive_s:.2f} s after Go ({self.arrival.mode}: "
                   f"{d:.1f} m, {dv:.1f} m/s from it) -> approach done, follow phase")
        if self._di_fallback_active and self.behavior.active is None:
            self.begin_behavior(BEHAVIOR_LAST_PHASE, t_now)
        elif self._auto_behavior is not None and self.behavior.active is None:
            self.begin_behavior(self._auto_behavior, t_now, dnb=False)

    # ------------------------------------------------------------------ post-breakpoint behavior
    def begin_behavior(self, name: str, t_now: float, dnb: bool = False) -> str:
        """Start post-breakpoint behavior `name` ("follow" | "last_phase", core/behavior.py).
        Called on Resume or immediately upon arrival when auto-pause is disabled."""
        self.behavior.select(name)
        msg = self.behavior.begin(t_now, dnb=dnb)
        self._next_plan = -math.inf
        self._note(msg)
        return msg

    def add_drone_state(self, t_s: float, p_enu, v_enu, q_xyzw) -> None:
        """Record measured drone state (message timestamp, body FLU -> ENU quaternion) for image-timestamp interpolation."""
        self.behavior.add_state(t_s, p_enu, v_enu, q_xyzw)

    @property
    def fast_replan(self) -> bool:
        """True when the active guidance mode requests immediate replanning on each detection (LAST_PHASE / Direct Intcptv_1)."""
        if self.phase != PHASE_GO:
            return False
        if self._direct_icpt_on:
            return self.direct_icpt.fast_replan
        return self.behavior.plan_period_s is not None

    def on_impact(self, t_now: float, drone: Optional[DroneState] = None) -> None:
        """Mark target neutralized upon physical impact notification."""
        if self.phase == PHASE_HOVER:
            return
        if self._direct_icpt_mode:
            self.direct_icpt.on_impact(t_now)
            for n_ in self.direct_icpt.pop_notes():
                self._note(n_)
        else:
            self._note(f"t = {t_now:.2f} s: IMPACT confirmed -> target neutralized")
        self.lock.reset()
        self.phase = PHASE_HOVER
        if drone is not None:
            self.plan = brake_plan(drone, self.prm)
            self.plan_version += 1

    # ------------------------------------------------------------------ Zoom (bbox-based standoff)
    def set_zoom(self, frac: Optional[float]) -> None:
        """Set desired bbox height fraction of image height (0-1); None disables Zoom."""
        self.zoom.set_target(frac)
        self._note(f"zoom target {'off' if self.zoom.target is None else f'{100 * self.zoom.target:.1f} %'}")

    def add_detection(self, d: dict, cam_pose: Optional[tuple] = None) -> None:
        """Ingest a detector frame (`codec.detection_from_json`). `cam_pose = (p_enu, R_body)` at
        image timestamp `d['t']` enables open-loop visual bias updates on TRACK bboxes.
        While an image-driven behavior is active, all detections (including LOST) are forwarded and
        trigger an immediate replan on the next `step()`."""
        if self._direct_icpt_on and self.phase == PHASE_GO:
            if self.direct_icpt.add_detection(d):
                self._next_plan = -math.inf
        elif self.behavior.add_detection(d):
            self._next_plan = -math.inf
        elif self._seamless_intercept and self.phase == PHASE_GO and d.get("state") == "TRACK" and d.get("bbox") is not None:
            self._dnb_pre_dets.append(d)
        if d.get("state") != "TRACK" or d.get("bbox") is None:
            return
        t, bb, W, H = float(d["t"]), d["bbox"], float(d.get("width") or 0), float(d.get("height") or 0)
        self._img_h = H
        if self.cfg.visual_correction and self._open_loop_go and not self._direct_icpt_on and cam_pose is not None and W > 0 and H > 0:
            o = self.prm
            if not self.visual.update(bb, W, H, cam_pose[0], cam_pose[1], self._frozen_raw(t).p_enu, o.fov_h_deg,
                                      o.fov_v_deg, o.cam_tilt_deg, t, mount_kw(o)):
                return                                 # rejected outlier bbox: exclude from Zoom as well
        self.zoom.add_bbox(t, bb, H, W)

    @property
    def follow_dist_m(self) -> float:
        return offset_norm(self.prm.offset_dx_m, self.prm.offset_dy_m, self.prm.offset_h_m)

    def follow_point(self, t_now: float) -> Optional[tuple]:
        """Return (follow_point, target_vel, target_pos) at t_now using the current FLU target offset."""
        car = self.estimate(t_now)
        if car is None:
            return None
        psi = car.psi_rad
        if not math.isfinite(psi):
            psi = math.atan2(car.v_enu[1], car.v_enu[0])
        c, s_ = math.cos(psi), math.sin(psi)
        o = self.prm
        fp = car.p_enu + np.array([c * o.offset_dx_m - s_ * o.offset_dy_m, s_ * o.offset_dx_m + c * o.offset_dy_m, o.offset_h_m])
        return fp, car.v_enu, car.p_enu

    def settled(self, t_now: float, drone: DroneState) -> bool:
        """True when the drone has arrived and is tracking steadily near the follow point and plan velocity."""
        if self.phase != PHASE_GO or not self.arrived:
            return False
        f = self.follow_point(t_now)
        pl = self.plan
        if f is None or pl is None or not (pl.t_s[0] <= t_now <= pl.t_s[-1]):
            return False
        # Compare velocity against the active plan reference (which tracks visually corrected target motion)
        _, v_ref, _ = pl.at(t_now)
        return bool(np.linalg.norm(f[0] - drone.p_enu) <= self.cfg.zoom_settle_m and
                    np.linalg.norm(v_ref - drone.v_enu) <= self.cfg.zoom_settle_mps)

    def _zoom_step(self, t_now: float, drone: DroneState) -> None:
        settled = self.settled(t_now, drone)
        d_old = self.follow_dist_m
        f = self.follow_point(t_now) if self.zoom.target is not None else None
        d_act = None if f is None else float(np.linalg.norm(drone.p_enu - f[2]))
        d_lo = max(self.prm.safe_dist_m, math.hypot(0.5, self.prm.offset_h_m))   # preserve altitude: d >= |h|
        use_model = self.cfg.visual_correction and self._open_loop_go
        d_new = self.zoom.update(t_now, d_old, settled, d_lo, d_act, self.visual.K_px_m if use_model else None, self._img_h)
        if d_new is None:
            return
        dx, dy, h = scale_offset_horizontal(self.prm.offset_dx_m, self.prm.offset_dy_m, self.prm.offset_h_m, d_new)
        self.prm = replace(self.prm, offset_dx_m=dx, offset_dy_m=dy, offset_h_m=h)
        self.lock.reset()                            # new follow point: trigger immediate replan
        self._next_plan = -math.inf
        self._note(f"t={t_now:.2f}: zoom bbox {100 * self.zoom.h_meas:.1f} % -> {100 * self.zoom.target:.1f} %: "
                   f"follow distance {d_old:.1f} -> {d_new:.1f} m ({self.zoom.state})")

    def _preview(self, t_now: float, drone: DroneState) -> None:
        """Periodic preview plan during tracking from the stationary drone against the latest prediction.
        Planner errors are recorded without disrupting the mission."""
        if not self.cfg.preview_plan or self.pred is None or t_now < self._next_plan:
            return
        self._next_plan = t_now + self.cfg.plan_period_s
        try:
            self.preview = self.planner.plan(drone, self.pred, self.estimate(t_now), self.prm)
            self.plan_error = ""
        except Exception as e:
            self.plan_error = f"preview: {type(e).__name__}: {e}"
            return
        self.preview_version += 1

    def status(self) -> dict:
        shown = self.plan if self.plan is not None else self.preview
        info = dict(shown.info) if shown is not None else {}
        return dict(phase=self.phase, closed_loop=self.cfg.closed_loop, tracking=self.tracker.initialized,
                    model=self.tracker.active_model, t_go=self.t_go, pred_version=self.pred_version,
                    plan_version=self.plan_version, preview_version=self.preview_version, plan_status=info.get("status"), T_c_s=info.get("T_c_s"),
                    solve_ms=info.get("solve_ms"), plan_error=self.plan_error, approach_locked=self.lock.active,
                    lock_until=self.lock.t_until_s, n_locks=self.lock.n_locks, n_lock_aborts=self.lock.n_aborts,
                    follow_dist_m=self.follow_dist_m, arrived=self.arrived, t_arrive_s=self.t_arrive_s,
                    arrive_mode=self.arrival.mode, arrive_d_m=self.arrival.d_m, arrive_dv_mps=self.arrival.dv_mps,
                    approach_mode=self.prm.effective_approach_mode,
                    behavior=self.behavior.active,
                    **(self.direct_icpt.status() if self._direct_icpt_mode else {}),
                    **self.behavior.status(),
                    **self.zoom.status(), **self.visual.status(),
                    **vars(self.count))

    def _note(self, s: str) -> None:
        self.notes.append(s)
        self.n_notes += 1
        del self.notes[:-50]
