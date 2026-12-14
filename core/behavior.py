"""core/behavior.py — post-breakpoint drone behaviors after arriving at the follow point.

Once the drone reaches the follow point (end of the approach phase), execution transitions to the
selected post-breakpoint behavior:
  * BEHAVIOR_FOLLOW     ("follow")     — camera-only follow and film (core/visual_follow.py):
    centers the bounding box and adjusts range until bbox height matches the Zoom target fraction;
    on bbox loss, holds target velocity, heading, and altitude.
  * BEHAVIOR_LAST_PHASE ("last_phase") — terminal visual proportional-navigation intercept
    (without minimum standoff distance d_min).

Auto-pause after approach only controls whether simulation pauses at the breakpoint; the behavior
starts on Resume (or immediately if auto-pause is disabled).

LastPhase interface contract:
  start(ctx)  — called once when the behavior starts (at breakpoint / Resume).
  plan(ctx)   — called each planning cycle. Returns a PlanTable (ENU) or None to fall back to
                the follow planner.
  done(ctx)   — returns True when finished, prompting the caller to brake and hover
                (core/mission.brake_plan).
  Optional attributes/methods: plan_period_s (custom planning period, e.g. 0.05 s),
  status() -> dict, pop_notes() -> list[str].

Detection and state feeds: BehaviorRunner.add_detection(d) buffers detections while an
image-driven behavior is active, and add_state(t, p, v, q) continuously records drone state
history for timestamp-accurate interpolation via ctx.states.
Pure Python; no ROS/GUI/MAVLink imports.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .planner_api import CarState, DroneState, PlannerParams, PlanTable
from .predictor import ENUPrediction

BEHAVIOR_FOLLOW = "follow"
BEHAVIOR_LAST_PHASE = "last_phase"
BEHAVIORS: Dict[str, str] = {
    BEHAVIOR_FOLLOW: "1 — Follow and film (camera: centre bbox, zoom = bbox size)",
    BEHAVIOR_LAST_PHASE: "2 — LAST_PHASE: tail chase (ram the target, image PNG; no d_min)",
}
STATE_MAX_BRACKET_S = 0.25          # max bracket interval for state interpolation: do not interpolate across larger gaps
MAX_PENDING_DETECTIONS = 200


def check_behavior(name: str) -> str:
    if name not in BEHAVIORS:
        raise ValueError(f"behavior ∈ {sorted(BEHAVIORS)}, got {name!r}")
    return name


# ---------------------------------------------------------------------------------------------------------------------
# Drone state history (for exact state interpolation at image timestamps)
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class StateSample:
    t_s: float
    p_enu: np.ndarray
    v_enu: np.ndarray
    q_xyzw: np.ndarray              # body FLU -> ENU quaternion (x, y, z, w), matching /chase/drone/state

    @property
    def R_body(self) -> np.ndarray:
        """3x3 rotation matrix whose columns are body FLU axes in ENU (matching core/visual.quat_to_R)."""
        return Rotation.from_quat(self.q_xyzw).as_matrix()

    @property
    def yaw_rad(self) -> float:
        R = self.R_body
        return math.atan2(R[1, 0], R[0, 0])


STALE_POS_MIN_V_MPS = 0.3     # StateHistory: identical repeated position above this speed indicates a stale fix -> extrapolate
STALE_POS_MAX_S = 2.0         # ... up to this many seconds after the previous sample


class StateHistory:
    """Strictly time-ordered (t, p, v, q) samples. at(t) linearly interpolates p, v and slerps
    attitude between two bracketing samples separated by <= max_bracket_s without extrapolation;
    exact timestamp matches return the sample directly."""

    def __init__(self, maxlen: int = 200, max_bracket_s: float = STATE_MAX_BRACKET_S) -> None:
        self._buf: Deque[StateSample] = deque(maxlen=maxlen)
        self.max_bracket_s = float(max_bracket_s)
        self._p_raw: Optional[np.ndarray] = None   # raw measured (non-extrapolated) position of the latest sample

    def __len__(self) -> int:
        return len(self._buf)

    def add(self, t_s: float, p_enu, v_enu, q_xyzw) -> bool:
        t = float(t_s)
        q = np.asarray(q_xyzw, float)
        p, v = np.asarray(p_enu, float).copy(), np.asarray(v_enu, float).copy()
        if not (math.isfinite(t) and np.all(np.isfinite(p)) and np.all(np.isfinite(v)) and np.all(np.isfinite(q))
                and np.linalg.norm(q) > 1e-9):
            return False
        if self._buf and t <= self._buf[-1].t_s:
            return False                           # non-increasing timestamp (duplicate or out-of-order): drop
        if self._buf:
            pr = self._buf[-1]
            dt = t - pr.t_s
            if self._p_raw is not None and np.array_equal(p, self._p_raw) and 0.5 * float(np.linalg.norm(v + pr.v_enu)) > STALE_POS_MIN_V_MPS \
                    and dt <= STALE_POS_MAX_S:
                # Identical position while moving: stale position fix re-published with a new timestamp -> extrapolate via velocity
                self._p_raw = p.copy()
                p = pr.p_enu + 0.5 * (v + pr.v_enu) * dt
            else:
                self._p_raw = p.copy()
        else:
            self._p_raw = p.copy()
        self._buf.append(StateSample(t, p, v, q / np.linalg.norm(q)))
        return True

    def latest(self) -> Optional[StateSample]:
        return self._buf[-1] if self._buf else None

    def at(self, t_s: float) -> Optional[StateSample]:
        t = float(t_s)
        buf = self._buf
        if not buf or t < buf[0].t_s or t > buf[-1].t_s:
            return None
        for k in range(len(buf) - 1, -1, -1):      # queries are typically near the tail: scan backwards
            s1 = buf[k]
            if s1.t_s == t:
                return s1
            if k == 0:
                return None
            s0 = buf[k - 1]
            if s0.t_s <= t < s1.t_s:
                if s1.t_s - s0.t_s > self.max_bracket_s:
                    return None
                a = (t - s0.t_s) / (s1.t_s - s0.t_s)
                rot = Slerp([0.0, 1.0], Rotation.from_quat([s0.q_xyzw, s1.q_xyzw]))([a])[0]
                return StateSample(t, s0.p_enu + a * (s1.p_enu - s0.p_enu), s0.v_enu + a * (s1.v_enu - s0.v_enu),
                                   rot.as_quat())
        return None


def R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(np.asarray(R, float)).as_quat()


@dataclass(frozen=True)
class BehaviorContext:
    """Inputs required by post-breakpoint behaviors (ENU around Origin, synchronized simulation/ISAC clock)."""
    t_now_s: float
    t_breakpoint_s: float               # behavior start timestamp (breakpoint / Resume)
    drone: DroneState                   # measured drone state (or plan reference when tracking closely)
    target_pred: Optional[ENUPrediction]  # active target prediction table (frozen in open-loop; includes sigma)
    target_now: Optional[CarState]      # target state at t_now (predicted / estimated)
    prm: PlannerParams                  # active planner parameters (kinematic limits, offset, camera, etc.)
    follow_plan: Optional[PlanTable]    # latest follow plan — for reference or fallback
    detections: Tuple[dict, ...] = ()   # new detections since the previous context() call (t = image timestamp)
    states: Optional[StateHistory] = None   # measured drone state history (for interpolation at image timestamps)
    zoom_frac: Optional[float] = None   # Zoom target: desired bbox height / image height (None = unset)


class LastPhase:
    """Interface for post-breakpoint behaviors (no-op base: plan() -> None falls back to follow planner; done() -> False)."""

    implemented = False

    def start(self, ctx: BehaviorContext) -> None:
        pass

    def plan(self, ctx: BehaviorContext) -> Optional[PlanTable]:
        return None

    def done(self, ctx: BehaviorContext) -> bool:
        return False


def make_visual_follow() -> LastPhase:
    from .visual_follow import VisualFollow
    return VisualFollow()


def make_last_phase() -> LastPhase:
    """Default LAST_PHASE behavior: closed-loop visual proportional-navigation terminal intercept."""
    from user_behaviors.pn_interceptv3 import PNIntercept
    return PNIntercept()


def make_last_phase_dnb() -> LastPhase:
    """Stability- and range-aware non-braking PNIntercept for DnB (Direct and Break) seamless collision."""
    from user_behaviors.pn_interceptv3 import PNIntercept, PNInterceptConfig
    return PNIntercept(PNInterceptConfig(
        no_axial_brake=True,
        v_c_max=140.0,
        v_max=120.0,
        a_max=18.0,
        vz_max=14.0,
        az_max=12.0,
        close_lock_range_m=3.5,
        blind_range_m=6.5,
        lock_coast_min_s=0.25,
        lock_coast_max_s=1.00,
    ))


class BehaviorRunner:
    """Post-breakpoint behavior state shared between the GUI (gui/session.py) and chase_node (core/pipeline.py).
    `selected` may be changed any time before start; `active` is the running behavior (None before
    the breakpoint or while paused at the breakpoint)."""

    def __init__(self, selected: str = BEHAVIOR_FOLLOW,
                 last_phase_factory: Callable[[], LastPhase] = make_last_phase,
                 follow_factory: Optional[Callable[[], LastPhase]] = make_visual_follow) -> None:
        self.selected = check_behavior(selected)
        self.active: Optional[str] = None
        self.t_start_s: Optional[float] = None
        self._factory = last_phase_factory
        self._follow_factory = follow_factory        # None = fallback to SOCP follow on frozen prediction + visual bias
        self.last_phase: Optional[LastPhase] = None  # active behavior instance with dedicated implementation (LAST_PHASE or VisualFollow)
        self.finished = False
        self._lp_started = False
        self.states = StateHistory()
        self._pending: List[dict] = []

    def select(self, name: str) -> None:
        self.selected = check_behavior(name)

    def reset(self) -> None:
        self.active, self.t_start_s, self.last_phase = None, None, None
        self.finished = self._lp_started = False
        self._pending.clear()
        self.states = StateHistory()                 # clear history on reset/replay so earlier higher timestamps do not block new samples

    @property
    def last_phase_running(self) -> bool:
        return self.active == BEHAVIOR_LAST_PHASE and self.last_phase is not None and not self.finished

    @property
    def visual_follow_running(self) -> bool:
        return self.active == BEHAVIOR_FOLLOW and self.last_phase is not None and not self.finished

    @property
    def impl_running(self) -> bool:
        """True when the active behavior has its own image-driven implementation (accepts detections, custom period)."""
        return self.last_phase is not None and not self.finished and self.active is not None

    def begin(self, t_now_s: float, dnb: bool = False) -> str:
        """Start the selected behavior (called at breakpoint if not auto-paused, or on Resume). Returns a status note."""
        self.active, self.t_start_s, self.finished, self._lp_started = self.selected, float(t_now_s), False, False
        self._pending.clear()
        if self.active == BEHAVIOR_LAST_PHASE:
            factory = make_last_phase_dnb if (dnb and self._factory is make_last_phase) else self._factory
            self.last_phase = factory()
            return f"t = {t_now_s:.2f} s: behaviour after approach = LAST_PHASE" + (
                " (DnB no-brake)" if dnb else "") + (
                "" if self.last_phase.implemented else " (not implemented yet -> following)")
        self.last_phase = self._follow_factory() if self._follow_factory is not None else None
        return f"t = {t_now_s:.2f} s: behaviour after approach = follow and film" + (
            " (camera only)" if self.last_phase is not None else "")

    # ---- inputs
    def add_state(self, t_s: float, p_enu, v_enu, q_xyzw) -> bool:
        return self.states.add(t_s, p_enu, v_enu, q_xyzw)

    def add_detection(self, d: dict) -> bool:
        """Buffer a detection for the active image-driven behavior (LAST_PHASE / VisualFollow).
        Returns True if accepted (signaling the caller to replan promptly), False otherwise."""
        if not self.impl_running:
            return False
        self._pending.append(d)
        del self._pending[:-MAX_PENDING_DETECTIONS]
        return True

    @property
    def plan_period_s(self) -> Optional[float]:
        """Custom planning period of the active behavior (None = use the caller's period)."""
        if not self.impl_running:
            return None
        p = getattr(self.last_phase, "plan_period_s", None)
        return None if p is None else float(p)

    def context(self, t_now_s: float, drone: DroneState, target_pred, target_now, prm: PlannerParams,
                follow_plan: Optional[PlanTable], zoom_frac: Optional[float] = None) -> BehaviorContext:
        dets = tuple(sorted(self._pending, key=lambda d: float(d.get("t", -math.inf))))
        self._pending.clear()
        return BehaviorContext(t_now_s=float(t_now_s), t_breakpoint_s=float(self.t_start_s if self.t_start_s is not None
                                                                              else t_now_s),
                               drone=drone, target_pred=target_pred, target_now=target_now, prm=prm, follow_plan=follow_plan,
                               detections=dets, states=self.states, zoom_frac=zoom_frac)

    def plan(self, ctx: BehaviorContext, follow: Callable[[], Optional[PlanTable]]) -> Optional[PlanTable]:
        """Compute the plan for this cycle via the active behavior, falling back to follow() if inactive or returning None."""
        if self.active is None or self.last_phase is None:
            return follow()
        lp = self.last_phase
        if not self._lp_started:
            lp.start(ctx)
            self._lp_started = True
        out = lp.plan(ctx)
        if out is None:
            return follow()
        return out

    def check_done(self, ctx: BehaviorContext) -> bool:
        if self.active is not None and self.last_phase is not None and not self.finished:
            if not self._lp_started:
                self.last_phase.start(ctx)
                self._lp_started = True
            self.finished = bool(self.last_phase.done(ctx))
        return self.finished

    # ---- diagnostics
    def status(self) -> dict:
        lp = self.last_phase
        if self.active is None or lp is None or not hasattr(lp, "status"):
            return {}
        pre = "lp_" if self.active == BEHAVIOR_LAST_PHASE else "vf_"
        return {f"{pre}{k}": v for k, v in lp.status().items()}

    def pop_notes(self) -> List[str]:
        lp = self.last_phase
        return list(lp.pop_notes()) if lp is not None and hasattr(lp, "pop_notes") else []
