"""gui/session.py — headless simulation session coordinator (no Qt dependency; testable and reusable).

Each `advance(dt)` step (sim time) follows the mission phases (core/mission.py):
  tracking : source.poll -> tracker.update (EKF) -> [at predict_rate] predictor.predict_enu ->
             [at plan_rate] planner.plan (preview only; drone waits at start position)
  go       : (after "Let's go") drone follows the plan, replanning at plan_rate.
             settings.closed_loop = True: EKF keeps updating and planner tracks the latest prediction.
             closed_loop = False (default): EKF freezes; planner follows the frozen 60 s prediction table.
             Past the 60 s frozen table (open-loop), FrozenTarget continues with constant-velocity extrapolation.
  hover    : entered when LAST_PHASE completes (or if FrozenTarget.extend = False)
All estimation, prediction, and planning math lives in core/; Session wires components, retains plot history,
and computes display error metrics (ADE at 5/10/30/60 s).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from core.ekf import Tracker, TrackerConfig
from core.geo import GeoFrame, Origin
from core.io_schema import Measurement, PredictionTable
from core.mission import (PHASE_GO, PHASE_HOVER, PHASE_TRACKING, ApproachLock, ArrivalDetector, FrozenTarget, brake_plan,
                          tail_chase_handoff_ready)
from core.planner_api import CarState, DroneState, PlanTable, Planner
from core.planner_stub import StraightLineStubPlanner


def make_default_planner() -> Planner:
    """Use the min-jerk SOCP planner if cvxpy is available; fall back to the straight-line stub otherwise."""
    try:
        from core.planner import SocpPlanner
        return SocpPlanner()
    except ImportError:
        return StraightLineStubPlanner()

from core.predictor import ENUPrediction, TrajectoryPredictor, write_csv
from sim.dataset import load_dataset
from sim.link import run_link
from sim.link_config import LinkConfig
from sim.replay import arrival_time, load_measurements_csv, load_truth_csv
from sim.scenario import Scenario, extend_scenario, simulate

try:                                              # Check true-target FOV and compute follow reference (requires cvxpy)
    from core.planner import achievable_velocity, body_axes, camera_margins, drag_accel, follow_reference
except ImportError:                               # pragma: no cover
    achievable_velocity = body_axes = camera_margins = drag_accel = follow_reference = None
from sim.vehicle import TruthTrajectory

from core.behavior import BEHAVIOR_LAST_PHASE, BehaviorRunner, R_to_quat_xyzw, check_behavior, make_last_phase
from core.direct_intercept import DirectInterceptConfig, DirectInterceptV1, segment_cpa
from core.planner_api import (APPROACH_BEHIND, APPROACH_BEHIND_MODES, APPROACH_DIRECT, APPROACH_DIRECT_INTCPTV_1,
                              APPROACH_DNB, APPROACH_SEAMLESS_INTERCEPT_MODES, auto_behavior_for_approach)
from sim.ideal_bbox import ideal_detection
from .params import GuiSettings, apply_auto_cam, apply_cam_focal, get_path, planner_preset, set_path
from .radar_tracks import RADAR_IMPACT_TIMEOUT_S
from .snapshot import ERR_HORIZONS_S, FrameSnapshot, MISSION_CONFIRM_DELAY_S, MeasEvent, estimate_throttle_pct, infer_target_category
from .sources import BufferedSource, MeasurementSource, UdpJsonSource

TRUTH_DISPLAY_DT_S = 0.1          # Downsample 50 Hz truth to 10 Hz for plotting (error metrics still use full truth)
FF_PERIOD_S = 1.0                 # During seek (fast-forward), predict/plan once per second
ORIGIN_WARN_M = 20_000.0
LP_FRAME_DT_S = 0.05              # LAST_PHASE: 20 Hz frame step using ideal bounding boxes (sim/ideal_bbox.py)
LP_IDEAL_TARGET_SIZE_M = 0.6      # Ideal bbox assumes an Iris-sized target (matching library HOLD threshold 0.020)
DIRECT_HIT_RADIUS_M = 0.65        # combined physical collision radius (0.6 m target + 0.5 m interceptor) for ideal GUI sim


class Session:
    def __init__(self, root: Path, settings: Optional[GuiSettings] = None, frame: Optional[GeoFrame] = None,
                 planner: Optional[Planner] = None) -> None:
        self.root = Path(root)
        self.frame = frame or GeoFrame.from_json(self.root / "configs" / "origin.json")
        self.settings = apply_auto_cam(settings or GuiSettings.default(self.root))
        self.planner: Planner = planner or make_default_planner()
        self.link_cfg_path = self.root / "configs" / "link_long_range.yaml"     # High-power ISAC link, detection up to 3000 m
        self.source: Optional[MeasurementSource] = None
        self.truth: Optional[TruthTrajectory] = None
        self._truth_disp: Optional[np.ndarray] = None       # (n, 4) [t, E, N, U]
        self.messages: List[str] = []
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._ff = False
        self._go_at: Optional[float] = None               # Timestamp of "Let's go" (preserved across seek replays)
        self.base_enu, self.base_name = np.zeros(3), "BS (ENU origin)"             # Reference Base for dashboard
        self.display_horizon_s = 10.0                     # Draw prediction and drone plan up to t_ref + horizon
        self._reload = None                               # Callback to reload current source on Origin/target change
        self._scenario: Optional[Tuple[Path, Optional[int]]] = None
        self._reset_runtime()

    # ================================================================== initialization / reset
    def _make_filters(self) -> None:
        self.tracker = Tracker(self.settings.tracker, clock=None)
        self.predictor = TrajectoryPredictor(bias_sigma_pos_m=self.settings.bias_sigma_pos_m,
                                             bias_sigma_vel_mps=self.settings.bias_sigma_vel_mps,
                                             v_max_mps=self.settings.target.v_max_mps or None)

    def _reset_runtime(self) -> None:
        self._make_filters()
        span = self.source.time_span() if self.source else None
        t_first = span[0] if span else 0.0
        if self.truth is not None:
            t_first = min(t_first, self.truth.t0_s) if span else self.truth.t0_s
        self.t0 = float(t_first)
        if self.truth is not None:
            self.t1: Optional[float] = max(float(self.truth.t1_s), span[1] if span else -math.inf)
        else:
            self.t1 = float(span[1]) if span else None
        live = self.source is not None and self.source.open_ended
        if self.settings.sim_duration_s > 0 and not live:  # Fixed simulation horizon (live sources are open-ended)
            self.t1 = self.t0 + self.settings.sim_duration_s
        self.t_now = self.t0
        self.finished = False
        self.arrived = False                              # Stopped at follow point (when settings.stop_at_arrival is True)
        self._arrival_released = False                    # Set by resume_after_arrival() so arrival pause triggers once per flight
        self.behavior = BehaviorRunner(self.settings.after_approach,  # Post-breakpoint behavior (core/behavior.py)
                                       getattr(self, "last_phase_factory", make_last_phase))
        self.direct_icpt = DirectInterceptV1(DirectInterceptConfig(cam_offset_body_m=(0.0, 0.0, 0.0)))
        self._dnb_pre_dets: Deque[dict] = deque(maxlen=12)
        self._hover_at = math.nan                         # Time of entering hover phase (for phase timeline)
        self.events: Deque[MeasEvent] = deque(maxlen=400)
        self._xy_meas: Deque[Tuple[float, float, float]] = deque(maxlen=400)       # E, N, U (U = NaN if altitude missing)
        self._xy_gated: Deque[Tuple[float, float, float]] = deque(maxlen=200)
        self._track: Deque[Tuple[float, float, float, float]] = deque(maxlen=20000)     # t, E, N, U
        self._drone_hist: Deque[Tuple[float, float, float]] = deque(maxlen=20000)
        self.n_meas = self.n_gated = self.n_oosm = self.n_partial = 0
        self.log_version = 0
        self.last_status = ""
        self.pred: Optional[ENUPrediction] = None
        self.table: Optional[PredictionTable] = None
        self.pred_version = 0
        self.plan: Optional[PlanTable] = None
        self.plan_version = 0
        self.plan_error = ""
        self._next_pred_t = self._next_plan_t = -math.inf
        self.phase = PHASE_TRACKING
        self.frozen: Optional[FrozenTarget] = None
        self._past_table_noted = False
        self.lock = ApproachLock()                         # Locked approach trajectory (open-loop, settings.lock_approach)
        self.n_ignored = 0                                 # Measurements ignored after Let's go in open-loop
        self.meas_pos = np.full(3, np.nan)                 # Latest raw ISAC measurement (ENU) for dashboard
        self.meas_vel = np.full(3, np.nan)
        self._radar_pos: Optional[np.ndarray] = None       # latest live ISAC radar scan (independent of EKF freeze)
        self._radar_vel: Optional[np.ndarray] = None
        self._radar_t_s: float = math.nan
        self._radar_pts: Deque[Tuple[float, float, float]] = deque(maxlen=4000)
        self._target_impacted: bool = False
        self._t_impact: float = math.nan
        self._t_target_lost: float = math.nan
        self._mission_accomplished: bool = False
        self._t_accomplished: float = math.nan
        self._crash_state: Optional[dict] = None
        self.d_true_now = self.d_true_min = math.nan       # Distance from drone to true target (when truth is available)
        self.in_fov_now: Optional[bool] = None
        # Arrival at follow point (target + dx/dy/h offset): predicted target (aimed) and true target (evaluation)
        self.t_arrive_pred = self.t_arrive_true = math.nan          # Seconds since Let's go (NaN = not yet arrived)
        self._arrival: Optional[ArrivalDetector] = None              # Shared ARRIVED detector with chase_node (created on Let's go)
        self.d_follow_pred = self.d_follow_true = math.nan          # Current distance to follow point [m]
        self._fov_time = self._go_time = 0.0
        self._err_pairs: Optional[np.ndarray] = None
        self._err_by_h: Dict[float, float] = {}
        self._err_up_by_h: Dict[float, float] = {}
        d = self.settings.drone
        self.drone = DroneState(t_s=self.t0, p_enu=np.array([d.e_m, d.n_m, d.u_m]), v_enu=np.zeros(3), yaw_rad=0.0)
        self._drone_hist.append((d.e_m, d.n_m, d.u_m))
        self.draw_serial = 0
        if self.source is not None:
            self.source.reset()

    def reset(self) -> None:
        """Reset to t0, clearing filter/plan/drone state and canceling Let's go while keeping source and settings."""
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._go_at = None
        self._reset_runtime()

    # ================================================================== source loading
    def _set_source(self, src: MeasurementSource, truth: Optional[TruthTrajectory]) -> None:
        if self.source is not None and self.source is not src:
            self.source.close()
        self.source, self.truth = src, truth
        self._go_at = None
        self._truth_disp = None
        self.base_enu, self.base_name = np.zeros(3), "BS (ENU origin)"             # Origin = ISAC station base
        if truth is not None:
            k = max(int(round(TRUTH_DISPLAY_DT_S / truth.dt_s)), 1)
            idx = np.unique(np.append(np.arange(0, len(truth), k), len(truth) - 1))
            self._truth_disp = np.column_stack([truth.t_s[idx], truth.pE_m[idx], truth.pN_m[idx], truth.pU_m[idx]])
        self._reset_runtime()

    def list_scenarios(self) -> Dict[str, Path]:
        out: Dict[str, Path] = {}
        for d in ("scenarios", "scenarios_long", "scenarios_air"):
            for p in sorted((self.root / "configs" / d).glob("*.yaml")):
                out[p.stem] = p
        return out

    @staticmethod
    def design_speed(scn: Scenario) -> float:
        """Return the maximum design speed across scenario segments and start pose, capped by vehicle max_speed_mps."""
        sp = [float(g.speed_mps) for g in scn.segments if getattr(g, "speed_mps", None)]
        if scn.start_speed_mps is not None:
            sp.append(float(scn.start_speed_mps))
        cap = float((scn.vehicle or {}).get("max_speed_mps", math.inf))
        return min(max(sp), cap) if sp else min(cap, 45.0)

    @staticmethod
    def _extend(scn: Scenario, truth, need_s: float) -> Scenario:
        """Extend the scenario by need_s seconds via sim.scenario.extend_scenario."""
        return extend_scenario(scn, truth, need_s)

    def set_duration(self, duration_s: float) -> str:
        """Set timeline end = t0 + duration_s (0 = source length); regenerates simulated scenarios if needed."""
        if duration_s < 0:
            raise ValueError("duration_s must be >= 0")
        self.settings = replace(self.settings, sim_duration_s=float(duration_s))
        if self._scenario is not None:
            path, seed = self._scenario
            return self.load_scenario(path, seed, keep_speed=True)
        go = self._go_at
        self._reset_runtime()
        self._go_at = go
        return "end time " + ("from the source" if duration_s == 0 else f"= t0 + {duration_s:.0f} s")

    def load_scenario(self, path: Path, seed: Optional[int] = None, keep_speed: bool = False) -> str:
        """Load a scenario. Target max speed defaults to settings.target.v_max_mps unless speed_from_scenario is enabled."""
        raw = Scenario.from_file(path)
        if not keep_speed and self.settings.target.speed_from_scenario:
            self.settings = apply_auto_cam(replace(self.settings, target=replace(self.settings.target, v_max_mps=self.design_speed(raw))))
            self._make_filters()
        scn = self._apply_target(raw)
        if seed:                                 # GUI seed also seeds speed_random; 0/None uses the YAML seed
            scn = replace(scn, seed=int(seed))   # Matches ros2_nodes/scenario_node so Gazebo produces identical truth
        truth = simulate(scn)
        dur = self.settings.sim_duration_s
        if dur > 0 and truth.t1_s - truth.t0_s < dur:
            scn = self._extend(scn, truth, dur - (truth.t1_s - truth.t0_s))
            truth = simulate(scn)
        res = run_link(truth, LinkConfig.from_file(self.link_cfg_path), self.frame, scn.seed if seed is None else seed)
        src = BufferedSource(res.measurements, name=f"sim:{scn.name} (seed {res.seed})", clock=truth.clock)
        self._set_source(src, truth)
        st = LinkConfig.from_file(self.link_cfg_path).station
        self.base_enu, self.base_name = np.array([st.e_m, st.n_m, st.up_m], float), "base station (BS)"
        self._scenario = (Path(path), seed)
        self._reload = lambda: self.load_scenario(path, seed, keep_speed=True)
        st = res.stats()
        return f"{scn.name}: {st['n_delivered']}/{st['n_epochs']} messages delivered, {st['n_out_of_sequence']} out-of-sequence"

    def load_dataset(self, meta_path: Path) -> str:
        meta_path = Path(meta_path)
        import json
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        msg = ""
        o = meta.get("origin")
        if o:
            new = Origin(float(o["lat_deg"]), float(o["lon_deg"]), float(o.get("alt_m", 0.0)),
                         str(o.get("alt_datum", meta.get("alt_datum", "AMSL"))))
            cur = self.frame.origin
            if (new.lat_deg, new.lon_deg, new.alt_m) != (cur.lat_deg, cur.lon_deg, cur.alt_m):
                self.frame = GeoFrame(new)
                msg = "Origin changed to match the dataset (truth ENU is only valid for its own Origin). "
        ds = load_dataset(meta_path, frame=self.frame)
        self._set_source(BufferedSource(list(ds.stream), name=f"dataset:{ds.name}", clock=ds.truth.clock), ds.truth)
        self._scenario, self._reload = None, None          # Dataset is bound to its own Origin; do not reload on Origin changes
        return msg + f"dataset {ds.name}: {len(ds.stream)} messages"

    def load_meas_csv(self, path: Path, truth_csv: Optional[Path] = None) -> str:
        ms = list(load_measurements_csv(path, self.frame))
        truth = load_truth_csv(truth_csv) if truth_csv else None
        self._set_source(BufferedSource(ms, name=f"csv:{Path(path).stem}", clock=ms[0].clock if ms else "SIM"), truth)
        self._scenario = None
        self._reload = lambda: self.load_meas_csv(path, truth_csv)
        return f"{Path(path).name}: {len(ms)} messages" + (" + truth" if truth else " (no truth)")

    def load_truth_csv_only(self, path: Path) -> str:
        """Attach a ground-truth CSV to the active source for comparison."""
        truth = load_truth_csv(path)
        src = self.source or BufferedSource(name="(no data yet)")
        self._set_source(src, truth)
        return f"truth {Path(path).name}: {len(truth)} samples"

    def use_manual(self, clock: str = "SIM") -> None:
        self._set_source(BufferedSource(name="Manual", clock=clock, open_ended=True), None)
        self._scenario, self._reload = None, None

    def use_udp(self, host: str, port: int, clock: str = "SIM") -> str:
        src = UdpJsonSource(host, port, clock=clock)
        self._set_source(src, None)
        self._scenario, self._reload = None, None
        return f"listening on UDP {host}:{src.port}"

    @property
    def is_manual(self) -> bool:
        return isinstance(self.source, BufferedSource) and self.source.name == "Manual"

    def check_origin(self, n: int = 20) -> float:
        """Return max horizontal distance [m] from Origin across the first `n` measurements (datum mismatch warning)."""
        if not isinstance(self.source, BufferedSource) or not len(self.source):
            return 0.0
        d = 0.0
        for m in self.source._m[:n]:
            if m.has_pos_h:
                e, nn, _ = self.frame.geodetic_to_enu(m.lat_deg, m.lon_deg, self.frame.origin.alt_m)
                d = max(d, float(math.hypot(e, nn)))
        return d

    def recenter_origin_on_first_measurement(self) -> None:
        """Recenter Origin to the first measurement (only valid when no ENU truth is tied to the previous Origin)."""
        for m in self.source._m:
            if m.has_pos_h:
                a = m.alt_amsl_m if m.has_alt else self.frame.origin.alt_m
                self.frame = GeoFrame(Origin(m.lat_deg, m.lon_deg, a, self.frame.origin.alt_datum))
                self._reset_runtime()
                return

    def push_manual(self, m: Measurement) -> None:
        assert isinstance(self.source, BufferedSource)
        self.source.push(m)
        self.advance(0.0)

    # ================================================================== settings: Origin, target, drone (GPS)
    def _apply_target(self, scn: Scenario) -> Scenario:
        """Override simulated target start pose (GPS -> ENU) and max speed from settings.target."""
        tg = self.settings.target
        veh = dict(scn.vehicle or {})
        veh["max_speed_mps"] = float(tg.v_max_mps)
        kw = dict(vehicle=veh)
        if tg.override_start:
            e, n, u = self.target_start_enu()
            kw.update(start_e_m=e, start_n_m=n, start_up_m=u, start_psi_rad=math.radians(tg.psi_deg))
        return replace(scn, **kw)

    def target_start_enu(self) -> Tuple[float, float, float]:
        """Return target start pose in ENU [m] from settings.target (GPS or direct ENU; NaN falls back to Origin)."""
        tg = self.settings.target
        if tg.start_frame == "enu":
            return tuple(0.0 if math.isnan(c) else float(c) for c in (tg.e_m, tg.n_m, tg.u_m))
        o = self.frame.origin
        lat = o.lat_deg if math.isnan(tg.lat_deg) else tg.lat_deg
        lon = o.lon_deg if math.isnan(tg.lon_deg) else tg.lon_deg
        alt = o.alt_m if math.isnan(tg.alt_amsl_m) else tg.alt_amsl_m
        return tuple(float(c) for c in self.frame.geodetic_to_enu(lat, lon, alt))

    def set_target(self, **kw) -> str:
        """Update settings.target fields and regenerate the active simulated scenario (preserving target v_max)."""
        if "v_max_mps" in kw and not kw["v_max_mps"] > 0.0:
            raise ValueError("v_max_mps must be > 0")
        self.settings = apply_auto_cam(replace(self.settings, target=replace(self.settings.target, **kw)))
        self._dirty_plan = True
        if self._scenario is not None:
            path, seed = self._scenario
            return self.load_scenario(path, seed, keep_speed=True)
        self._dirty_predict = True                        # Non-sim source: only predictor sigma cap changes
        return "target max speed applied to the predictor (start position only affects simulated scenarios)"

    def drone_start_geodetic(self) -> Tuple[float, float, float]:
        d = self.settings.drone
        lat, lon, alt = self.frame.enu_to_geodetic([d.e_m, d.n_m, d.u_m])
        return float(lat), float(lon), float(alt)

    def set_drone_start_geodetic(self, lat_deg: float, lon_deg: float, alt_amsl_m: float) -> None:
        e, n, u = (float(c) for c in self.frame.geodetic_to_enu(lat_deg, lon_deg, alt_amsl_m))
        self.settings = replace(self.settings, drone=replace(self.settings.drone, e_m=e, n_m=n, u_m=u))
        self._place_drone_if_idle()

    def _place_drone_if_idle(self) -> None:
        """While waiting before Let's go, immediately relocate the drone when its start position changes."""
        if self.phase != PHASE_TRACKING:
            return
        d = self.settings.drone
        self.drone = DroneState(self.t_now, np.array([d.e_m, d.n_m, d.u_m]), np.zeros(3), self.drone.yaw_rad)
        self._drone_hist.clear()
        self._drone_hist.append((d.e_m, d.n_m, d.u_m))
        self._next_plan_t = -math.inf

    def set_origin(self, lat_deg: float, lon_deg: float, alt_amsl_m: float) -> str:
        """Update shared Origin while preserving the drone's GPS start position; reloads sim/CSV sources."""
        new = Origin(float(lat_deg), float(lon_deg), float(alt_amsl_m), self.frame.origin.alt_datum)
        lat, lon, alt = self.drone_start_geodetic()
        self.frame = GeoFrame(new)
        e, n, u = (float(c) for c in self.frame.geodetic_to_enu(lat, lon, alt))
        self.settings = replace(self.settings, drone=replace(self.settings.drone, e_m=e, n_m=n, u_m=u))
        if self._reload is not None:
            return "Origin changed; source reloaded. " + self._reload()
        self._go_at = None
        self._reset_runtime()
        return "Origin changed" + (" (dataset keeps its own Origin: reload it to compare with truth)" if self.truth else "")

    def save_origin(self, path: Optional[Path] = None) -> Path:
        """Write current Origin to configs/origin.json (and sync chase.sdf when saving default)."""
        import json
        import re
        is_default = path is None
        out = Path(path) if path else self.root / "configs" / "origin.json"
        o = self.frame.origin
        out.write_text(json.dumps({"lat_deg": o.lat_deg, "lon_deg": o.lon_deg, "alt_m": o.alt_m,
                                   "alt_datum": o.alt_datum}) + "\n", encoding="utf-8")
        if is_default:
            world = self.root / "sim" / "gazebo" / "worlds" / "chase.sdf"
            if world.is_file():
                s = world.read_text(encoding="utf-8")
                s = re.sub(r"(<latitude_deg>)[^<]+(</latitude_deg>)", rf"\g<1>{o.lat_deg}\g<2>", s, count=1)
                s = re.sub(r"(<longitude_deg>)[^<]+(</longitude_deg>)", rf"\g<1>{o.lon_deg}\g<2>", s, count=1)
                s = re.sub(r"(<elevation>)[^<]+(</elevation>)", rf"\g<1>{o.alt_m}\g<2>", s, count=1)
                world.write_text(s, encoding="utf-8")
        return out

    def apply_planner_preset(self, name: str) -> None:
        """Replace drone dynamics fields only (preserving follow offset, camera, horizon, and tau = 0).
        'iris'/'ksisr' load measured SITL dynamics (gazebo_launch.vehicle_dynamics); 'fpv'/'standard' use planner_preset."""
        from .gazebo_launch import VEHICLES, vehicle_dynamics
        if name in VEHICLES:
            p = replace(self.settings.planner, **vehicle_dynamics(name))
        else:
            p = planner_preset(name, self.settings.planner, self.settings.target.v_max_mps)
        self.settings = apply_auto_cam(replace(self.settings, planner=p))
        self._dirty_plan = True

    # ================================================================== Let's go
    def lets_go(self) -> str:
        """Freeze prediction table and current estimate (open-loop) and launch the interceptor along the plan."""
        if self.phase != PHASE_TRACKING:
            raise ValueError("already launched (press Reset to track again)")
        if not self.tracker.initialized:
            raise ValueError("EKF is not initialised yet: no prediction to follow")
        self._maybe_predict(force=True)
        car0 = self.estimate()
        self.frozen = FrozenTarget(self.pred, car0, self.t_now)
        self._past_table_noted = False
        self.phase = PHASE_GO
        self._go_at = self.t_now
        self.d_true_min = math.nan
        self._fov_time = self._go_time = 0.0
        self._next_plan_t = -math.inf
        self.lock = ApproachLock()
        self._dnb_pre_dets.clear()
        prm = self.settings.planner
        self._arrival = ArrivalDetector(prm.capture_pos_tol_m, prm.capture_vel_tol_mps)
        if self._direct_icpt_on:
            self.direct_icpt.start(self.t_now)
            for n_ in self.direct_icpt.pop_notes():
                self._note(n_)
        self._maybe_plan(force=True)
        msg = (f"Let's go at t = {self.t_now:.2f} s: closed loop, EKF keeps tracking" if self.settings.closed_loop
               else f"Let's go at t = {self.t_now:.2f} s: EKF frozen, following the 60 s prediction")
        self._note(msg)
        return msg

    def resume_after_arrival(self) -> str:
        """Resume flight after pausing at the follow point; will not pause again during this flight until Reset/seek."""
        if not self.arrived:
            raise ValueError("the drone has not stopped at the follow point")
        self.arrived = False
        self._arrival_released = True
        self.finished = self.t1 is not None and self.t_now >= self.t1 - 1e-9
        msg = f"t = {self.t_now:.2f} s: resumed -> " + self._begin_behavior()
        return msg

    def _enter_hover(self) -> None:
        self.phase = PHASE_HOVER
        self._hover_at = self.t_now
        self.plan = brake_plan(self.drone, self.settings.planner)
        self.plan_error = ""
        self.plan_version += 1
        self._note(f"t = {self.t_now:.2f} s: prediction exhausted -> braking and hovering")

    # ================================================================== parameters
    def set_param(self, path: str, value) -> None:
        if path == "after_approach":                       # Validate post-breakpoint behavior name before storing
            check_behavior(value)
        if path == "planner.cam_tilt_deg":                 # Manual camera pitch edit disables auto pitch
            self.settings = replace(self.settings, auto_cam_tilt=False)
        self.settings = set_path(self.settings, path, value)
        if path == "planner.approach_mode":
            self.settings = set_path(self.settings, "planner.approach_from_behind", value in APPROACH_BEHIND_MODES)
        elif path == "planner.approach_from_behind":
            self.settings = set_path(self.settings, "planner.approach_mode", APPROACH_BEHIND if bool(value) else APPROACH_DIRECT)
        if path == "cam_focal_ff_mm":                      # Map full-frame focal length to horizontal/vertical FOV
            self.settings = apply_cam_focal(self.settings)
        if path.startswith("planner.") or path in ("auto_cam_tilt", "cam_focal_ff_mm"):
            self.settings = apply_auto_cam(self.settings)
        root = path.split(".")[0]
        if root == "tracker":
            self._dirty_tracker = True
        elif root in ("bias_sigma_pos_m", "bias_sigma_vel_mps", "v_max_mps"):
            self._dirty_predict = True
        else:
            self._dirty_plan = True
            if path.startswith("drone."):                  # Relocate idle drone immediately before Let's go
                self._place_drone_if_idle()

    def get_param(self, path: str):
        return get_path(self.settings, path)

    def set_tracker_config(self, cfg: TrackerConfig) -> None:
        self.settings = replace(self.settings, tracker=cfg)
        self._dirty_tracker = True

    @property
    def dirty(self) -> bool:
        return self._dirty_tracker or self._dirty_predict or self._dirty_plan

    def apply_pending(self) -> bool:
        """Apply modified parameters: rebuild tracker and replay measurements up to t_now, then re-predict and replan."""
        if not self.dirty:
            return False
        if (self._dirty_tracker or self._dirty_predict) and self.phase != PHASE_TRACKING:
            self._note("EKF/predictor settings are frozen after Let's go; they apply after Reset")
            self._dirty_tracker = self._dirty_predict = False
        if self._dirty_tracker or self._dirty_predict:
            self._make_filters()
            self.events.clear(); self._xy_meas.clear(); self._xy_gated.clear(); self._track.clear()
            self.n_meas = self.n_gated = self.n_oosm = self.n_partial = 0
            if self.source is not None:
                self.source.reset()
                self._ingest(self.source.poll(self.t_now))
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._maybe_predict(force=True)
        self._maybe_plan(force=True)
        return True

    # ================================================================== time stepping
    def advance(self, dt_s: float) -> None:
        if self.source is None or self.arrived:            # Paused at arrival (Reset or seek back to continue)
            return
        t_target = self.t_now + max(dt_s, 0.0)
        if self.t1 is not None:
            t_target = min(t_target, self.t1)
        go = self._go_at
        if self.phase == PHASE_TRACKING and go is not None and self.t_now < go - 1e-9 and go <= t_target + 1e-9:
            self._step_to(go)                              # Replay seek: trigger Let's go at the saved timestamp
            if self.tracker.initialized:
                self.lets_go()
        self._step_to(t_target)

    def _step_to(self, t_target: float) -> None:
        fine_step = self._lp_running or (self.phase == PHASE_GO and (self._direct_icpt_on or self._seamless_intercept))
        if fine_step and t_target - self.t_now > LP_FRAME_DT_S + 1e-9:   # LAST_PHASE / Direct Intcptv_1 / DnB / UtI: 20 Hz frame step
            while self.t_now < t_target - 1e-9 and (self._lp_running or (self.phase == PHASE_GO and (self._direct_icpt_on or self._seamless_intercept))) and not self.arrived and not self.finished:
                self._step_to(min(self.t_now + LP_FRAME_DT_S, t_target))
            if self.t_now < t_target - 1e-9 and not self.arrived and not self.finished:
                self._step_to(t_target)
            return
        t_prev = self.t_now
        p_drone_prev = self.drone.p_enu.copy()
        ms = self.source.poll(math.inf if self.source.open_ended else t_target)
        if self.source.open_ended and ms:
            t_target = max(t_target, max(arrival_time(m) for m in ms))
        self._ingest(ms)
        self.t_now = t_target
        self._move_drone()
        self._feed_behavior()
        self._maybe_predict()
        self._maybe_plan()
        self._record_track()
        self._update_true_metrics(self.t_now - t_prev, t_prev=t_prev, p_drone_prev=p_drone_prev)
        self._step_post_impact()
        self._update_arrival()
        if self.phase == PHASE_GO and not math.isnan(self.t_arrive_pred) and not self.arrived \
                and not self._arrival_released:                # Breakpoint: first arrival at the follow point
            auto_beh = self._auto_behavior
            if self._di_fallback_active or auto_beh is not None:
                self._arrival_released = True
                self.lock.reset()
                beh_name = BEHAVIOR_LAST_PHASE if self._di_fallback_active else auto_beh
                self.behavior.select(beh_name)
                msg = self.behavior.begin(self.t_now, dnb=self._seamless_intercept)
                if beh_name == BEHAVIOR_LAST_PHASE and self._seamless_intercept and self._dnb_pre_dets:
                    for d_pre in list(self._dnb_pre_dets):
                        if (self.t_now - float(d_pre.get("t", -math.inf))) <= 0.40:
                            self.behavior.add_detection(d_pre)
                    self._dnb_pre_dets.clear()
                self._next_plan_t = -math.inf
                if self._di_fallback_active:
                    self._note(f"t = {self.t_now:.2f} s: Direct Intcptv_1 fallback ARRIVED at follow point -> {msg}")
                else:
                    tag = self.settings.planner.effective_approach_mode.upper()
                    self._note(f"t = {self.t_now:.2f} s: {tag} reached follow point ({self.d_follow_pred:.1f} m) -> {msg}")
                self._maybe_plan(force=True)
            elif self.settings.stop_at_arrival:                # Auto-pause after approach
                self.arrived = self.finished = True
                self._note(f"t = {self.t_now:.2f} s: ARRIVED at the follow point {self.t_arrive_pred:.2f} s after Let's go "
                           f"({self.d_follow_pred:.1f} m from it) -> simulation stopped")
            else:
                self._arrival_released = True
                self._note(f"t = {self.t_now:.2f} s: ARRIVED at the follow point {self.t_arrive_pred:.2f} s after Let's go "
                           f"(no auto-pause) -> " + self._begin_behavior())
        if self.t1 is not None and self.t_now >= self.t1 - 1e-9:
            self.finished = True
        self.draw_serial += 1

    def seek(self, t_s: float) -> None:
        """Deterministically seek to t_s by replaying from t0 (~0.5 s per 100 s of scenario)."""
        t_s = float(np.clip(t_s, self.t0, self.t1 if self.t1 is not None else t_s))
        self._dirty_tracker = self._dirty_predict = self._dirty_plan = False
        self._reset_runtime()
        self._ff = True
        try:
            step = 0.25
            while self.t_now < t_s - 1e-9 and not self.arrived:        # Stop if arrival breakpoint is reached
                self.advance(min(step, t_s - self.t_now))
        finally:
            self._ff = False
        self._maybe_predict(force=True)
        self._maybe_plan(force=True)

    # ------------------------------------------------------------------ internals
    def _record_radar_scan(self, m: Measurement) -> None:
        """Record live ISAC radar detection independently of whether the interceptor EKF is frozen."""
        if self._target_impacted:
            return
        try:
            enu = m.to_enu(self.frame)
        except ValueError:
            return
        if enu.pos_en is None:
            return
        up = math.nan if enu.up is None else float(enu.up)
        p = np.array([float(enu.pos_en[0]), float(enu.pos_en[1]), up], dtype=float)
        v = None
        if enu.vel_en is not None:
            v = np.array([float(enu.vel_en[0]), float(enu.vel_en[1]),
                          math.nan if enu.vel_up is None else float(enu.vel_up)], dtype=float)
        self._radar_pos = p
        self._radar_vel = v
        self._radar_t_s = float(arrival_time(m))
        self._radar_pts.append((float(p[0]), float(p[1]), up))

    def _ingest(self, ms: List[Measurement]) -> None:
        for m in ms:
            self._record_radar_scan(m)
        if self._frozen_mode:                              # Open-loop after Let's go: ignore target updates
            self.n_ignored += len(ms)
            return
        for m in ms:
            try:
                enu = m.to_enu(self.frame)
                info = self.tracker.update(enu)
            except ValueError as e:                      # Mixed clocks or malformed measurement
                self._note(f"dropped measurement t={m.t_meas_s:.3f}: {e}")
                continue
            self.n_meas += 1
            self.n_gated += info.status == "gated"
            self.n_partial += info.status == "partial"
            self.n_oosm += bool(info.oosm)
            self.last_status = info.status
            if enu.pos_en is not None:
                self.meas_pos = np.array([enu.pos_en[0], enu.pos_en[1], np.nan if enu.up is None else enu.up], float)
            if enu.vel_en is not None:
                self.meas_vel = np.array([enu.vel_en[0], enu.vel_en[1], np.nan if enu.vel_up is None else enu.vel_up], float)
            xy = None if enu.pos_en is None else (float(enu.pos_en[0]), float(enu.pos_en[1]))
            if xy is not None:
                up = math.nan if enu.up is None else float(enu.up)
                (self._xy_gated if info.status == "gated" else self._xy_meas).append((xy[0], xy[1], up))
            self.events.append(MeasEvent(
                t_rx_s=arrival_time(m), t_meas_s=m.t_meas_s, delay_s=arrival_time(m) - m.t_meas_s,
                e_m=xy[0] if xy else math.nan, n_m=xy[1] if xy else math.nan,
                status=info.status, nis=math.nan if info.nis is None else info.nis, oosm=bool(info.oosm)))
            self.log_version += 1

    def _note(self, s: str) -> None:
        self.messages.append(s)
        del self.messages[:-50]

    def _move_drone(self) -> None:
        """Ideal kinematic drone simulation: track the latest plan exactly; stationary before Let's go."""
        if self.plan is not None and self.phase != PHASE_TRACKING:
            p, v, yaw = self.plan.at(self.t_now)
            self.drone = DroneState(self.t_now, p, v, yaw, self.plan.acc_at(self.t_now))
            self._drone_hist.append((float(p[0]), float(p[1]), float(p[2])))
        else:
            self.drone.t_s = self.t_now

    @property
    def _dnb_mode(self) -> bool:
        return self.settings.planner.effective_approach_mode == APPROACH_DNB

    @property
    def _auto_behavior(self) -> Optional[str]:
        return auto_behavior_for_approach(self.settings.planner.effective_approach_mode)

    @property
    def _seamless_intercept(self) -> bool:
        return self.settings.planner.effective_approach_mode in APPROACH_SEAMLESS_INTERCEPT_MODES

    @property
    def _direct_icpt_mode(self) -> bool:
        return self.settings.planner.effective_approach_mode == APPROACH_DIRECT_INTCPTV_1

    @property
    def _direct_icpt_on(self) -> bool:
        return self._direct_icpt_mode and not self.direct_icpt.handed_off

    @property
    def _di_fallback_active(self) -> bool:
        return self._direct_icpt_mode and self.direct_icpt.handed_off

    def _effective_planner_params(self):
        prm = self.settings.planner
        if self._di_fallback_active:
            return replace(prm, approach_mode=APPROACH_DIRECT, approach_from_behind=False)
        return prm

    @property
    def _lp_running(self) -> bool:
        return self.phase == PHASE_GO and self.behavior.active == BEHAVIOR_LAST_PHASE and not self.behavior.finished

    def _feed_behavior(self) -> None:
        """After Go: push ideal drone state (attitude from acceleration) to BehaviorRunner; while LAST_PHASE
        or direct intercept runs, feed noise-free ideal bounding boxes derived from ground truth."""
        if self.phase == PHASE_TRACKING or body_axes is None:
            return
        d, prm = self.drone, self.settings.planner
        a = d.a_enu if d.a_enu is not None else np.zeros(3)
        xb, yb, zb = body_axes(a[None, :], drag_accel(d.v_enu[None, :], prm.drag_per_m, prm.drag_lin_per_s), np.array([d.yaw_rad]))
        R = np.column_stack([xb[0], yb[0], zb[0]])
        self.behavior.add_state(self.t_now, d.p_enu, d.v_enu, R_to_quat_xyzw(R))
        if self.phase != PHASE_GO or self.truth is None:
            return
        if not (self.behavior.impl_running or self._direct_icpt_on or self._seamless_intercept):
            return
        tn = float(np.clip(self.t_now, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tn])
        car = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
        det = ideal_detection(self.t_now, d.p_enu, R, car, prm, LP_IDEAL_TARGET_SIZE_M)
        if self._direct_icpt_on:
            if self.direct_icpt.add_detection(det):
                self._next_plan_t = -math.inf
        elif self.behavior.add_detection(det):
            self._next_plan_t = -math.inf
        elif self._seamless_intercept and det.get("state") == "TRACK" and det.get("bbox") is not None:
            self._dnb_pre_dets.append(det)

    def _update_arrival(self) -> None:
        """Detect first arrival at the follow point: |p - T| <= capture_pos_tol_m and |v - v*| <= capture_vel_tol_mps,
        where v* = achievable_velocity(T_dot). Predicted-target arrival uses core/mission.ArrivalDetector (shared with chase_node)."""
        if self.phase == PHASE_TRACKING or self.frozen is None or follow_reference is None or self._direct_icpt_on:
            return
        prm, t, h = self.settings.planner, self.t_now, self.t_now - self._go_at
        p, v = self.drone.p_enu, self.drone.v_enu
        car, car0 = (self.frozen.table_until(t + 1.0), self.frozen.car0) if self._frozen_mode else (self.pred, self.estimate())
        if car is None or car0 is None:
            return
        T = follow_reference(car, car0, prm, np.array([t - 0.05, t, t + 0.05]))
        self.d_follow_pred = float(np.linalg.norm(p - T[1]))
        if self._seamless_intercept:
            # DnB / UtI: no velocity-matching braking -> hand off into tail-chase LAST_PHASE as soon as
            # we reach the follow point T(t) OR complete turn-around behind the target with fresh detections.
            est = self.estimate()
            fresh = [d_ for d_ in self._dnb_pre_dets if (t - float(d_.get("t", -math.inf))) <= 0.40]
            tc = self.plan.info.get("t_capture_s") if self.plan is not None else None
            behind_m = prm.effective_approach_mode in APPROACH_BEHIND_MODES
            if est is not None and math.isnan(self.t_arrive_pred) and tail_chase_handoff_ready(
                p, v, est.p_enu, est.v_enu, self.d_follow_pred, prm.capture_pos_tol_m, t, tc, len(fresh), behind_mode=behind_m
            ):
                self.t_arrive_pred = h
        else:
            if self._arrival is None:
                self._arrival = ArrivalDetector(prm.capture_pos_tol_m, prm.capture_vel_tol_mps)
            dv = float(np.linalg.norm(v - achievable_velocity((T[2] - T[0]) / 0.1, prm)))
            if math.isnan(self.t_arrive_pred) and self._arrival.update(h, self.d_follow_pred, dv):   # Capture or steady follow
                self.t_arrive_pred = h
        if self.truth is None:
            return
        tn = float(np.clip(t, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tn])
        i = int(np.clip(np.searchsorted(self.truth.t_s, tn), 0, len(self.truth.t_s) - 1))
        psi = float(self.truth.psi_rad[i])
        c, sn = math.cos(psi), math.sin(psi)
        Tt = np.array([g["pE_m"][0] + c * prm.offset_dx_m - sn * prm.offset_dy_m,
                       g["pN_m"][0] + sn * prm.offset_dx_m + c * prm.offset_dy_m, g["pU_m"][0] + prm.offset_h_m])
        vt = np.array([g["vE_mps"][0], g["vN_mps"][0], g["vU_mps"][0]])
        self.d_follow_true = float(np.linalg.norm(p - Tt))
        if math.isnan(self.t_arrive_true) and self.d_follow_true <= prm.capture_pos_tol_m and \
                np.linalg.norm(v - achievable_velocity(vt, prm)) <= prm.capture_vel_tol_mps:
            self.t_arrive_true = h

    def _update_true_metrics(self, dt: float, t_prev: Optional[float] = None,
                             p_drone_prev: Optional[np.ndarray] = None) -> None:
        """After Let's go: evaluate distance to true target and FOV containment (evaluation only; unknown to drone)."""
        if self.phase == PHASE_TRACKING or self.truth is None:
            return
        tn = float(np.clip(self.t_now, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tn])
        car = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
        self.d_true_now = float(np.linalg.norm(self.drone.p_enu - car))
        d_step_min, frac = self.d_true_now, 1.0
        if t_prev is not None and p_drone_prev is not None and dt > 1e-9:
            tp0 = float(np.clip(t_prev, self.truth.t0_s, self.truth.t1_s))
            g0 = self.truth.at([tp0])
            car0_p = np.array([g0["pE_m"][0], g0["pN_m"][0], g0["pU_m"][0]])
            d_step_min, frac = segment_cpa(p_drone_prev, self.drone.p_enu, car0_p, car)
        self.d_true_min = d_step_min if math.isnan(self.d_true_min) else min(self.d_true_min, d_step_min)
        if camera_margins is not None:
            a = self.drone.a_enu if self.drone.a_enu is not None else np.zeros(3)
            m = camera_margins(self.drone.p_enu[None, :], self.drone.v_enu[None, :], a[None, :],
                               np.array([self.drone.yaw_rad]), car[None, :], self.settings.planner)
            self.in_fov_now = bool(m[0] >= 0.0)
            self._go_time += dt
            self._fov_time += dt if self.in_fov_now else 0.0
        if self.phase == PHASE_GO and not self._target_impacted and d_step_min <= DIRECT_HIT_RADIUS_M and self._go_at is not None:
            vt_hit = np.array([g["vE_mps"][0], g["vN_mps"][0], g["vU_mps"][0]], dtype=float)
            if self._direct_icpt_mode:
                t_hit = (t_prev + frac * dt) if (t_prev is not None and dt > 1e-9) else self.t_now
                self.t_arrive_true = self.t_arrive_pred = max(0.0, t_hit - self._go_at)
                self.d_follow_true = self.d_follow_pred = d_step_min
                self.direct_icpt.on_impact(t_hit)
                for n_ in self.direct_icpt.pop_notes():
                    self._note(n_)
                self._begin_post_impact(t_hit, car, vt_hit)
                self._note(f"t = {t_hit:.2f} s: Direct Intcptv_1 HIT target {self.t_arrive_true:.2f} s after Let's go "
                           f"(CPA = {d_step_min:.2f} m)")
            elif self.behavior.last_phase_running or self._seamless_intercept:
                t_hit = (t_prev + frac * dt) if (t_prev is not None and dt > 1e-9) else self.t_now
                if self.behavior.last_phase_running:
                    self.behavior.finished = True
                if self._seamless_intercept and math.isnan(self.t_arrive_true):
                    self.t_arrive_true = max(0.0, t_hit - self._go_at)
                self._begin_post_impact(t_hit, car, vt_hit)
                tag = self.settings.planner.effective_approach_mode.upper() if self._seamless_intercept else "LAST_PHASE"
                self._note(f"t = {t_hit:.2f} s: {tag} HIT target (CPA = {d_step_min:.2f} m)")

    def _begin_post_impact(self, t_hit: float, target_p: np.ndarray, target_v: np.ndarray) -> None:
        """Start ballistic fall of the struck target and 5 s post-loss radar confirmation."""
        self._target_impacted = True
        self._t_impact = float(t_hit)
        self._t_target_lost = math.nan
        v0 = (3.5 * np.asarray(self.drone.v_enu, float) + 1.5 * np.asarray(target_v, float)) / 5.0
        v0[2] = min(float(v0[2]), 0.0) - 1.2
        p0 = np.asarray(target_p, float).copy()
        self._crash_state = {
            "p": p0,
            "v": v0,
            "t_last": float(self.t_now),
            "on_ground": bool(p0[2] <= 0.20),
            "next_scan_t": float(self.t_now),
        }
        self.phase = PHASE_HOVER
        self._hover_at = self.t_now
        self.plan = brake_plan(self.drone, self.settings.planner)
        self.plan_version += 1
        if self.t1 is not None:
            self.t1 = max(self.t1, self.t_now + 25.0)

    def _step_post_impact(self) -> None:
        """Advance falling target ballistic trajectory and 5 s confirmation timer after radar loss."""
        if not self._target_impacted or self._mission_accomplished:
            return
        st = self._crash_state
        if st is not None:
            dt = max(0.0, float(self.t_now) - st["t_last"])
            st["t_last"] = float(self.t_now)
            if not st["on_ground"] and dt > 0.0:
                n_sub = max(1, int(math.ceil(dt / 0.02)))
                h = dt / n_sub
                p, v = st["p"], st["v"]
                for _ in range(n_sub):
                    spd = float(np.linalg.norm(v))
                    acc = np.array([0.0, 0.0, -9.80665], dtype=float) - 0.025 * spd * v
                    v += acc * h
                    p += v * h
                    if p[2] <= 0.20:
                        p[2] = 0.20
                        v[:] = 0.0
                        st["on_ground"] = True
                        break
            if not st["on_ground"] and st["p"][2] > 1.0 and self.t_now >= st["next_scan_t"]:
                self._radar_pos = st["p"].copy()
                self._radar_vel = st["v"].copy()
                self._radar_t_s = float(self.t_now)
                self._radar_pts.append((float(st["p"][0]), float(st["p"][1]), float(st["p"][2])))
                st["next_scan_t"] = float(self.t_now) + 0.1
        has_live_scan = (
            self._radar_pos is not None
            and math.isfinite(self._radar_t_s)
            and (self.t_now - self._radar_t_s) <= RADAR_IMPACT_TIMEOUT_S
        )
        if has_live_scan:
            self._t_target_lost = math.nan
            return
        if math.isnan(self._t_target_lost):
            self._t_target_lost = float(self.t_now)
        if (self.t_now - self._t_target_lost) >= MISSION_CONFIRM_DELAY_S:
            self._mission_accomplished = True
            self._t_accomplished = float(self.t_now)
            self.finished = True
            self._note(f"t = {self.t_now:.2f} s: MISSION ACCOMPLISHED — target neutralized")

    @property
    def fov_fraction(self) -> float:
        return self._fov_time / self._go_time if self._go_time > 0 else math.nan

    def _record_track(self) -> None:
        if not self._live:                                 # Open-loop after Let's go: no new EKF estimates
            return
        est = self.estimate()
        if est is not None and (not self._track or self.t_now - self._track[-1][0] >= 0.1 - 1e-9):
            self._track.append((self.t_now, float(est.p_enu[0]), float(est.p_enu[1]), float(est.p_enu[2])))

    @property
    def _frozen_mode(self) -> bool:
        """True after Go in open-loop mode: prediction table is frozen and EKF ignores measurements."""
        return self.phase != PHASE_TRACKING and not self.settings.closed_loop

    @property
    def _live(self) -> bool:
        """True while EKF and predictor are actively updating (tracking phase or closed-loop Go)."""
        return self.phase == PHASE_TRACKING or (self.phase == PHASE_GO and self.settings.closed_loop)

    def _target(self):
        """Return (prediction, CarState at t_now) being followed, or None if unavailable / exhausted."""
        if self._frozen_mode:
            return self.frozen.at(self.t_now) if self.frozen is not None else None
        if self.pred is None:
            return None
        car0 = self.estimate()
        return None if car0 is None else (self.pred, car0)

    def estimate(self) -> Optional[CarState]:
        """Current target state (k = 0) from EKF + altitude filter, or frozen predicted state after Let's go."""
        if self._frozen_mode and self.frozen is not None:
            return self.frozen.state_at(self.t_now)       # Also extrapolates past the 60 s table end
        tr = self.tracker
        if not tr.initialized:
            return None
        ekf = tr.ekf
        t = max(self.t_now, ekf.t)
        x, P = ekf.state_at(t)
        z, _ = ekf.pos_vel(x, P)
        up, vup = 0.0, 0.0
        if tr.alt.initialized:
            xa, _ = tr.alt.state_at(max(t, tr.alt.t))
            up, vup = float(xa[0]), float(xa[1])
        hd = ekf.model.heading(x)
        return CarState(t_s=t, p_enu=np.array([z[0], z[1], up]), v_enu=np.array([z[2], z[3], vup]),
                        psi_rad=math.nan if hd is None else float(hd))

    def _maybe_predict(self, force: bool = False) -> None:
        period = FF_PERIOD_S if self._ff else 1.0 / max(self.settings.predict_rate_hz, 1e-3)
        if not self._live:                                 # Prediction frozen (open-loop) or hovering
            return
        if not self.tracker.initialized:
            self.pred = self.table = None
            return
        if not force and self.t_now < self._next_pred_t:
            return
        self.pred = self.predictor.predict_enu(self.tracker, self.t_now)
        self.table = self.predictor.to_table(self.pred, self.frame)
        self.pred_version += 1
        self._next_pred_t = self.t_now + period
        self._compute_errors()

    def _begin_behavior(self) -> str:
        """Start the selected post-breakpoint behavior (core/behavior.BehaviorRunner) and replan immediately."""
        self.behavior.select(self.settings.after_approach)
        msg = self.behavior.begin(self.t_now)
        self._next_plan_t = -math.inf
        self._note(msg)
        return msg

    def _maybe_plan(self, force: bool = False) -> None:
        if self.phase == PHASE_HOVER:
            if force:                                       # Parameter changed while hovering: recompute brake plan
                self.plan = brake_plan(self.drone, self.settings.planner)
                self.plan_version += 1
            return
        if self.phase == PHASE_GO:
            tgt = self._target()
            if tgt is None:
                if self._frozen_mode:                       # Only reachable when FrozenTarget.extend = False
                    self._enter_hover()
                return
            if self._frozen_mode and not self._past_table_noted and self.frozen.past_table(self.t_now):
                self._past_table_noted = True
                self._note(f"t = {self.t_now:.2f} s: frozen 60 s prediction used up -> keep following "
                           f"(constant-velocity extrapolation, uncertainty growing)")
        elif self.pred is None:
            return
        if self.phase == PHASE_GO and self._direct_icpt_on:
            pred, car0 = tgt
            dr_now = replace(self.drone, t_s=self.t_now)
            if self.direct_icpt.ingest_detections(self.t_now, dr_now, pred, car0, self.settings.planner, self.behavior.states):
                self.lock.reset()
                self._next_plan_t = -math.inf
            for n_ in self.direct_icpt.pop_notes():
                self._note(n_)
            di_p = self.direct_icpt.plan_period_s
            period = (FF_PERIOD_S if self._ff else 1.0 / max(self.settings.plan_rate_hz, 1e-3)) if di_p is None else di_p
            if not force and self.t_now < self._next_plan_t:
                return
            locking = self._frozen_mode and self.settings.lock_approach and self.direct_icpt.uses_socp_lock
            if locking and not force:
                n_ab = self.lock.n_aborts
                if self.lock.hold(self.plan, dr_now):
                    self._next_plan_t = self.t_now + period
                    return
                if self.lock.n_aborts != n_ab:
                    self._note(self.lock.last_abort)
            elif force:
                self.lock.reset()
            socp_fn = lambda st_d, p_: self.planner.plan(st_d, pred, car0, p_)  # noqa: E731
            try:
                new_plan, switched = self.direct_icpt.plan(
                    self.t_now, dr_now, dr_now, pred, car0, self.settings.planner,
                    self.behavior.states, self.plan, socp_fn
                )
                for n_ in self.direct_icpt.pop_notes():
                    self._note(n_)
                if switched:
                    self.lock.reset()
                    di_p = self.direct_icpt.plan_period_s
                    period = (FF_PERIOD_S if self._ff else 1.0 / max(self.settings.plan_rate_hz, 1e-3)) if di_p is None else di_p
                if self.direct_icpt.handed_off:
                    self.lock.reset()
                    prm_ = self.settings.planner
                    self._arrival = ArrivalDetector(prm_.capture_pos_tol_m, prm_.capture_vel_tol_mps)
                    self.arrived = False
                    self._arrival_released = False
                    self.t_arrive_pred = math.nan
                    self._next_plan_t = -math.inf
                else:
                    self.plan = new_plan
                    self.plan_error = ""
                    self.plan_version += 1
                    self._next_plan_t = self.t_now + period
                    locking_after = self._frozen_mode and self.settings.lock_approach and self.direct_icpt.uses_socp_lock
                    if locking_after and not self.plan_error and self.lock.offer(self.plan, self.t_now):
                        self._note(f"t = {self.t_now:.2f} s: direct approach locked until t = {self.lock.t_until_s:.2f} s")
                    return
            except Exception as e:
                self.plan_error = f"{type(e).__name__}: {e}"
                self.plan_version += 1
                self._next_plan_t = self.t_now + period
                return
        period = FF_PERIOD_S if self._ff else 1.0 / max(self.settings.plan_rate_hz, 1e-3)
        bp = self.behavior.plan_period_s if self.phase == PHASE_GO else None
        if bp is not None:                                     # LAST_PHASE uses its own planning period (~20 Hz), even during seek
            period = bp
        if not force and self.t_now < self._next_plan_t:
            return
        locking = self.phase == PHASE_GO and self._frozen_mode and self.settings.lock_approach and self.behavior.active is None
        if locking and not force:
            n_ab = self.lock.n_aborts
            if self.lock.hold(self.plan, replace(self.drone, t_s=self.t_now)):
                self._next_plan_t = self.t_now + period
                return                                         # Locked approach trajectory: skip replanning
            if self.lock.n_aborts != n_ab:
                self._note(self.lock.last_abort)
        elif force:
            self.lock.reset()                                  # Parameter change or Go: replan and re-lock
        pred, car0 = tgt if self.phase == PHASE_GO else (self.pred, self.estimate())
        eff_prm = self._effective_planner_params()
        follow = lambda: self.planner.plan(self.drone, pred, car0, eff_prm)   # noqa: E731 — default follow behavior
        try:
            if self.phase == PHASE_GO and self.behavior.active is not None:      # Post-breakpoint active behavior
                ctx = self.behavior.context(self.t_now, self.drone, pred, car0, eff_prm, self.plan)
                if self.behavior.check_done(ctx):
                    for n_ in self.behavior.pop_notes():
                        self._note(n_)
                    self._note(f"t = {self.t_now:.2f} s: LAST_PHASE done -> brake + hover")
                    self._enter_hover()
                    return
                self.plan = self.behavior.plan(ctx, follow)
                for n_ in self.behavior.pop_notes():
                    self._note(n_)
            else:
                self.plan = follow()
            self.plan_error = ""
        except Exception as e:                                # Planner errors must not crash the GUI
            self.plan_error = f"{type(e).__name__}: {e}"
        self.plan_version += 1
        self._next_plan_t = self.t_now + period
        if locking and not self.plan_error and self.lock.offer(self.plan, self.t_now):
            self._note(f"t = {self.t_now:.2f} s: approach locked until the rendezvous at t = {self.lock.t_until_s:.2f} s")

    def _compute_errors(self) -> None:
        self._err_pairs, self._err_by_h, self._err_up_by_h = None, {}, {}
        tr, pred = self.truth, self.pred
        if tr is None or pred is None:
            return
        pairs, errs, errs_up = [], {}, {}
        for h in ERR_HORIZONS_S:
            k = int(round(h / (pred.t_s[1] - pred.t_s[0]))) - 1
            th = pred.t_ref_s + h
            if 0 <= k < len(pred) and tr.t0_s <= th <= tr.t1_s:
                g = tr.at([th])
                q = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
                p = pred.p_enu[k]
                pairs.append([p, q])
                errs[h] = float(np.hypot(*(p[:2] - q[:2])))            # Horizontal error
                errs_up[h] = float(p[2] - q[2])                         # Signed vertical error (pred - truth)
            else:
                errs[h] = errs_up[h] = math.nan
        self._err_by_h, self._err_up_by_h = errs, errs_up
        self._err_pairs = np.array(pairs) if pairs else None

    # ================================================================== GUI snapshot
    def snapshot(self) -> FrameSnapshot:
        s = FrameSnapshot(
            t_now_s=self.t_now, t0_s=self.t0, t1_s=self.t1, source_name=self.source.name if self.source else "",
            has_truth=self.truth is not None, tracking=self.tracker.initialized, finished=self.finished, arrived=self.arrived, t_hover_s=self._hover_at,
            pred=self.pred, table=self.table, pred_version=self.pred_version, plan=self.plan,
            plan_version=self.plan_version, log_version=self.log_version, plan_error=self.plan_error,
            last_status=self.last_status, err_pairs=self._err_pairs, err_by_h=dict(self._err_by_h),
            err_up_by_h=dict(self._err_up_by_h),
            phase=self.phase, closed_loop=bool(self.settings.closed_loop), t_go_s=self._go_at if self.phase != PHASE_TRACKING else math.nan,
            t_end_s=self.frozen.t_end_s if self.frozen is not None and self._frozen_mode else math.nan,
            d_true_now_m=self.d_true_now, d_true_min_m=self.d_true_min, in_fov_now=self.in_fov_now,
            fov_fraction=self.fov_fraction, n_ignored=self.n_ignored,
            meas_pos=self.meas_pos.copy(), meas_vel=self.meas_vel.copy(),
            radar_pos=None if self._radar_pos is None else self._radar_pos.copy(),
            radar_vel=None if self._radar_vel is None else self._radar_vel.copy(),
            radar_t_s=self._radar_t_s,
            radar_path=np.asarray(self._radar_pts) if self._radar_pts else np.zeros((0, 3)),
            target_impacted=self._target_impacted,
            t_impact_s=self._t_impact,
            t_target_lost_s=self._t_target_lost,
            mission_accomplished=self._mission_accomplished,
            t_accomplished_s=self._t_accomplished,
            t_arrive_pred_s=self.t_arrive_pred, t_arrive_true_s=self.t_arrive_true,
            d_follow_pred_m=self.d_follow_pred, d_follow_true_m=self.d_follow_true,
            base_enu=self.base_enu.copy(), base_name=self.base_name,
            active_model=self.tracker.active_model if self.tracker.initialized else "",
            model_probs=dict(self.tracker.mode_probs) if self.tracker.auto else {},
        )
        if self._frozen_mode and self.frozen is not None:     # Open-loop after Go: display remaining frozen prediction from t_now
            tgt = self.frozen.at(self.t_now)
            s.pred = tgt[0] if tgt is not None else None
        self._plan_display(s)
        # ---- truth
        if self.truth is not None and self._truth_disp is not None:
            td = self._truth_disp
            i = int(np.searchsorted(td[:, 0], self.t_now, side="right"))
            tn = float(np.clip(self.t_now, self.truth.t0_s, self.truth.t1_s))
            g = self.truth.at([tn])
            now = np.array([g["pE_m"][0], g["pN_m"][0], g["pU_m"][0]])
            s.truth_path = np.vstack([td[:i, 1:4], now]) if i > 0 else now[None, :]
            s.truth_now = now
            s.truth_vel_now = np.array([g["vE_mps"][0], g["vN_mps"][0], g["vU_mps"][0]])
            tf = tn + np.arange(0.0, 60.01, 1.0)
            tf = tf[tf <= self.truth.t1_s]
            if tf.size > 1:
                gf = self.truth.at(tf)
                s.truth_future = np.column_stack([gf["pE_m"], gf["pN_m"], gf["pU_m"]])
        if self._track:
            s.track_path = np.asarray(self._track)[:, 1:4]
        # ---- current estimate
        est = self.estimate()
        if est is not None:
            s.est_pos, s.est_vel, s.est_psi = est.p_enu, est.v_enu, est.psi_rad
            if self._live:
                _, Pz = self.tracker.ekf.pos_vel(*self.tracker.ekf.state_at(max(self.t_now, self.tracker.ekf.t)))
                s.est_sigma_pos = np.sqrt(np.clip(np.diag(Pz)[:2], 0, None))
            if s.truth_now is not None:
                s.est_err_now_m = float(np.hypot(*(est.p_enu[:2] - s.truth_now[:2])))
                s.est_err_up_now_m = float(est.p_enu[2] - s.truth_now[2])
        if self._xy_meas:
            s.meas_xy = np.asarray(self._xy_meas)
        if self._xy_gated:
            s.gated_xy = np.asarray(self._xy_gated)
        # ---- drone
        s.drone_pos, s.drone_vel, s.drone_yaw = self.drone.p_enu.copy(), self.drone.v_enu.copy(), self.drone.yaw_rad
        s.drone_acc = np.zeros(3) if self.drone.a_enu is None else np.asarray(self.drone.a_enu, float)[:3].copy()
        v_d = s.drone_vel
        c_y, s_y = math.cos(s.drone_yaw), math.sin(s.drone_yaw)
        v_fwd = float(c_y * v_d[0] + s_y * v_d[1])
        v_left = float(-s_y * v_d[0] + c_y * v_d[1])
        # Approximate aerodynamic tilt pitch/roll from body-frame velocity in internal kinematic sim
        v_ref = max(float(self.settings.planner.v_max_mps), 10.0)
        s.drone_pitch_rad = float(np.clip(-0.35 * (v_fwd / v_ref), -0.6, 0.6))
        s.drone_roll_rad = float(np.clip(-0.30 * (v_left / v_ref), -0.6, 0.6))
        s.drone_throttle_pct = estimate_throttle_pct(
            s.drone_pos, s.drone_vel, s.drone_acc, v_ref_mps=v_ref, a_max_mps2=float(self.settings.planner.a_max_mps2)
        )
        ref_pos = s.est_pos if s.est_pos is not None else s.truth_now
        s.target_category = infer_target_category(s.source_name, ref_pos)
        s.drone_path = np.asarray(self._drone_hist)
        s.recent_events = list(self.events)
        s.stats = {"n_meas": self.n_meas, "n_gated": self.n_gated, "n_oosm": self.n_oosm, "n_partial": self.n_partial}
        return s

    def _plan_display(self, s: FrameSnapshot) -> None:
        """Truncate displayed plan at pred.t_ref_s + display_horizon_s; append reference follow curve if shorter."""
        if self.plan is None or s.pred is None:
            return
        t_end = s.pred.t_ref_s + self.display_horizon_s
        s.plan_t_end_s = t_end
        t_last = float(self.plan.t_s[-1])
        if self.phase == PHASE_HOVER or follow_reference is None or t_last >= t_end - 1e-6 or self._direct_icpt_on or (self._seamless_intercept and not self._arrival_released):
            return
        if self.phase == PHASE_GO:
            tgt = self._target()
            if tgt is None:
                return
            car, car0 = tgt
        else:
            car, car0 = self.pred, self.estimate()
        if car0 is None:
            return
        tt = np.append(np.arange(t_last, t_end, 0.25), t_end)
        try:
            ref = follow_reference(car, car0, self.settings.planner, tt)
        except ValueError:                                 # Table too short to build spline
            return
        s.plan_ext = np.vstack([self.plan.p_enu[-1], ref])

    # ================================================================== export
    def export_prediction(self, path: Path) -> None:
        if self.table is None:
            raise ValueError("no prediction table yet (EKF not initialised)")
        write_csv(self.table, path)

    def export_plan(self, path: Path) -> None:
        if self.plan is None:
            raise ValueError("no plan yet")
        self.plan.to_csv(path, self.frame)

    def close(self) -> None:
        if self.source is not None:
            self.source.close()
