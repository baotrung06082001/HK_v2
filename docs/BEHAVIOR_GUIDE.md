# Post-Approach Behavior Guide (Follow and Film / LAST_PHASE)

This guide explains how to implement custom drone behaviors that execute after the arrival breakpoint. A working minimal template is provided in `user_behaviors/simple_follow.py` (tested in `tests/test_user_behaviors.py`). See `docs/CONVENTIONS.md` for shared coordinate conventions.

---------------------------------------------------------------------------------------------------------------------------

## 1. Architecture Overview

```
approach phase (SOCP planner, locked trajectory)  ──ARRIVED──▶  BREAKPOINT  ──(Auto-pause? Resume)──▶  SELECTED BEHAVIOR
                                                                                                      ├─ "follow"     (behavior 1)
                                                                                                      └─ "last_phase" (behavior 2)
```

Runtime data flow (Gazebo/ROS 2):

```
camera ─▶ detector_node ─/chase/camera/detection (JSON bbox)─▶ chase_node ─▶ ChasePipeline.add_detection
vehicle_interface ─/chase/drone/state (Odometry ENU, 20 Hz)─▶ chase_node ─▶ ChasePipeline.add_drone_state (StateHistory)
GUI Zoom slider ─/chase/zoom─▶ chase_node                                  │
                                                                           ▼
                          BehaviorRunner.plan(ctx) ──▶ YOUR BEHAVIOR .plan(ctx) ──▶ PlanTable (ENU)
                                                                           │
chase_node ─/chase/plan (JSON PlanTable)─▶ vehicle_interface ─▶ /mavros/setpoint_raw/local 20 Hz (p + v + a + yaw)
                                                               ─▶ ArduCopter GUIDED (FC position/velocity controller)
```

The built-in GUI (`gui/session.py`, without Gazebo) runs the same `BehaviorRunner`. Detections there are ideal bboxes projected from ground truth (`sim/ideal_bbox.py`) with no noise or latency.

Related files:

| File | Role |
|---|---|
| `core/behavior.py` | `LastPhase` contract, `BehaviorContext`, `StateHistory`, `BehaviorRunner`, factories `make_visual_follow` / `make_last_phase` |
| `core/visual_follow.py` | Production behavior 1 (EKF + log-scale law + altitude + yaw) |
| `last_phase_guidance/tail_chase.py` | Production behavior 2 (visual PNG terminal guidance, intercept, no `d_min`) |
| `user_behaviors/simple_follow.py` | Minimal template for custom behaviors |
| `core/pipeline.py` | Behavior scheduler (period, `check_done` -> brake + hover) |
| `core/visual.py`, `core/camera_mount.py` | Pixel ray -> ENU, bbox center angles, camera axes |
| `sim/follow_film_sim.py` | Fast offline simulator (ArduCopter-like FC, noisy/delayed/dropping detector) |

---------------------------------------------------------------------------------------------------------------------------

## 2. `LastPhase` Contract

```python
class MyBehavior(LastPhase):
    implemented = True          # False -> caller treats as unimplemented and keeps default follow
    plan_period_s = 0.1         # (optional) custom replan period; new detections trigger immediately

    def start(self, ctx): ...   # called ONCE when the behavior activates
    def plan(self, ctx):        # every cycle: return PlanTable, or None to use the default follow plan
        ...
    def done(self, ctx):        # True -> pipeline brakes and hovers (core/mission.brake_plan); behavior ends
        return False
    def status(self) -> dict:   # (optional) -> /chase/status prefixed with vf_ (follow) or lp_ (last_phase)
        ...
    def pop_notes(self) -> list:  # (optional) log lines -> chase_node / GUI log
        ...
```

All interfaces are pure Python. Modules inside `core/` must not import ROS, GUI, or MAVLink. Custom behaviors live in `user_behaviors/` and should also stay pure Python so they can be tested offline.

### 2.1 `BehaviorContext` (`ctx` Parameter)

| Field | Meaning |
|---|---|
| `t_now_s` | Simulation clock (s), shared with image timestamps and state samples |
| `t_breakpoint_s` | Time when the behavior started |
| `drone` | `DroneState` (may be a planned reference). Prefer `ctx.states` instead |
| `states` | `StateHistory`: measured states. `states.latest()` = newest sample; `states.at(t)` = interpolated at `t` (`None` if out of range) |
| `detections` | Tuple of NEW detections since the previous call, ordered by image timestamp (includes `LOST`) |
| `target_now` | `CarState` at `t_now` from prediction + visual correction (may be off by several m/s). May be `None` |
| `target_pred` | 60 s prediction table (frozen in open loop), includes `σ` |
| `prm` | `PlannerParams`: `v_max`, `a_max`, `yaw_rate_max_dps`, `fov_h/v_deg`, `cam_tilt_deg`, gimbal, etc. |
| `follow_plan` | Currently active plan (usually your previous return value). Use to chain references (Section 5.1) |
| `zoom_frac` | Zoom slider = desired bbox height / image height (`None` if not set) |

Each `StateSample` in `states` has `t_s`, `p_enu` `(3,)`, `v_enu` `(3,)`, `q_xyzw`, and properties `R_body` (`3x3`, columns are body FLU axes in ENU) and `yaw_rad`.

A detection is a dict (`ros2_nodes/codec.detection_from_json`):

```python
{"t": 169.23,                 # IMAGE TIMESTAMP (s), not receipt time
 "state": "TRACK",            # "TRACK" | "LOST" | "SEARCH"
 "bbox": [x0, y0, x1, y1],    # pixels, origin TOP-LEFT, x right, y down; None when not TRACK
 "width": 1440, "height": 1080, "conf": 0.87, "track_id": 3, ...}
```

### 2.2 Key Conventions

- **Coordinates:** ENU around Origin, units m, m/s, rad.
- **ENU Yaw:** `0` = East, positive = counter-clockwise (left). If the target is RIGHT of image center, DECREASE yaw.
- **Bbox center angles:** `core.visual.bbox_center_angles(bbox, W, H, fov_h, fov_v)` returns `(ax, ay)`; `ax > 0` when target is right of center, `ay > 0` when target is below center.
- **ENU ray through a pixel:**

  ```python
  pixel_ray_enu(u, v, W, H, prm.fov_h_deg, prm.fov_v_deg, prm.cam_tilt_deg, st.R_body, **mount_kw(prm))
  ```

  Pass `mount_kw(prm)` to account for the gimbal mount.

### 2.3 Returning `PlanTable`

```python
PlanTable(t_s=ts,                 # (N,) strictly increasing, row 0 = t_now
          p_enu=p, v_enu=v, a_enu=a,   # (N, 3)
          yaw_rad=yaw,            # (N,) ENU yaw
          phase=np.full(N, PHASE_FOLLOW),
          t_ref_s=t_now, planner="your_name", info=dict(status="ok"))
```

`vehicle_interface` samples the plan at 20 Hz and sends `p`, `v`, `a`, and `yaw` to the FC. The FC tracks **position** `p` with `v` and `a` as feed-forward. If current time exceeds the plan end by more than 0.5 s, the FC holds the final point and brakes sharply.

---------------------------------------------------------------------------------------------------------------------------

## 3. Implementing a Custom Behavior

1. Copy the template:

   ```bash
   cp user_behaviors/simple_follow.py user_behaviors/my_follow.py
   ```

   Rename the class (e.g., `MyFollow`) and `planner="my_follow"`. If keeping reference chaining, update the `"simple_follow"` check there too.
2. Edit `plan()` / `_measure()`. The template handles three axes:
   - yaw: rotate toward bbox center;
   - range: `ρ = K/h` toward `ρ* = K/zoom`;
   - altitude: center bbox vertically.
3. Test offline (Section 4.1) until stable.
4. Add unit tests (`tests/test_<name>.py`; see `tests/test_user_behaviors.py`). Tests must pass before running Gazebo.
5. Wire into the system by editing the factories in `core/behavior.py`. Keep imports INSIDE the functions so `core/` has no import-time dependency on `user_behaviors/`:

   ```python
   def make_visual_follow() -> LastPhase:          # slot "1 — Follow and film"
       from user_behaviors.my_follow import MyFollow
       return MyFollow()
       # default: from .visual_follow import VisualFollow; return VisualFollow()

   def make_last_phase() -> LastPhase:             # slot "2 — LAST_PHASE"
       from user_behaviors.my_attack import MyAttack
       return MyAttack()
       # default: from last_phase_guidance.tail_chase import TailChaseLastPhase; return TailChaseLastPhase()
   ```

   Both the built-in GUI and `chase_node` (Gazebo) use these factories. Select the active slot in the GUI under **After approach:** (control panel, below "Let's go").
   Differences between the two slots:

   | | `follow` slot | `last_phase` slot |
   |---|---|---|
   | `ctx.prm` | Gentle follow limits: `a <= follow_a_max_mps2` (3 m/s²), `jerk <= 4` | Exact GUI limits |
   | Non-TRACK detections | Only `TRACK` bboxes used | All detections (including `LOST`) forwarded |
   | Status prefix | `vf_` | `lp_` |

   To test on Gazebo without editing the factory (testing only, `follow` slot): set `DRONE_CHASE_FOLLOW_IMPL="module:name"` (class or zero-arg factory), e.g.,
   `DRONE_CHASE_FOLLOW_IMPL=user_behaviors.simple_follow:make_simple_follow_accel bash scripts/run_all.sh ...`.
   `chase_node` logs `"Follow and film implementation (DRONE_CHASE_FOLLOW_IMPL): ..."`.

---------------------------------------------------------------------------------------------------------------------------

## 4. Command Snippets

Run all commands from the repository root (`~/drone_chase`).

### 4.1 Offline Simulation (Seconds, No ROS/Gazebo)

```bash
.venv/bin/python - <<'EOF'
import numpy as np
from sim.follow_film_sim import SimCfg, simulate, metrics
from user_behaviors.my_follow import MyFollow

zoom = lambda t: 0.10 if t < 20 else (0.20 if t < 40 else 0.05)       # Zoom schedule
br, L = simulate(SimCfg(T=60, zoom=zoom, behavior_factory=MyFollow,
                        v_t=14.0,                  # target speed (m/s)
                        r0=30.0,                   # initial range
                        force_lost=lambda t: 25 <= t < 27))   # simulated bbox dropout
t, r = L[:, 0], np.linalg.norm(L[:, 7:10] - L[:, 1:4], axis=1)
print("d_min", r.min().round(2), "| horiz center err p90 (px)", np.nanpercentile(abs(L[t > 10, 14]), 90).round(1))
print(metrics(L, t_skip=10.0))
EOF
```

Columns of `L`:

| Column | Content |
|---|---|
| 0 | `t` |
| 1-3 | drone position |
| 4-6 | drone velocity |
| 7-9 | true target position |
| 10-12 | true target velocity |
| 13 | yaw |
| 14, 15 | bbox center offsets `cx`, `cy` (px) |
| 16 | `h` (bbox height / image height) |
| 17 | zoom |
| 18 | hold (`mode == "hold"`) |
| 19-21 | acceleration |
| 22 | yaw rate |

Additional `SimCfg` options:

| Option | Tests |
|---|---|
| `speed_profile=lambda t: ...` | target speed changes |
| `dz0=5` | drone starts 5 m above target |
| `r0_bias=0.4` | scale `K` mismatch |
| `yaw_fc_bias_deg=-3` | FC yaw tracking bias |
| `sigma_px`, `near_noise_rel`, `size_ar_sigma` | bbox noise |
| `fps`, `det_lat` | detector rate and latency |
| `pos_stall=(t0, t1)` | stalled GPS position |
| `seed` | RNG seed |

### 4.2 Tests

```bash
.venv/bin/python -m pytest -q tests/test_user_behaviors.py     # your behavior tests
.venv/bin/python -m pytest -q                                  # full suite (~5 min)
```

### 4.3 Gazebo + SITL (Onscreen)

```bash
bash scripts/run_all.sh --vehicle ksisr --gz-window
#   GUI opens; select slot under "After approach:"; Gazebo -> Start; "Let's go"; Resume at breakpoint; adjust Zoom slider.
bash scripts/run_all.sh --vehicle ksisr --gz-window --auto     # auto Start / Go / Resume
```

### 4.4 Live Inspection

```bash
source scripts/sim_setup/env.sh
ros2 topic echo /chase/status --field data | grep -o '"vf_[a-z_]*": [^,]*'   # behavior status() (lp_ for LAST_PHASE)
ros2 topic echo /chase/camera/detection --field data                         # detector bbox
ros2 topic hz /chase/drone/state                                             # should be ~20 Hz
ros2 topic pub --once /chase/zoom std_msgs/msg/Float32 "{data: 0.15}"        # set Zoom to 15% without GUI
ros2 topic pub --once /chase/behavior std_msgs/msg/String "{data: last_phase}"   # trigger behavior immediately (testing)
```

GUI simulation logs are saved under `/tmp/drone_chase_gui_sim/`:

| File | Content |
|---|---|
| `chase.log` | `pop_notes()` log entries |
| `chase_monitor.csv` | drone state, ground-truth target, range |
| `behavior_status.csv` | `VisualFollow` status columns (`vf_mode`, `vf_h_meas`, ...) |
| `detector.log` | FPS, `TRACK` status |

---------------------------------------------------------------------------------------------------------------------------

## 5. Practical Pitfalls

### 5.1 Chain References Instead of Re-Anchoring to Measured State

Measured states lag by ~0.05-0.1 s, and quaternion-derived yaw differs slightly from the FC's internal yaw under tilt. Re-anchoring row 0 to measured yaw on every cycle accumulates that bias in a positive feedback loop (observed yaw drift of 0.1 rad in 15 s, pushing the target out of frame).

Fix: while the drone tracks the previous plan closely, initialize row 0 from `(p, v, yaw)` of the previous plan at `t_now`. Both `core/visual_follow.py` and the template do this:

```python
pl = ctx.follow_plan
if pl is not None and pl.planner == "my_follow" and pl.t_s[0] <= t_now <= pl.t_s[-1]:
    pr, vr, yr = pl.at(t_now)
    if |pr - p_meas| < 3 m and |vr - v_meas| < 2 m/s and |yr - yaw_meas| < 0.3 rad:
        p0, v0, yaw0 = pr, vr, yr
```

### 5.2 Other Common Pitfalls

1. **`p` must equal the integral of `v` in `PlanTable`.** The FC tracks position, so inconsistent `p` and `v` cause jerking or offset. Generate acceleration-limited `v` first, then `p = p0 + ∫v`, then `a = Δv/Δt`.
2. **Horizon must be several times longer than the replan period.** The template uses a 3 s horizon at 10 Hz. If a plan expires by > 0.5 s, the FC holds the endpoint and brakes hard.
3. **Query state AT THE IMAGE TIMESTAMP:** use `ctx.states.at(d["t"])`, not `latest()`. At 14 m/s, 0.1 s latency equals 1.4 m.
4. **Never close in while blind (bbox lost).** Hold estimated target velocity and yaw; back off if predicted range is too close.
5. **Every gating filter needs an escape hatch.** If a gate (Mahalanobis, angle, etc.) rejects N consecutive bboxes while the detector reports `TRACK`, treat the prediction as drifted and re-initialize from the bbox. Otherwise, a position jump can trap the controller in `HOLD` indefinitely.
6. **Drone position can stall and jump.** GPS/MAVLink stalls of ~1.6 s followed by an 11 m jump have been observed. `StateHistory` and `vehicle_interface` now extrapolate with velocity, but behaviors should still tolerate multi-meter jumps.
7. **`K` (target size x focal length) is not known accurately.** Range `ρ = K/h` scales linearly with error in `K`. The template initializes `K` from the first bbox and predicted range, so `K` error shifts standoff distance and `ρ`-based `d_min` proportionally. `VisualFollow` uses a scale-invariant log law plus online `K` estimation.
8. **Near-field bboxes (> 15-20% of image height) fluctuate ±30% frame-to-frame,** and bboxes touching image edges only provide a lower bound on true size. Do not react to a single frame; filter measurements and apply raw-bbox safety rules.
9. **Total latency** combines ~40-110 ms detector latency and ~80 ms state latency. Before `TRACK` (full-frame `SEARCH`), detector throughput drops to ~10 FPS.
10. **Kinematic limits:** `prm.v_max_mps`, `prm.a_max_mps2`, `prm.yaw_rate_max_dps`. KSISR has high drag: at 14 m/s the body pitches down ~25°, tilting a fixed camera downward. Camera pitch is accounted for via `prm.cam_tilt_deg`.
11. **True FC yaw lags commanded yaw by ~3° in Gazebo,** leaving steady-state horizontal center offset. Use an integral term on bbox center offset (`k_yaw_i` in `VisualFollow`).
12. **`done()` in Follow and film should always return `False`.** In `LAST_PHASE`, returning `True` triggers braking and hover. `LAST_PHASE` does not enforce `d_min`.
13. **Truth range in Gazebo differs from visual range by 1-2 m** (SITL uses a spherical earth while the project uses WGS84). At close range, trust bbox geometry.
14. **Performance:** `plan()` may run ~36 times/s (once per detection). Keep execution under a few ms; Jetson is ~3-5x slower than a desktop PC (`VisualFollow` takes 0.38 ms/bbox and 0.54 ms/plan on PC).
15. **Tested on `straight_long` only.** Turning targets, wind, and real hardware remain untested.

---------------------------------------------------------------------------------------------------------------------------

## 6. Quick Tuning of Built-in Behaviors

- **VisualFollow:** fields of `VisualFollowConfig` in `core/visual_follow.py`. A/B test on Gazebo without editing code:

  ```bash
  DRONE_CHASE_VF="k_log=0.5,close_rate_frac=0.3" bash scripts/run_all.sh --vehicle ksisr --auto
  DRONE_CHASE_DROP_DET="25:27" bash scripts/run_all.sh --vehicle ksisr --auto   # drop bboxes 25-27 s after behavior starts
  ```

  Key parameters:

  | Parameter | Default | Effect |
  |---|---|---|
  | `close_rate_frac` | 0.2 | zoom-in closing speed |
  | `sigma_ln` | 0.06 | 0.15 is smoother but less responsive to hard target braking |
  | `k_yaw_i` | 0.3 | bbox-offset integral into yaw |
  | `k_z` | 0.5 | altitude channel gain |
  | `v_close_max` / `v_back_max` | 8 / 6 m/s | max closing / backing speed |

- **TailChase (LAST_PHASE):** `TailChaseConfig` in `last_phase_guidance/tail_chase.py`, e.g., `a_max_mps2`, `lost_timeout_s`, `max_duration_s`.

---------------------------------------------------------------------------------------------------------------------------

## 7. Example: Heading- and Altitude-Hold Acceleration Mode (`SimpleFollowConfig(accel=True)`)

Factory: `user_behaviors.simple_follow:make_simple_follow_accel`. A two-state machine switching between CENTER and ACCEL.

- **Enter ACCEL** when all three conditions hold:
  - horizontal and vertical bbox center error < `accel_enter_deg` (1°) continuously for `accel_hold_s` (0.3 s);
  - drone is farther than the follow point: `ρ > 1.3·ρ*`;
  - sufficient braking margin remains, and `accel_cooldown_s` (2 s) has elapsed since the previous exit.

  On entry, lock yaw, altitude, and the **current flight heading**.
- **During ACCEL:**
  - hold yaw fixed;
  - ramp acceleration along flight heading at jerk `j_accel` (1 m/s³) up to `a_accel` (2 m/s²), tapering smoothly near `v_accel_goal` (20 m/s);
  - hold altitude with `v_z = k_z·(z_hold - z)`.
- **Exit** when any of the following occurs:
  - horizontal bbox offset exceeds `accel_exit_deg` (3°);
  - bbox is lost;
  - `ρ - ρ* <= v_c²/(2·accel_brake) + v_c·accel_react_s` (time to brake and settle at the follow point, where `v_c` is closing speed relative to the target).

Onscreen Gazebo results (`straight_long`, 14 m/s, Zoom 3% -> 1.5% -> 3%):

| Trigger | Speed (m/s) | Range (m) | Altitude Δ | Yaw Δ | Horiz. offset | After exit |
|---|---|---|---|---|---|---|
| 1 | 17.6 -> 19.5 | 31.7 -> 23.0 | 0.03 m | 0.21° | <= 9 px | braked to 13 m, no overshoot |
| 2 | 14.7 -> 17.9 | 21.7 -> 16.4 | 0.00 m | 0.30° | <= 13 px | braked to 11 m, no overshoot |

Key lessons from this example (applicable to all behaviors):

1. **Do not derive travel direction from COMMANDED yaw.** True FC yaw lags commanded yaw by ~3° in Gazebo. Accelerating along `(cos, sin)` of commanded yaw causes crabbing and drifts the bbox out of center within ~2 s.
2. **Do not snap velocity direction on mode entry.** Accelerating along the line-of-sight vector when laterally offset (e.g., 2.4 m at 24 m -> 5.8° off heading) demands abrupt lateral acceleration, rolling the body and shifting the image by 3°, immediately triggering exit. Accelerating along the current flight heading avoids lateral acceleration.
3. **Include an integral yaw term (`k_yaw_i`).** Without it, a steady ~100 px bbox offset prevents ever satisfying the centering condition to enter ACCEL. Freeze the integrator during ACCEL while yaw is intentionally held.

Limitation: while yaw is held fixed, the bbox drifts if the target's velocity vector is not parallel to the drone's (bearing changes with range). The 3° exit threshold returns the drone to centering mode. Turning targets have not been tested.
