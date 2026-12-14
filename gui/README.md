# gui/ — PySide6 + matplotlib Interface (2D & 3D)

The GUI only delegates to `core/` and `sim/`; all estimation, prediction, and planning algorithms live in `core/`.

## Running

Run commands from the repository root:

```bash
pip install -r requirements-gui.txt              # PySide6, matplotlib, and core deps
PYTHONPATH=. python3 -m gui                      # default startup scenario (straight_long, seed 7)
PYTHONPATH=. python3 -m gui --scenario long_urban --seed 3 --autostart
PYTHONPATH=. python3 -m gui --dataset data/s_curve_meta.json          # includes ground truth for comparison
PYTHONPATH=. python3 -m gui --dataset data/aircraft_meta.json         # aerial target (90–255 m altitude; open 3D view)
PYTHONPATH=. python3 -m gui --dataset data/bird_meta.json             # aerial target (20–80 m altitude)
PYTHONPATH=. python3 -m gui --dataset data/aircraft_meta.json --shot out3d.png --shot-t 70 --shot-tab 3d
PYTHONPATH=. python3 -m gui --meas data/straight_meas.csv [--truth data/straight_truth.csv]
PYTHONPATH=. python3 -m gui --scenario s_curve --shot out.png --shot-t 18   # headless screenshot (QT_QPA_PLATFORM=offscreen)
PYTHONPATH=. python3 -m gui --scenario long_circle --seed 3 --go-at 30 --autostart   # auto-trigger "Let's go" at t = 30 s
python3 -m pytest tests/test_gui_session.py tests/test_gui_smoke.py tests/test_gui_3d.py tests/test_planner_stub.py
```

## Drone Camera & Gazebo/SITL Integration

```bash
bash scripts/run_gui.sh                          # launch GUI with ROS 2 + Gazebo environment sourced
bash scripts/run_all.sh                          # clean up and launch GUI ready for Gazebo (--auto starts immediately)
bash scripts/run_all.sh --vehicle ksisr          # use KSISR (FPV 3.5 kg, TWR 5.5) instead of iris
```

* **Distance-based Auto Let's go:** The "Auto Let's go <= ... m of Base" field beneath the Let's go button (internal GUI and Gazebo) triggers Let's go once per run when the EKF-estimated horizontal distance to Base is <= D (empty = manual only; CLI: `--go-dist D`).
* **Breakpoint pause at the follow point:** When the drone reaches the follow point (predicted target + offset, velocity matched), Gazebo pauses (lockstep SITL and `/clock` ROS nodes pause together). Pressing **Resume following** continues the post-approach behavior (`--gz-resume-after S` resumes automatically after S wall seconds; `--gz-follow-s` sets an optional sim-time limit before pausing again). Note that MAVROS may temporarily report link loss if paused longer than 10 s and reconnects on resume.
* **Right-hand panel:** Defaults to the live Gazebo drone camera feed (`/chase/camera/image`); **Show tables / Show camera** switches to the 120-row prediction table, drone plan table, and measurement log. Without Gazebo running, the camera pane stays empty.
* **Start Gazebo:** Launches the currently loaded scenario, seed, ISAC link config, target start/heading/speed cap, tracker Q/R, drone/planner settings, and duration on Gazebo + ArduCopter SITL + ROS 2 (`gui/gazebo_launch.py` -> `scripts/sim_setup/run_chase_sim.sh`). The camera model is generated to match the Drone tab `cam_tilt_deg` and FOV. The 2D/3D maps, dashboard, mission bar, and tables display live ROS topics (`gui/ros_live.py`), and **Let's go** calls `/chase/go`. Parameter tabs and Reset are locked while running; **Stop** shuts down Gazebo/SITL/MAVROS/ROS nodes (~5–20 s).
* **Options:** Gazebo GUI window, RViz, and **SITL measured vehicle dynamics** (on by default: overrides velocity/accel/tilt/drag to measured SITL limits for `iris` or `ksisr` while keeping offsets, camera, horizon, and `d_min` from the Drone tab). Real-vehicle link delay `tau_link_s` uses `PlannerParams()` defaults (whereas the ideal internal simulation uses `tau = 0`).
* **Constraints:** The GUI Origin must match `configs/origin.json` (used by the Gazebo world and SITL home); only one SITL instance can run at a time. Logs, CSVs, and camera snapshots are written to `/tmp/drone_chase_gui_sim` (override with `--gz-log-dir`).
* **Differences from internal simulation:** Runs in real time (no seeking/speedup); uncertainty ellipses over ROS use diagonal covariance from marginal sigmas (no E–N cross-correlation); per-message NIS/gating status is omitted in the live measurement log.

## Mission Phases (`core/mission.py`)

1. **Tracking:** The EKF ingests ISAC measurements continuously and updates the 60 s prediction table at 10 Hz while the drone waits at its start position (blue plan is a preview).
2. **Let's go:** Enabled once the EKF initializes. In open-loop mode (default), the prediction table and current estimate freeze and incoming measurements are ignored (`msgs ignored`), while the planner replans at 1–2 Hz against the frozen prediction (with `safe_dist_m` enforced against the predicted target).
3. **Hover:** Entered when a terminal behavior finishes or the frozen prediction ends without extrapolation; the drone brakes within acceleration limits and holds position. **Reset** returns to step 1.

When ground truth is available, the HUD reports distance to the true target (current/min) and camera FOV coverage (evaluation only; unavailable to the drone). EKF/predictor parameters are locked after Let's go (applied after Reset), while planner parameters remain editable. Seeking deterministically replays the Let's go event.

**Physical limits:** A slower drone starting behind a fast target cannot catch up, and open-loop prediction diverges when a driver changes maneuvers unexpectedly. Place the drone ahead of the target or use a faster vehicle preset when needed.

## Automatic Motion Model Selection (`Q · R` tab)

The GUI runs `model: auto`: parallel CV, CA, and CTRV EKFs maintain mode probabilities `mu` (in per-mille bars) updated from innovation likelihoods. The active model is chosen by `argmax mu` with hysteresis and significance checks on turn rate and longitudinal acceleration, while noisy turn-rate/acceleration estimates shrink toward zero during 60 s prediction.

## Plan Horizon Synchronization

The displayed drone plan is clipped to `t_ref + H` to match the prediction uncertainty horizon (`Draw uncertainty up to` in the Display tab). When the planner horizon (default 15 s) is shorter than `H`, a dashed blue **follow reference** (predicted target + offset) extends the visualization up to `H`.

## Mission Dashboard (`gui/dashboard.py`)

* **FLIGHT TIME** (red): elapsed time since Let's go (`mm:ss.s`).
* **TIME TO FOLLOW** (red): elapsed time from Let's go until the drone first reaches the follow point (`target + offset`, within planner capture tolerances). The primary value tracks the predicted target (or remaining distance before arrival); the subtitle tracks the true target when ground truth is present.
* **TARGET TO BASE (2D)** (horizontal 2D distance ignoring altitude) and **TARGET SPEED**: Base is the ISAC base station (ENU origin). Before Let's go (red), values come from the latest raw ISAC measurement; after Let's go (blue), values show ground truth for evaluation (`—` when unavailable).

## Simulation Duration

Default duration is **120 s** (`0` / `auto` uses the scenario/source length; live manual and UDP sources are open-ended). Short simulated scenarios are extended with a straight constant-speed segment; longer scenarios stop early. The 2D/3D HUD displays current drone speed (3D, horizontal, vertical), and the drone defaults to starting at ENU `(5, 5, 5)`.

## Long-Range ISAC Config (GUI Default)

The GUI generates simulated measurements with `configs/link_long_range.yaml` (detection up to 3000 m, low-noise long-range ISAC profile). Choose an alternate link YAML from `Advanced -> Sources & I/O` (e.g., `configs/link_default.yaml` for ~800 m range).

## Drone Dynamics & SOCP Solver (`Drone` / `Dynamics` tab)

Horizontal limits follow `core.planner_api.effective_limits`:
`a_h <= min(a_max, g*tan(tilt), sqrt(T^2 - g^2)) * margin` and
`v <= min(v_max * margin, 0.97 * sqrt(g*tan(tilt)*margin / c_d))`.

* **Throttle controls:** *cruise throttle* scales cruise speed against drag-limited top speed; *peak throttle* (`plan_margin`) scales acceleration, tilt, thrust, and jerk limits during maneuvers.
* **SOCP solver:** Uses MOSEK when installed with a valid license (`~/mosek/mosek.lic`), otherwise falls back to Clarabel. Override via `DRONE_CHASE_SOLVER=MOSEK|CLARABEL PYTHONPATH=. python3 -m gui`.

## Setup Controls

* **Origin:** WGS84 lat/lon/alt AMSL. *Apply origin* rebuilds the ENU frame and reloads sim/CSV sources (preserving the drone's GPS position); *Save as default* writes `configs/origin.json`. Datasets (`_meta.json`) always keep their own Origin.
* **Target:** Optional start-position override in **GPS** (lat/lon/alt AMSL) or **ENU** (E/N/U m relative to Origin), synchronized via `GeoFrame`, plus heading `psi` (0 = East, 90 = North CCW) and **Max speed** cap (caps simulated speed and predictor sigma reach `v_max * h`).
* **Drone start & camera:** Configured in ENU (moves the waiting drone immediately before Let's go). Negative `h` (flying below the target) requires a negative `min clearance above target`. Camera pitch uses negative-down display (`pitch = -cam_tilt_deg`).

## Architecture

```
core/planner_api.py    PlannerParams, DroneState, CarState, PlanTable (+CSV GPS/NED & ENU), Planner ABC
core/planner_stub.py   StraightLineStubPlanner fallback when cvxpy is unavailable
core/mission.py        tracking/go/hover phases, FrozenTarget, ApproachLock, ArrivalDetector, brake_plan
gui/
  params.py            GuiSettings (immutable dataclass tree) and form ParamSpec tables
  sources.py           MeasurementSource ABC, BufferedSource (CSV/dataset/sim/manual), UdpJsonSource
  session.py           Session wiring source -> Tracker -> TrajectoryPredictor -> Planner (no Qt)
  snapshot.py          FrameSnapshot: immutable ENU frame payload for rendering and tables
  render.py            MapRenderer (2D): matplotlib artists, blitting, viewport management (no Qt)
  render3d.py          Map3DRenderer (3D mplot3d, E-N-Up): Line3D artists for blitting (no Qt)
  canvas.py            MapCanvas (2D) and View3DCanvas (3D, preset view buttons, 12 Hz throttle)
  tables.py            Qt table models (120-row prediction, drone plan, measurement log)
  panels.py            Control panels (signals only, no business logic)
  main_window.py       30 Hz QTimer loop: Session.advance -> snapshot -> canvas; 4 Hz UI/table updates
  app.py, __main__.py  CLI entry point
```

Data flow is unidirectional: `Source -> Session -> FrameSnapshot -> (Renderer | Table models)`. Renderers and tables have no dependency on the EKF or planner.

## Plot Conventions

| Element | Style |
|---|---|
| Target true path | **Red solid** (GT; when no GT is available, displays EKF estimated path as noted in legend) |
| Predicted trajectory | **Orange dashed** + uncertainty band (union of ellipses) + labeled ellipses at 5/10/20/30/60 s <= horizon |
| Drone trajectory | **Blue**: dark = approach, light = follow; thin light-blue flown trail |
| Target marker | Red circle (GT), orange diamond (estimate), black arrow = `v * 3 s` |
| Drone marker | Blue quadcopter icon rotated to ENU yaw `psi` |
| Ground-truth comparison | Translucent red future GT (60 s), red `x` markers at 5/10/30/60 s with dotted error lines and HUD error readouts |

2D axes are 1:1 ENU meters; lat/lon mode relabels ticks using linear local factors from `GeoFrame` (< 0.1 m error within 5 km).

## 3D View

* Axes: E, N, **Up** relative to Origin altitude (or AMSL in lat/lon mode). Vertical exaggeration defaults to `auto` (box height >= 35% of horizontal width) or a fixed factor in the Display tab; the active factor is printed in the HUD.
* Includes floor shadows (grey), vertical drop lines, horizontal ellipses at predicted altitudes, and `+-sigma_U` vertical error bars.
* Mouse: left-drag rotates, right-drag zooms; preset buttons (`Iso`, `Top`, `Side`, `Re-fit`) adjust the camera. Prediction segments outside the box are clipped.
* Altitude is estimated by an independent 1D CV filter (`AltitudeFilter`).

## Extension Points

* **New live sources (socket/ROS 2):** Subclass `BufferedSource` and call `push(Measurement)` from any thread (see `UdpJsonSource`).
  Example UDP datagram:
  `echo '{"t_meas_s":1.0,"lat_deg":36.6372,"lon_deg":127.4897,"vN_mps":0,"vE_mps":10,"sigN_m":2,"sigE_m":2}' | nc -u -w0 127.0.0.1 9870`
* **Custom planner:** Default is `SocpPlanner` (`core/planner.py`, requires `cvxpy` + `clarabel`). Subclass `core.planner_api.Planner` and assign `session.planner = MyPlanner()`. Planner exceptions are caught and shown in the HUD without crashing the GUI.
* **New motion model:** Add the model class to `core/models.py`, wire it in `TrackerConfig.make_model` and `AutoConfig.models`, and add labels/specs in `gui/params.py`.

## Performance Notes

Matplotlib with blitting is sufficient for single-target visualization (~21 ms full draw, ~9 ms blitted update in offscreen tests). Switching `render.py` + `canvas.py` to `pyqtgraph` is only needed if > 60 FPS, multi-target swarms, > 20k history points per curve, or real-time scrolling time-series plots are required (`FrameSnapshot` stays unchanged).

## Known Limitations

* The internal GUI drone follows plans ideally without SITL/Gazebo dynamics; Reset applies new start positions once a run has started.
* `seek` replays deterministically from `t0` (~0.5 s per 100 s of scenario) with 1 Hz prediction/planning during fast-forward.
* 3D rotation/zoom triggers a full redraw (~15–30 ms).
* Ground-truth comparison requires a dataset, simulated scenario, or loaded truth CSV.
* Prediction uncertainty grows to km scale at 30–60 s, so the uncertainty band defaults to +10 s at `1 sigma` (configurable in the Display tab).
