# Simulation Environment: ROS 2 Humble + Gazebo Harmonic + ArduCopter 4.6.2 SITL + MAVROS

_Verified on Ubuntu 22.04 x86_64._

## Components
| Component | Path / Version |
|---|---|
| ROS 2 Humble | `/opt/ros/humble` (`ros-base` + `ros_gz` Harmonic + MAVROS 2.17 + RViz2) |
| Gazebo | Harmonic, `gz-sim` 8.15 |
| ArduPilot | `~/ardupilot`, tag `Copter-4.6.2`, `sitl` build (`build/sitl/bin/arducopter`) |
| Python for ArduPilot | `~/venv-ardupilot` (`--system-site-packages`; `pymavlink`, `MAVProxy`, `empy` 3.3.4) — separate from project `.venv` |
| Gazebo Plugin | `~/ardupilot_gazebo` (built with `GZ_VERSION=harmonic`), world `iris_runway.sdf` |

## Fresh Installation
```bash
sudo bash scripts/sim_setup/install_system_deps.sh          # apt packages (requires sudo)
git clone --recurse-submodules --shallow-submodules -b Copter-4.6.2 --depth 1 \
    https://github.com/ArduPilot/ardupilot.git ~/ardupilot
python3 -m venv --system-site-packages ~/venv-ardupilot
~/venv-ardupilot/bin/pip install future lxml pymavlink pyserial MAVProxy geocoder empy==3.3.4 ptyprocess dronecan pexpect
(cd ~/ardupilot && source ~/venv-ardupilot/bin/activate && ./waf configure --board sitl && ./waf copter)
git clone --depth 1 https://github.com/ArduPilot/ardupilot_gazebo.git ~/ardupilot_gazebo
(cd ~/ardupilot_gazebo && mkdir -p build && cd build && GZ_VERSION=harmonic cmake .. -DCMAKE_BUILD_TYPE=RelWithDebInfo && make -j)
```

## Running Base Stack
```bash
source scripts/sim_setup/env.sh                    # ROS + Gazebo plugin/model paths (does not edit ~/.bashrc)
bash scripts/sim_setup/run_gz_sitl.sh              # Gazebo GUI + SITL + MAVROS; Ctrl+C stops all
bash scripts/sim_setup/run_gz_sitl.sh --headless   # headless
bash scripts/sim_setup/e2e_check.sh                # automated check, prints "E2E OK"
```
Ports: SITL `SERIAL0` -> UDP `127.0.0.1:14550` (MAVROS `fcu_url=udp://:14550@`, namespace `/mavros`);
`tcp:5762`, `tcp:5763` for GCS / `pymavlink` / `MAVProxy` (`mavproxy.py --master tcp:127.0.0.1:5762`).
Logs: `$LOG_DIR` (default `/tmp/drone_chase_sim`). SITL launches with `-w` (wipe parameters) and `copter.parm,gazebo-iris.parm`.

## Integration Notes
- SITL blocks waiting for TCP on `SERIAL0` at startup -> configure `SERIAL0` as `udpclient` for MAVROS.
- MAVROS 2.17 `apm.launch` defaults to an empty namespace -> pass `namespace:=mavros`.
- ArduPilot only emits data streams when requested -> call `/mavros/set_stream_rate` (or set `SR0_*`).
- `/mavros/local_position/pose` is ENU (REP-103), matching internal conventions, but anchored at the FCU's EKF origin rather than the project Origin (ISAC station foot) -> `vehicle_interface` converts via GPS/`core.geo`.
- Default SITL home is CMAC (Canberra); override with `--home lat,lon,alt,yaw`.
- The `ros2` daemon can occasionally serve stale empty caches -> `ros2 daemon stop; ros2 daemon start` or pass `--no-daemon`.

## Verified Checks
- `scripts/sim_setup/sitl_smoke.py` (`pymavlink`, SITL without Gazebo): firmware 4.6.2, GUIDED, arm, takeoff 10 m, LAND.
- `e2e_check.sh` (headless Gazebo): MAVROS connected; GUIDED -> arm -> takeoff (`z = 9.54 m`) -> ENU setpoint `(20, 10, 10)` reached within 1 m -> LAND; Iris reaches ~9.7 m in Gazebo; clean shutdown with no leftover processes.
- `pytest tests/test_sim_setup.py` (live E2E when `DRONE_CHASE_E2E=1`).

## Full Chase Simulation
```bash
bash scripts/sim_setup/run_chase_sim.sh                          # Gazebo GUI; auto Let's go 8 s after drone ready
bash scripts/sim_setup/run_chase_sim.sh --headless --run-after-go 60      # run 60 s after Go, print SUMMARY, stop
bash scripts/sim_setup/run_chase_sim.sh --go-after -1 --rviz     # manual Go: ros2 service call /chase/go std_srvs/srv/Trigger
bash scripts/sim_setup/run_chase_sim.sh --closed-loop --scenario long_urban -- -p planner.offset_dx_m:=-20.0   # default: open-loop
```
- World `sim/gazebo/worlds/chase.sdf`: `<spherical_coordinates>` matches `configs/origin.json` (checked by script), world frame = project ENU
  (origin = ISAC station foot, 15 m mast), 6 km terrain, East-aligned road, kinematic red car, Iris at ENU `(5, 5)`.
- **SITL home = Origin**, not drone spawn: SITL JSON treats Gazebo coordinates as offsets from home (`SIM_JSON.cpp`), so drone GPS = Origin + Gazebo position (spawning at `(5, 5)` maps to ENU `(5.0, 5.0)`).
- Extra FCU parameters: `sim/gazebo/chase_sitl.parm` (`WPNAV`/`PSC`/`ANGLE_MAX` wider than planner bounds).
- Clock: `ros_gz_bridge` bridges `/clock`; all nodes use `use_sim_time:=true`; ISAC messages use `clock="SIM"` in ROS seconds.
- Default target scenario (`scenario_node`): `straight_long`, starting at ENU `(400, 0, 0)`, `ψ = 180°` (toward station), capped at 8 m/s; target waits until drone is READY. Planner defaults to `standard` preset (`PlannerParams()`: 12 m behind, 15 m above, 45° downward camera).
- Outputs written to `$LOG_DIR/chase_summary.json` and `chase_monitor.csv` (every 0.1 s).
- **Body-fixed camera:** `sim/gazebo/models/iris_fixed_cam` wraps `iris_with_ardupilot` plus a fixed `cam_link` pitched down 45°, FOV `90°×60°` (`1248×720`, 15 Hz) matching `PlannerParams` (`test_fixed_camera_model_matches_planner_params`). Gazebo `/chase/camera/image` bridges to ROS `/chase/camera/image` (`sensor_msgs/Image` `rgb8`). Headless mode runs `gz sim -s --headless-rendering` (EGL). `chase_monitor` detects the red target (`eval_core.detect_red_blob`), compares with geometric FOV, and saves `camera_*.png` every 5 s.

Known integration nuances:
- `/mavros/global_position/global` reports ELLIPSOID altitude (MAVROS adds EGM96 geoid, `≈ 25.1 m` at Origin), while `VFR_HUD` reports AMSL. Samples before EKF origin lock (`lat/lon = 0`, geoid `≈ 17.2 m`) are discarded.
- MAVROS 2 lacks `gp_vel`; velocity comes from `/mavros/local_position/velocity_local`. Without velocity feedback, the planner replans from `v = 0` each cycle and never accelerates properly.
- `setpoint_raw/global` (`FRAME_GLOBAL_INT`) passes AMSL directly and converts ENU velocity/acceleration/yaw to NED, but ArduCopter 4.6 ignores acceleration feedforward (`set_destination_posvel`). Therefore commands use `setpoint_raw/local` (`LOCAL_NED`) with the stationary-calibrated EKF origin (`CONVENTIONS §6`).
- Gazebo GUI + RViz (`run_chase_sim.sh --rviz`): Gazebo camera tracks the drone (`/gui/follow`, offset `(-30, 0, 15)`); RViz displays camera image and car/prediction/plan paths with static TF `chase_enu -> chase_isac_station`. Typical GUI run: arrival ~19.5 s, median follow error 1.69 m (p95 1.90 m), target in frame 99.8% post-arrival.

## Launching from Drone Chase GUI
```bash
bash scripts/run_gui.sh        # GUI + ROS 2; "Gazebo" tab -> Start Gazebo simulation; click "Let's go"
```
The GUI builds the `run_chase_sim.sh` command from its active scenario and parameters (`gui/gazebo_launch.py`, see `gui/README.md`) and generates a model copy with the configured `cam_tilt_deg`/FOV (`sim/gazebo_model.py`, `--model-dir` -> `DRONE_CHASE_MODEL_DIR`, prepended to `GZ_SIM_RESOURCE_PATH` even when `run_gz_sitl.sh` re-sources `env.sh`).
Pitch gimbal (enabled by default, `planner.cam_gimbal`): generated models add a `+y` revolute `cam_joint` and `drone_chase::GimbalLevel` (`sim/gazebo/plugins/GimbalLevel.cc`, built via `build_plugins.sh`; auto-built by `run_chase_sim.sh` if missing) to hold optical-axis pitch `cam_tilt_deg` relative to the horizontal plane; logs `GIMBAL ...` every 1 s in `$LOG_DIR/gz.log`.
Manual runs without `--model-dir` auto-generate a model matching `PlannerParams()` (plus any `-p planner.cam_*:=` flags after `--`) under `$LOG_DIR/models`.
Gazebo safety floor: `U >= 3 m` and `>= target + 3 m`.
E2E test: `DRONE_CHASE_E2E=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_gui_gazebo.py -k e2e` (requires `source scripts/sim_setup/env.sh`; disabling pytest plugin autoload avoids missing `lark` in `.venv`).

One-command launcher (opens GUI ready to run, cleaning leftover project processes first):
```bash
bash scripts/run_all.sh [--vehicle ksisr] [--gz-window] [--rviz] [--go-dist 300]
```
GUI workflow: Source -> Generate & load scenario; configure Setup (target), Q·R, Drone; Gazebo tab -> Start (drone takes off to start point, camera starts, target runs). The drone departs when clicking "Let's go" OR when the EKF-estimated target enters the Base-distance trigger entered below "Let's go" (blank = manual only). On arrival, Gazebo pauses; clicking "Resume following" runs +10 s then stops.
Automated run (testing/demo): `bash scripts/run_all.sh --auto [--gz-stop-after 120 --quit-on-stop]` (auto Start, Let's go 3 s after EKF lock, Resume after 5 s).
Arguments forward to `python -m gui` (`--gazebo`, `--gz-go-after`, `--gz-stop-after`, `--quit-on-stop`, `--gz-log-dir`, `--target E,N,U[,ψ[,v]]`, `--param PATH=VALUE`); later flags override defaults. `run_all.sh` cleans only project-owned processes (SITL, MAVROS, `ros2_nodes`, and `gz sim` using the repo's `GZ_SIM_RESOURCE_PATH`).
`run_chase_sim.sh` isolates Gazebo with `GZ_PARTITION=drone_chase` so other running `gz sim` instances cannot mix `/clock` messages. Inspect stack topics with `GZ_PARTITION=drone_chase gz topic -l`.

## KSISR Drone (3.5 kg FPV Quad, TWR 5.5, CdA 0.10 m², Measured `v_max` 47.5 m/s)
```bash
bash scripts/sim_setup/build_plugins.sh             # build KsisrPropulsion plugin once (needs libgz-sim8-dev)
.venv/bin/python -m sim.gazebo_vehicle              # regenerate model + ksisr_sitl.parm after changing KsisrSpec
bash scripts/run_all.sh --vehicle ksisr --gz-window  # GUI + Gazebo with KSISR
bash scripts/sim_setup/run_chase_sim.sh --vehicle ksisr --rviz
/usr/bin/python3 scripts/sim_setup/vehicle_check.py --url tcp:127.0.0.1:5762   # measure hover/TWR/speed (stack without chase)
```
`vehicle_check.py` requires system Python `pymavlink` (not installed in `.venv`) and `sysid 255` (`SYSID_MYGCS`) so RC overrides are accepted.

## Not Yet Verified
- Camera effects: lens distortion, sensor noise, motion blur, rolling shutter, image latency; closed-loop visual control beyond evaluation.
- Custom ROS messages replacing JSON; Jetson deployment; real hardware ISAC-drone clock skew.
