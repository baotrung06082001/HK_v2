# Drone Chase — Target Tracking, SOCP Trajectory Planning & Visual Interception

Autonomous counter-UAS interception and visual-following stack integrating multi-model EKF target tracking, convex (SOCP) trajectory planning, Direct Intercept (`DI_v1`), seamless dive-and-burn / under-the-intercept (`DnB` / `UtI` / `DnBR` / `UtR`) approaches, YOLOv8 + OC-SORT visual detection, a PySide6 tactical radar & 2D/3D GUI, and closed-loop Gazebo Harmonic + ArduCopter SITL + ROS 2 Humble simulation.

## Architecture

```text
core/                 Pure-Python EKF (CV/CA/CTRV/auto IMM), predictor, SOCP planner, Direct Intercept (DI_v1), mission & visual-follow logic
gui/                  PySide6 tactical radar PPI console, 2D/3D trajectory views, AI Detection weight selector, terrain & Gazebo/SITL launcher
sim/                  Target trajectory simulator, ISAC link model, procedural terrain & satellite map generator, live birds, Gazebo worlds, vehicle/target SDF models & C++ plugins
ros2_nodes/           ROS 2 Humble nodes (scenario, chase planner, vehicle interface via MAVROS, detector, monitor)
user_behaviors/       Post-approach terminal behaviors (default 3D PN terminal intercept: pn_interceptv3.py; template: simple_follow.py)
last_phase_guidance/  Visual PNG terminal guidance library (tail_chase.py, interceptor_guidance/)
Drone Detection/      YOLOv8s + SAHI + OC-SORT visual detector module and pre-trained production weights
configs/              Origin, tracker, ISAC link, and ground/aerial scenario YAML definitions
data/                 Sample recorded and synthetic datasets (ground & aerial targets)
scripts/              Official launchers (run_gui.sh, run_all.sh, live_birds.py) and Gazebo/SITL/ROS setup helpers (sim_setup/)
docs/                 Coordinate conventions, simulation setup guide, and custom behavior development guide
tests/                Unit and integration test suite
```

## Key Capabilities

- **Target Estimation & Prediction (`core/`):** Multi-model EKF (`CV`, `CA`, `CTRV`, and automatic mode-probability selection) plus 1D altitude filter, producing 60-second trajectories with anisotropic covariance matrices.
- **Trajectory Planning & Interception (`core/`):** Receding-horizon minimum-time/minimum-jerk SOCP planner (Clarabel or optional MOSEK), Direct Intercept (`DI_v1`) with recovery fallback, and seamless approach modes (`DnB`, `UtI`, `DnBR`, `UtR`) handing off cleanly to visual terminal guidance (`pn_interceptv3`).
- **Tactical Operator Console (`gui/`):** GPU-accelerated NTDS radar PPI display, 2D/3D trajectory visualization, KSISR camera HUD with FOV G-meter, mission/advanced tabs, scenario trajectory hover previews, procedural terrain themes, and selectable YOLO detector weights.
- **Visual Detection & Tracking (`Drone Detection/`):** YOLOv8s + optional SAHI + OC-SORT tracker with four included production weights (`all_v3t` bird-robust + tiny drones, `all_v3` bird-robust, `all_v2`/`all_v1` long-range no-bird baseline, and `original` Anti-UAV300).
- **Closed-Loop 3D Simulation (`sim/`, `ros2_nodes/`):** Gazebo Harmonic + ArduCopter 4.6.2 SITL + MAVROS + ROS 2 Humble with custom C++ plugins (`GimbalLevel`, `KsisrPropulsion`, `PropSpin`, `ChaseCamera`), procedural terrain / satellite imagery / military base scenes, and optional live bird flocks.

## System Requirements

- **OS:** Ubuntu 22.04 LTS (Python 3.10+)
- **ROS 2:** Humble (`ros-humble-desktop`, `mavros`, `ros_gz_bridge`, `cv_bridge`)
- **Simulator:** Gazebo Harmonic (`gz-sim8`), ArduPilot SITL (`~/ardupilot`), and `ardupilot_gazebo` plugin
- **Optimization Solver:** `clarabel` (open-source, installed by default) or optional commercial **MOSEK** (place license at `~/mosek/mosek.lic` for faster SOCP solves)
- **GPU (optional, recommended for detector & radar UI):** NVIDIA CUDA GPU for YOLOv8 + SAHI

System packages for Gazebo/ROS simulation can be installed via `sudo bash scripts/sim_setup/install_system_deps.sh`.

## Setup

### 1. Main Virtual Environment (`.venv`)

Create the root virtual environment with `--system-site-packages` so ROS 2 Python packages (`rclpy`, `mavros_msgs`, etc.) remain accessible:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements-gui.txt
```

*(Optional)* For MOSEK acceleration: `.venv/bin/pip install "Mosek>=10"` and place your license at `~/mosek/mosek.lic`.

### 2. Detector Virtual Environment (`Drone Detection/.venv`)

Create a separate virtual environment for the YOLO + OC-SORT detector (also with `--system-site-packages` to preserve ROS 2 `cv_bridge` and system OpenCV/GStreamer):

```bash
python3.10 -m venv --system-site-packages "Drone Detection/.venv"
"Drone Detection/.venv/bin/pip" install -U pip
# Install CUDA-enabled PyTorch matching your GPU driver first if using --compute gpu
"Drone Detection/.venv/bin/pip" install -r "Drone Detection/requirements.txt"
# If pip installed a wheel that conflicts with system cv_bridge/GStreamer:
# "Drone Detection/.venv/bin/pip" uninstall -y opencv-python opencv-python-headless
```

### 3. Build Gazebo C++ Plugins

Build the custom Gazebo plugins (`GimbalLevel`, `KsisrPropulsion`, `PropSpin`, `ChaseCamera`):

```bash
bash scripts/sim_setup/build_plugins.sh
```

## Running

### Internal Simulation GUI Only

```bash
bash scripts/run_gui.sh
```

### Full Simulation (GUI + Gazebo + ArduPilot SITL + ROS 2 + Detector)

```bash
bash scripts/run_all.sh
```

Common options:

```bash
bash scripts/run_all.sh --vehicle ksisr                         # Use KSISR interceptor (default)
bash scripts/run_all.sh --vehicle iris                          # Use Iris quadcopter
bash scripts/run_all.sh --gz-window                             # Open Gazebo 3D window alongside GUI
bash scripts/run_all.sh --detect-weights all_v3t_bestoverall    # Select detector weights preset
bash scripts/run_all.sh --auto                                  # Auto-start Gazebo, trigger Go, and resume at breakpoint
```

## Verification & Documentation

- [TESTING.md](TESTING.md) — Test suite commands and troubleshooting
- [docs/CONVENTIONS.md](docs/CONVENTIONS.md) — Coordinate frames, units, camera/gimbal geometry, and altitude datum
- [docs/SIM_SETUP.md](docs/SIM_SETUP.md) — ROS 2 Humble + Gazebo Harmonic + ArduCopter SITL installation and run guide
- [docs/BEHAVIOR_GUIDE.md](docs/BEHAVIOR_GUIDE.md) — Implementing custom post-approach behaviors
- [core/README.md](core/README.md) — EKF, predictor, and SOCP planner APIs
- [gui/README.md](gui/README.md) — GUI options, radar console, mission phases, and Gazebo/SITL integration
- [ros2_nodes/README.md](ros2_nodes/README.md) — ROS 2 topic/service graph and node overview
- [sim/README.md](sim/README.md) — Scenario simulator, ISAC link model, and MATLAB CSV import
- [Drone Detection/README.md](Drone%20Detection/README.md) — Standalone detector CLI, weights, and Python API
