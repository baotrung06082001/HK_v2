# drone_chase simulation environment. Usage:  source scripts/sim_setup/env.sh
# Does not modify ~/.bashrc; applies only to the current shell.
source /opt/ros/humble/setup.bash

export ARDUPILOT_HOME="${ARDUPILOT_HOME:-$HOME/ardupilot}"
export ARDUPILOT_GZ_HOME="${ARDUPILOT_GZ_HOME:-$HOME/ardupilot_gazebo}"
export PATH="$ARDUPILOT_HOME/Tools/autotest:$HOME/venv-ardupilot/bin:$PATH"

# ArduPilot plugins + models for Gazebo Harmonic
export GZ_VERSION=harmonic
# Project system plugins (KsisrPropulsion: KSISR thrust/drag; GimbalLevel: camera pitch gimbal) — built via scripts/sim_setup/build_plugins.sh
export GZ_SIM_SYSTEM_PLUGIN_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/sim/gazebo/plugins/build:$ARDUPILOT_GZ_HOME/build${GZ_SIM_SYSTEM_PLUGIN_PATH:+:$GZ_SIM_SYSTEM_PLUGIN_PATH}"
# Project GUI plugins (ChaseCamera: locks Gazebo viewport camera behind entity during Follow)
export GZ_GUI_PLUGIN_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/sim/gazebo/plugins/build${GZ_GUI_PLUGIN_PATH:+:$GZ_GUI_PLUGIN_PATH}"
# Optional DRONE_CHASE_MODEL_DIR (run_chase_sim.sh --model-dir): generated parametric models precede repo models;
# handled here because run_gz_sitl.sh re-sources this file.
export GZ_SIM_RESOURCE_PATH="${DRONE_CHASE_MODEL_DIR:+$DRONE_CHASE_MODEL_DIR:}$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/sim/gazebo/models:$ARDUPILOT_GZ_HOME/models:$ARDUPILOT_GZ_HOME/worlds${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"

# Project ROS 2 workspace (if built)
_DC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Fast DDS: 64 MB shared memory so 1440x1080 camera images (4.7 MB) cross ros_gz_bridge at full 60.3 Hz
# (default 512 KB falls back to UDP and drops frames to ~30 Hz). Overridable via FASTRTPS_DEFAULT_PROFILES_FILE.
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$_DC_ROOT/scripts/sim_setup/fastdds_shm.xml}"
[ -f "$_DC_ROOT/ros2_ws/install/setup.bash" ] && source "$_DC_ROOT/ros2_ws/install/setup.bash"
unset _DC_ROOT
