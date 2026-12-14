#!/usr/bin/env bash
# Launch Gazebo Harmonic + ArduCopter 4.6.2 SITL (+ optional MAVROS).
#   bash scripts/sim_setup/run_gz_sitl.sh [--headless] [--no-mavros] [--world iris_runway.sdf|path/to/world.sdf]
#        [--home lat,lon,alt_amsl,yaw_deg] [--params extra.parm]
# GUI mode: loads ChaseCamera plugin — Follow locks camera CHASE_CAM_DRONE_DIST (20) / CHASE_CAM_TARGET_DIST (20) m
#   behind heading at CHASE_CAM_ELEV_DEG (15) deg elevation; scroll wheel adjusts distance.
# SITL MAVLink ports: SERIAL0 -> udp 127.0.0.1:14550 (MAVROS listens on udp://:14550@),
#   SERIAL1 tcp:5762 and SERIAL2 tcp:5763 (GCS/pymavlink/MAVProxy). SERIAL0 uses UDP so SITL does not block on TCP connect.
# Ctrl+C stops all processes. Logs in $LOG_DIR (default /tmp/drone_chase_sim).
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
set -u

HEADLESS=0; MAVROS=1; WORLD=iris_runway.sdf; SITL_HOME=""; EXTRA_PARAMS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --headless) HEADLESS=1 ;;
    --no-mavros) MAVROS=0 ;;
    --world) WORLD="$2"; shift ;;
    --home) SITL_HOME="$2"; shift ;;
    --params) EXTRA_PARAMS="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac; shift
done

LOG_DIR="${LOG_DIR:-/tmp/drone_chase_sim}"; mkdir -p "$LOG_DIR"
PIDS=()
# Each process runs under setsid (dedicated process group) so TERM/KILL reaches all children (gz server/gui, ros2 launch + mavros_node).
# Wait up to 5 s for graceful shutdown (SITL ignores TERM and is killed afterwards).
cleanup() {
  trap - EXIT INT TERM
  for p in "${PIDS[@]}"; do kill -TERM -- "-$p" 2>/dev/null || true; done
  for _ in $(seq 1 50); do
    alive=0; for p in "${PIDS[@]}"; do kill -0 -- "-$p" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break; sleep 0.1
  done
  for p in "${PIDS[@]}"; do kill -KILL -- "-$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

GZ_ARGS=(-r -v2 "$WORLD"); [ "$HEADLESS" = 1 ] && GZ_ARGS=(-s --headless-rendering "${GZ_ARGS[@]}")
if [ "$HEADLESS" = 0 ]; then   # Gazebo GUI: attach ChaseCamera plugin (20 m chase view for drone / Target)
  GUI_CFG="$LOG_DIR/gui_chase.config"
  if python3 "$HERE/chase_gui_config.py" "$GUI_CFG" --drone-dist "${CHASE_CAM_DRONE_DIST:-20}" \
       --target-dist "${CHASE_CAM_TARGET_DIST:-20}" --elev-deg "${CHASE_CAM_ELEV_DEG:-15}" 2> "$LOG_DIR/gui_config.log"; then
    GZ_ARGS+=(--gui-config "$GUI_CFG")
  else
    echo "failed to generate $GUI_CFG (see $LOG_DIR/gui_config.log) -> using default Gazebo GUI" >&2
  fi
fi
setsid gz sim "${GZ_ARGS[@]}" > "$LOG_DIR/gz.log" 2>&1 & PIDS+=($!)
echo "gazebo pid ${PIDS[-1]} (log $LOG_DIR/gz.log)"

DEFAULTS="$ARDUPILOT_HOME/Tools/autotest/default_params/copter.parm,$ARDUPILOT_HOME/Tools/autotest/default_params/gazebo-iris.parm"
[ -n "$EXTRA_PARAMS" ] && DEFAULTS="$DEFAULTS,$(realpath "$EXTRA_PARAMS")"
HOME_ARGS=(); [ -n "$SITL_HOME" ] && HOME_ARGS=(--home "$SITL_HOME")

# SITL reads eeprom.bin from cwd -> run in LOG_DIR with -w (wipe) for clean parameters every launch.
setsid bash -c 'cd "$0" && exec "$@"' "$LOG_DIR" "$ARDUPILOT_HOME/build/sitl/bin/arducopter" --model JSON --speedup 1 -I0 -w --serial0 udpclient:127.0.0.1:14550 \
    --defaults "$DEFAULTS" "${HOME_ARGS[@]}" \
    > "$LOG_DIR/sitl.log" 2>&1 & PIDS+=($!)
echo "sitl pid ${PIDS[-1]} (log $LOG_DIR/sitl.log)"

if [ "$MAVROS" = 1 ]; then
  setsid ros2 launch mavros apm.launch fcu_url:=udp://:14550@ tgt_system:=1 namespace:=mavros > "$LOG_DIR/mavros.log" 2>&1 & PIDS+=($!)
  echo "mavros pid ${PIDS[-1]} (log $LOG_DIR/mavros.log)"
fi

echo "Running. Press Ctrl+C to stop."
wait
