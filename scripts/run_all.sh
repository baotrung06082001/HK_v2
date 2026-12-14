#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Project-owned processes only: SITL arducopter, MAVROS, ros2_nodes, and gz sim whose
# GZ_SIM_RESOURCE_PATH references this repo's sim/gazebo/models (leaves unrelated Gazebo sessions untouched).
leftovers() {
  pgrep -f "build/sitl/bin/[a]rducopter|[m]avros_node|ros2_nodes\.[a-z_]*node|ros2_nodes\.[c]hase_monitor" || true
  for pid in $(pgrep -f "^gz sim" || true); do
    tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -q "^GZ_SIM_RESOURCE_PATH=.*$ROOT/sim/gazebo/models" && echo "$pid"
  done
  return 0
}
PIDS=$(leftovers | sort -u | tr '\n' ' ')
if [ -n "${PIDS// /}" ]; then
  echo "[run_all] cleaning up leftover simulation processes: $PIDS"
  kill -TERM $PIDS 2>/dev/null || true
  for _ in $(seq 20); do [ -z "$(leftovers)" ] && break; sleep 0.5; done
  PIDS=$(leftovers | tr '\n' ' '); [ -n "${PIDS// /}" ] && kill -KILL $PIDS 2>/dev/null || true
fi

# Auto camera pitch compensates forward body pitch (e.g. KSISR pitches ~25-28 deg at 14-15 m/s);
# override manually with --param planner.cam_tilt_deg=-15 (tilt = -pitch).
AUTO=()
ARGS=()
for a in "$@"; do
  case "$a" in
    --auto) AUTO=(--gazebo --gz-go-after 3 --gz-resume-after 5) ;;
    *) ARGS+=("$a") ;;
  esac
done
exec bash "$ROOT/scripts/run_gui.sh" --no-splash \
  --scenario straight_long --seed 1 \
  --target 1000,0,100,180,14 \
  --param planner.offset_h_m=0 \
  "${AUTO[@]}" "${ARGS[@]}"
