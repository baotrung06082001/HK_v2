#!/usr/bin/env bash
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LOG_DIR="${LOG_DIR:-/tmp/drone_chase_sim_e2e}"; rm -rf "$LOG_DIR"; mkdir -p "$LOG_DIR"
source "$HERE/env.sh"

bash "$HERE/run_gz_sitl.sh" --headless > "$LOG_DIR/stack.out" 2>&1 &
STACK=$!
trap 'kill -TERM $STACK 2>/dev/null || true; wait $STACK 2>/dev/null || true' EXIT

sleep 15
rc=0
timeout 300 python3 "$HERE/mavros_check.py" --fly --duration 1 || rc=$?

kill -TERM $STACK; wait $STACK 2>/dev/null || true; trap - EXIT
sleep 1
left=$(pgrep -f "[b]uild/sitl/bin/arducopter|[g]z sim -s|[m]avros_node" || true)
if [ -n "$left" ]; then echo "LEFTOVER processes: $left"; rc=1; fi

[ "$rc" = 0 ] && echo "E2E OK" || echo "E2E FAIL (log: $LOG_DIR)"
exit "$rc"
