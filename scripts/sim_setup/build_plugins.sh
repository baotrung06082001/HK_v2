#!/usr/bin/env bash
# Build project Gazebo plugins (sim/gazebo/plugins -> sim/gazebo/plugins/build/lib{KsisrPropulsion,GimbalLevel,PropSpin,ChaseCamera}.so; ChaseCamera is a GUI plugin).
# env.sh adds the build directory to GZ_SIM_SYSTEM_PLUGIN_PATH and GZ_GUI_PLUGIN_PATH. Requires libgz-sim8-dev, libgz-gui8-dev, libgz-rendering8-dev, qtbase5-dev, qtdeclarative5-dev.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/sim/gazebo/plugins"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release > "$SRC/build.log" 2>&1 || { cat "$SRC/build.log"; exit 1; }
cmake --build "$SRC/build" -j"$(nproc)" >> "$SRC/build.log" 2>&1 || { tail -40 "$SRC/build.log"; exit 1; }
ls -1 "$SRC/build"/lib*.so
