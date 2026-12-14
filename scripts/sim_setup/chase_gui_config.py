#!/usr/bin/env python3
"""scripts/sim_setup/chase_gui_config.py — generate gui.config for the drone_chase Gazebo window by taking the local
Gazebo config (~/.gz/sim/8/gui.config, or the gz-sim 8 default) and appending the ChaseCamera GUI plugin
(sim/gazebo/plugins/ChaseCamera.cc): when following a drone (iris / KSISR) locks camera DRONE_DIST m behind it,
and TARGET_DIST m behind Target, aligned with horizontal velocity at elevation ELEV deg.

    python3 scripts/sim_setup/chase_gui_config.py OUT.config [--drone-dist 20] [--target-dist 20] [--elev-deg 15]
Called by run_gz_sitl.sh (GUI mode) using CHASE_CAM_DRONE_DIST / CHASE_CAM_TARGET_DIST / CHASE_CAM_ELEV_DEG.
Standard library only (runs under system python3).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

USER_CONFIG = Path.home() / ".gz" / "sim" / "8" / "gui.config"
DEFAULT_CONFIG = Path("/usr/share/gz/gz-sim8/gui/gui.config")
DRONE_NAMES = ("iris", "KSISR")
TARGET_NAMES = ("Target",)


def plugin_block(drone_dist: float, target_dist: float, elev_deg: float) -> str:
    for name, v in (("drone_dist", drone_dist), ("target_dist", target_dist)):
        if not (1.0 <= v <= 500.0):
            raise ValueError(f"{name} must be within [1, 500] m, got {v}")
    if not (-80.0 <= elev_deg <= 80.0):
        raise ValueError(f"elev_deg must be within [-80, 80] deg, got {elev_deg}")
    rules = [(n, drone_dist) for n in DRONE_NAMES] + [(n, target_dist) for n in TARGET_NAMES]
    lines = ["", "<!-- drone_chase: lock camera behind tracked entity during Follow (scripts/sim_setup/chase_gui_config.py) -->",
             '<plugin filename="ChaseCamera" name="Chase camera">']
    lines += [f'  <rule name="{n}" dist="{d:g}" elev_deg="{elev_deg:g}"/>' for n, d in rules]
    lines += ["  <gz-gui>",
              '    <property key="resizable" type="bool">false</property>',
              '    <property key="width" type="double">5</property>',
              '    <property key="height" type="double">5</property>',
              '    <property key="state" type="string">floating</property>',
              '    <property key="showTitleBar" type="bool">false</property>',
              "  </gz-gui>", "</plugin>", ""]
    return "\n".join(lines)


def build(base: str, drone_dist: float = 20.0, target_dist: float = 20.0, elev_deg: float = 15.0) -> str:
    if 'filename="ChaseCamera"' in base:
        raise ValueError("base config already contains ChaseCamera")
    if 'filename="CameraTracking"' not in base:
        raise ValueError("base config missing CameraTracking (Follow) plugin required by ChaseCamera")
    return base.rstrip() + "\n" + plugin_block(drone_dist, target_dist, elev_deg)


def base_config(user: Path = USER_CONFIG, default: Path = DEFAULT_CONFIG) -> str:
    for p in (user, default):
        if p.exists():
            txt = p.read_text()
            if 'filename="CameraTracking"' in txt:
                return txt
    raise FileNotFoundError(f"no valid gui.config found ({user}, {default})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--drone-dist", type=float, default=20.0)
    ap.add_argument("--target-dist", type=float, default=20.0)
    ap.add_argument("--elev-deg", type=float, default=15.0)
    a = ap.parse_args(argv)
    Path(a.out).write_text(build(base_config(), a.drone_dist, a.target_dist, a.elev_deg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
