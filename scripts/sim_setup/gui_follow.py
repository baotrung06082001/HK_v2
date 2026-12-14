#!/usr/bin/env python3
"""scripts/sim_setup/gui_follow.py — make the Gazebo GUI window auto-follow the drone on startup with verification:
calls /gui/follow, checks /gui/camera/pose against the entity pose (/world/<w>/dynamic_pose/info), and retries until
the camera is within --near m of the entity.

/gui/follow can return true even when ignored during early GUI initialization (camera stays at default (-6, 0, 6)),
so retrying ensures reliable tracking. Run with system python3 using the same GZ_PARTITION as the stack:
    GZ_PARTITION=drone_chase python3 -s scripts/sim_setup/gui_follow.py KSISR [--world chase] [--timeout 180]
Exits 0 once camera is following, 1 on timeout. Invoked by run_chase_sim.sh when Gazebo GUI is enabled.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")


def is_following(cam, obj, near: float) -> bool:
    """Return True once camera is within `near` m of `obj` and has moved off the default GUI pose (-6, 0, 6)."""
    if cam is None or obj is None:
        return False
    if math.dist(cam, (-6.0, 0.0, 6.0)) < 1e-3:
        return False
    return math.dist(cam, obj) <= near


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--world", default="chase")
    ap.add_argument("--near", type=float, default=None,
                    help="distance threshold [m] to consider camera attached (default 1.5*CHASE_CAM_DRONE_DIST + 10)")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--check-after", type=float, default=2.0, help="wait duration after each follow request before checking [s]")
    a = ap.parse_args(argv)
    if a.near is None:
        try:
            a.near = 1.5 * float(os.environ.get("CHASE_CAM_DRONE_DIST", "20")) + 10.0
        except ValueError:
            a.near = 40.0

    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.pose_pb2 import Pose
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.msgs10.stringmsg_pb2 import StringMsg
    from gz.transport13 import Node

    node, lock, st = Node(), threading.Lock(), {"cam": None, "obj": None}

    def on_cam(m):
        with lock:
            st["cam"] = (m.position.x, m.position.y, m.position.z)

    def on_pose(m):
        for p in m.pose:
            if p.name == a.name:
                with lock:
                    st["obj"] = (p.position.x, p.position.y, p.position.z)
                return

    node.subscribe(Pose, "/gui/camera/pose", on_cam)
    node.subscribe(Pose_V, f"/world/{a.world}/dynamic_pose/info", on_pose)
    t0, n = time.time(), 0
    while time.time() - t0 < a.timeout:
        ok, rep = node.request("/gui/follow", StringMsg(data=a.name), StringMsg, Boolean, 1000)
        if not (ok and rep.data):
            time.sleep(1.0)
            continue
        n += 1
        time.sleep(a.check_after)
        with lock:
            cam, obj = st["cam"], st["obj"]
        if is_following(cam, obj, a.near):
            print(f"[gui_follow] camera following {a.name} after {n} requests, {time.time() - t0:.0f} s "
                  f"(dist {math.dist(cam, obj):.1f} m)", flush=True)
            return 0
    print(f"[gui_follow] timed out after {a.timeout:g} s, camera not following {a.name} "
          f"({n} requests; cam {st['cam']}, entity {st['obj']})", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
