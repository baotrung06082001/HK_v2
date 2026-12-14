#!/usr/bin/env python3
"""scripts/live_birds.py — spawn random bird flocks into a running Gazebo world (chase, real time) to test the detector.

Run with system python3 (gz-transport13 / gz-msgs10) using the same GZ_PARTITION as the stack:
    GZ_PARTITION=drone_chase python3 -s scripts/live_birds.py --flocks 3
or let run_chase_sim.sh launch it via CHASE_BIRDS=3 (in GUI: export CHASE_BIRDS before launching).
On Ctrl+C / SIGTERM, removes all spawned bird models from the world before exiting.

Each bird consists of 5 visual-only models (body + 4 wing segments, sim/bird_dataset.py), spawned at runtime via
/world/<w>/create and updated at ~30 Hz via /world/<w>/set_pose_vector using simulation time (/world/<w>/clock).
Flocks are placed in front of the drone camera (reading drone pose from /world/<w>/dynamic_pose/info); see sim/live_birds.py.
"""
from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")

from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from gz.msgs10.clock_pb2 import Clock  # noqa: E402
from gz.msgs10.entity_factory_pb2 import EntityFactory  # noqa: E402
from gz.msgs10.entity_pb2 import Entity  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.transport13 import Node  # noqa: E402

# System python3 lacks pyproj/yaml required by core/__init__ and sim/__init__: register empty namespace packages.
import types  # noqa: E402
for _pkg in ("core", "sim"):
    if _pkg not in sys.modules:
        _m = types.ModuleType(_pkg)
        _m.__path__ = [str(ROOT / _pkg)]
        sys.modules[_pkg] = _m
from sim import bird_dataset as bd  # noqa: E402
from sim.live_birds import LiveBirds, LiveConfig, yaw_from_quat  # noqa: E402


def quat_from_rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)


class Gz:
    def __init__(self, world: str, drone: str):
        self.node, self.world, self.drone = Node(), f"/world/{world}", drone
        self.lock = threading.Lock()
        self.sim_t = None
        self.drone_pose = None          # (pos(3), yaw)
        self.node.subscribe(Clock, self.world + "/clock", self._on_clock)
        self.node.subscribe(Pose_V, self.world + "/dynamic_pose/info", self._on_pose)

    def _on_clock(self, msg):
        with self.lock:
            self.sim_t = msg.sim.sec + 1e-9 * msg.sim.nsec

    def _on_pose(self, msg):
        for p in msg.pose:
            if p.name == self.drone:
                o = p.orientation
                with self.lock:
                    self.drone_pose = ((p.position.x, p.position.y, p.position.z), yaw_from_quat(o.w, o.x, o.y, o.z))
                return

    def state(self):
        with self.lock:
            return self.sim_t, self.drone_pose

    def create(self, model_xml: str) -> bool:
        req = EntityFactory()
        req.sdf = f'<?xml version="1.0"?><sdf version="1.9">{model_xml}</sdf>'
        ok, rep = self.node.request(self.world + "/create", req, EntityFactory, Boolean, 5000)
        return bool(ok and rep.data)

    def remove(self, name: str) -> bool:
        req = Entity()
        req.name = name
        req.type = Entity.MODEL
        ok, rep = self.node.request(self.world + "/remove", req, Entity, Boolean, 1000)
        return bool(ok and rep.data)

    def set_poses(self, poses) -> bool:
        msg = Pose_V()
        for name, p, rpy in poses:
            m = msg.pose.add()
            m.name = name
            m.position.x, m.position.y, m.position.z = (float(c) for c in p)
            m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = quat_from_rpy(*map(float, rpy))
        ok, rep = self.node.request(self.world + "/set_pose_vector", msg, Pose_V, Boolean, 500)
        return bool(ok and rep.data)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", default="chase")
    ap.add_argument("--drone", default="iris", help="Gazebo drone entity name (iris | KSISR)")
    ap.add_argument("--flocks", type=int, default=3, help="number of concurrent flocks")
    ap.add_argument("--species", default="", help="comma-separated species list (default: random)")
    ap.add_argument("--n-species", type=int, default=4)
    ap.add_argument("--px", default="6,60", help="initial apparent wingspan in pixels: min,max")
    ap.add_argument("--hfov-deg", type=float, default=90.0)
    ap.add_argument("--cam-pitch-deg", type=float, default=45.0, help="optical axis downward pitch from horizontal [deg]")
    ap.add_argument("--camera-sdf", default="",
                    help="drone model.sdf: read hfov, image size, and tilt (gimbal <pitch_deg> or cam_link pose), overriding above")
    ap.add_argument("--rate", type=float, default=30.0, help="pose update rate [Hz]")
    ap.add_argument("--seed", type=int, default=-1, help="-1 = random seed per run")
    ap.add_argument("--mesh-dir", default=os.path.join(os.environ.get("LOG_DIR", "/tmp/drone_chase_sim"), "birds_live"))
    ap.add_argument("--min-drone-alt", type=float, default=10.0, help="only spawn birds once drone altitude exceeds this [m]")
    ap.add_argument("--duration", type=float, default=0.0, help="auto-exit after S simulation seconds (0 = run indefinitely)")
    a = ap.parse_args(argv)
    if " " in a.mesh_dir:
        sys.exit("--mesh-dir must not contain spaces (used in mesh file:// URIs)")
    seed = a.seed if a.seed >= 0 else int(time.time()) % 100000
    W, H = 1440, 1080
    if a.camera_sdf and Path(a.camera_sdf).exists():
        import re
        txt = Path(a.camera_sdf).read_text()
        m = re.search(r"<horizontal_fov>\s*([0-9.eE+-]+)\s*</horizontal_fov>", txt)
        if m:
            a.hfov_deg = math.degrees(float(m.group(1)))
        m = re.search(r"<width>(\d+)</width>\s*<height>(\d+)</height>", txt)
        if m:
            W, H = int(m.group(1)), int(m.group(2))
        m = re.search(r"<pitch_deg>\s*([0-9.eE+-]+)\s*</pitch_deg>", txt)             # gimbal: pitch relative to horizontal
        if m:
            a.cam_pitch_deg = float(m.group(1))
        else:                                                                         # fixed mount: cam_link pitch relative to body
            m = re.search(r'<link name="cam_link">\s*<pose degrees="true">([^<]+)</pose>', txt)
            if m and len(m.group(1).split()) == 6:
                a.cam_pitch_deg = float(m.group(1).split()[4])
    lo, hi = (float(x) for x in a.px.split(","))
    cfg = LiveConfig(n_flocks=a.flocks, species=tuple(x for x in a.species.split(",") if x), n_species=a.n_species,
                     hfov_deg=a.hfov_deg, width_px=W, height_px=H, cam_pitch_deg=a.cam_pitch_deg,
                     px_range=(lo, hi), seed=seed)
    lb = LiveBirds(cfg)
    gz = Gz(a.world, a.drone)
    print(f"[birds] seed {seed}, species {', '.join(lb.species)}, {a.flocks} flocks, {len(lb.model_names())} models, "
          f"camera hfov {a.hfov_deg:.1f} deg {W}x{H}, tilt {a.cam_pitch_deg:.0f} deg", flush=True)

    # Wait for Gazebo clock and drone pose
    t0 = time.time()
    while True:
        st, dp = gz.state()
        if st is not None and dp is not None:
            break
        if time.time() - t0 > 120:
            print(f"[birds] did not see {gz.world}/clock or drone pose '{a.drone}' after 120 s "
                  f"(GZ_PARTITION={os.environ.get('GZ_PARTITION', '')!r})", flush=True)
            return 1
        time.sleep(0.5)

    print(f"[birds] waiting for drone altitude > {a.min_drone_alt:g} m", flush=True)
    while gz.state()[1][0][2] < a.min_drone_alt:
        time.sleep(0.5)
    mesh_dir = Path(a.mesh_dir)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    xml = bd.bird_models_xml(lb.species_slots(), mesh_dir)
    models = [ln.strip() for ln in xml.splitlines() if ln.strip()]
    created = []
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        for m in models:
            name = m.split('"', 2)[1]
            if gz.create(m):
                created.append(name)
            else:
                print(f"[birds] failed to spawn {name}", flush=True)
            if stop.is_set():
                break
        print(f"[birds] spawned {len(created)}/{len(models)} models", flush=True)
        t_start = gz.state()[0]
        n_fail = 0
        period = 1.0 / a.rate
        while not stop.is_set():
            tick = time.time()
            st, (pos, yaw) = gz.state()
            poses, events = lb.step(st, pos, yaw)
            for e in events:
                print(f"[birds] t={st:7.1f} s: {e}", flush=True)
            if poses and not gz.set_poses(poses):
                n_fail += 1
                if n_fail % 30 == 1:
                    print(f"[birds] set_pose_vector failed ({n_fail} times)", flush=True)
            if a.duration and st - t_start >= a.duration:
                break
            stop.wait(max(0.0, period - (time.time() - tick)))
    finally:                        # Remove birds (stop early after 2 consecutive failures if Gazebo is shutting down)
        n = bad = 0
        for nm in created:
            if gz.remove(nm):
                n, bad = n + 1, 0
            else:
                bad += 1
                if bad >= 2:
                    break
        print(f"[birds] removed {n}/{len(created)} bird models", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
