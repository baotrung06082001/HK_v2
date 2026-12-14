"""scenario_node — simulation only: replays ground-truth target trajectory (sim/scenario.py), moves the Gazebo target
model, and simulates the ISAC link (sim/link.py: noise, delay, dropout, out-of-sequence) -> /chase/isac/measurement.

Timing: messages carry clock="SIM" in ROS clock seconds (use_sim_time -> Gazebo /clock). The scenario starts at
t_epoch = drone READY time (wait_for_drone) + start_delay_s; before that the target stays stationary and ISAC is silent.
Each measurement is published at its arrival time (t_rx) while keeping its original t_meas so the EKF observes real latency.

Run: .venv/bin/python -m ros2_nodes.scenario_node --ros-args -p use_sim_time:=true -p scenario:=straight_long
"""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, String

from core.geo import GeoFrame
from core.io_schema import Measurement
from ros2_nodes.codec import FRAME_ENU, T_CAR_TRUTH, T_DRONE_READY, T_DRONE_STATE, T_IMPACT, T_MEAS, measurement_to_json
from ros2_nodes.eval_core import BallisticCrash
from sim.link import run_link
from sim.link_config import LinkConfig
from sim.scenario import Scenario, simulate_for

ROOT = Path(__file__).resolve().parents[1]
LATCHED = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


def find_scenario(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix and p.exists():
        return p
    for d in ("scenarios", "scenarios_long", "scenarios_air"):
        q = ROOT / "configs" / d / f"{name_or_path}.yaml"
        if q.exists():
            return q
    raise FileNotFoundError(f"scenario not found: {name_or_path!r}")


def build_scenario(path: Path, start_enu=None, psi_deg=None, v_max_mps=None) -> Scenario:
    """Match GUI Session._apply_target: override start ENU position, heading psi (deg), and target speed cap."""
    scn = Scenario.from_file(path)
    kw = {}
    if v_max_mps is not None and v_max_mps > 0:
        veh = dict(scn.vehicle or {})
        veh["max_speed_mps"] = float(v_max_mps)
        kw["vehicle"] = veh
    if start_enu is not None:
        kw.update(start_e_m=float(start_enu[0]), start_n_m=float(start_enu[1]), start_up_m=float(start_enu[2]))
    if psi_deg is not None:
        kw["start_psi_rad"] = math.radians(float(psi_deg))
    return replace(scn, **kw)


class GazeboCar:
    """Move the Gazebo target model via /world/<w>/set_pose (gz-transport Python bundled with Gazebo Harmonic)."""

    def __init__(self, world: str, model: str) -> None:
        if "/usr/lib/python3/dist-packages" not in sys.path:
            sys.path.append("/usr/lib/python3/dist-packages")
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_pb2 import Pose
        from gz.transport13 import Node as GzNode
        self._node, self._Pose, self._Bool = GzNode(), Pose, Boolean
        self.service, self.model = f"/world/{world}/set_pose", model

    def set(self, e: float, n: float, u: float, psi: float, q_xyzw=None) -> bool:
        req = self._Pose()
        req.name = self.model
        req.position.x, req.position.y, req.position.z = e, n, u
        if q_xyzw is not None:
            req.orientation.x, req.orientation.y, req.orientation.z, req.orientation.w = (float(c) for c in q_xyzw)
        else:
            req.orientation.z, req.orientation.w = math.sin(psi / 2), math.cos(psi / 2)
        ok, rep = self._node.request(self.service, req, self._Pose, self._Bool, 200)
        return bool(ok and rep.data)


class ScenarioNode(Node):
    def __init__(self) -> None:
        super().__init__("scenario")
        p = self.declare_parameter
        scn_name = p("scenario", "straight_long").value
        seed = int(p("seed", 0).value)
        link_cfg = p("link_config", str(ROOT / "configs" / "link_long_range.yaml")).value
        origin = p("origin_json", str(ROOT / "configs" / "origin.json")).value
        start = [float(x) for x in p("start_enu", [400.0, 0.0, 0.0]).value]
        psi_deg = float(p("psi_deg", 180.0).value)
        if not bool(p("override_start", True).value):      # GUI "Override start" off: keep scenario file start/psi
            start, psi_deg = None, None
        v_max = float(p("v_max_mps", 8.0).value)
        duration = float(p("duration_s", 120.0).value)
        self.wait_for_drone = bool(p("wait_for_drone", True).value)
        self.start_delay = float(p("start_delay_s", 0.0).value)
        self.rate_hz = float(p("rate_hz", 20.0).value)
        gz_world, gz_model = p("gz_world", "chase").value, p("gz_model", "Target").value
        use_gz = bool(p("gazebo", True).value)

        self.frame = GeoFrame.from_json(origin)
        scn = build_scenario(find_scenario(scn_name), start, psi_deg, v_max)
        if seed != 0:                                 # match GUI: seed also controls randomized speed profiles (speed_random)
            scn = replace(scn, seed=seed)
        self.truth = simulate_for(scn, duration)
        self.link_cfg = LinkConfig.from_file(link_cfg)
        res = run_link(self.truth, self.link_cfg, self.frame, scn.seed if seed == 0 else seed)
        self.meas = sorted(res.measurements, key=lambda m: (m.t_rx_s if m.t_rx_s is not None else m.t_meas_s))
        self._crash_rng = np.random.default_rng((scn.seed if seed == 0 else seed) + 9991)
        self._crash_next_meas_t = -math.inf
        st = res.stats()
        self.get_logger().info(f"{scn.name}: truth {self.truth.t1_s - self.truth.t0_s:.0f} s, "
                               f"{st['n_delivered']}/{st['n_epochs']} ISAC messages, start ENU {start}, ψ {psi_deg}°, "
                               f"v_max {v_max} m/s")
        self.car = None
        if use_gz:
            try:
                self.car = GazeboCar(gz_world, gz_model)
            except Exception as e:                    # Gazebo unavailable: keep running in ROS-only mode
                self.get_logger().warn(f"no Gazebo car mover: {e}")
        self.epoch = None
        self.k_next = 0
        self.n_pub = 0
        self._last_pose = None                  # (p_enu, v_enu, psi) before impact
        self._drone_vel = None                  # latest interceptor ENU velocity
        self._crash = None                      # BallisticCrash active after physical impact
        self._gz_contact = self._subscribe_gz_contact(gz_world, gz_model) if use_gz else None
        self.pub_meas = self.create_publisher(String, T_MEAS, 100)
        self.pub_truth = self.create_publisher(Odometry, T_CAR_TRUTH, 10)
        self.create_subscription(Bool, T_DRONE_READY, self._on_ready, LATCHED)
        self.create_subscription(Odometry, T_DRONE_STATE, self._on_drone_state, 10)
        self.create_subscription(String, T_IMPACT, self._on_impact_msg, 10)
        self.create_timer(1.0 / self.rate_hz, self._tick)
        if not self.wait_for_drone:
            self._start()

    def _subscribe_gz_contact(self, world: str, model: str):
        """Low-latency Gazebo contact subscription so target starts falling immediately upon impact."""
        try:
            if "/usr/lib/python3/dist-packages" not in sys.path:
                sys.path.append("/usr/lib/python3/dist-packages")
            from gz.msgs10.contacts_pb2 import Contacts
            from gz.transport13 import Node as GzNode
            n = GzNode()
            topic = f"/world/{world}/model/{model}/link/body/sensor/impact_contact/contact"
            n.subscribe(Contacts, topic, self._on_gz_contact)
            return n
        except Exception:
            return None

    def _on_gz_contact(self, msg) -> None:
        if self._crash is not None or self.epoch is None:
            return
        for c in msg.contact:
            low = (getattr(c.collision1, "name", "") + " " + getattr(c.collision2, "name", "")).lower()
            if any(k in low for k in ("ground", "road", "workshop", "base::")):
                continue
            self._trigger_crash("gazebo_contact")
            return

    def _on_impact_msg(self, _m: String) -> None:
        self._trigger_crash("ros_impact")

    def _on_drone_state(self, m: Odometry) -> None:
        tw = m.twist.twist.linear
        self._drone_vel = np.array([tw.x, tw.y, tw.z], dtype=np.float64)

    def _trigger_crash(self, source: str) -> None:
        if self._crash is not None or self._last_pose is None:
            return
        p0, v0, psi0 = self._last_pose
        t_now = self.now()
        self._crash = BallisticCrash(p0, v0, self._drone_vel, psi0, t_now)
        self.get_logger().info(
            f"Target impacted ({source}) at t={t_now:.2f} s -> entering ballistic tumble & free-fall "
            f"(v0={np.round(self._crash.v, 1).tolist()} m/s)"
        )

    def _publish_crash_radar_scan(self, t_now: float, p_enu: np.ndarray, v_enu: np.ndarray) -> None:
        """Publish a live noisy ISAC radar scan of the falling target while still airborne and within radar range."""
        st = self.link_cfg.station
        rel = np.array([float(p_enu[0]) - st.e_m, float(p_enu[1]) - st.n_m, float(p_enu[2]) - st.up_m])
        rng_m = float(np.linalg.norm(rel))
        max_r = self.link_cfg.drop.max_range_m
        if max_r is not None and rng_m > float(max_r):
            return
        sig_p = max(0.5, 0.001 * rng_m)
        sig_v = 0.5
        pn = p_enu + self._crash_rng.normal(0.0, sig_p, size=3)
        pn[2] = max(0.0, float(pn[2]))
        vn = v_enu + self._crash_rng.normal(0.0, sig_v, size=3)
        lat, lon, alt = self.frame.enu_to_geodetic(pn)
        m = Measurement(
            t_meas_s=float(t_now), t_rx_s=float(t_now),
            lat_deg=float(lat), lon_deg=float(lon), alt_amsl_m=float(alt),
            vN_mps=float(vn[1]), vE_mps=float(vn[0]), vD_mps=float(-vn[2]),
            sigN_m=sig_p, sigE_m=sig_p, sigD_m=sig_p,
            sigvN_mps=sig_v, sigvE_mps=sig_v, sigvD_mps=sig_v,
            clock="SIM", source=self.link_cfg.source,
        )
        self.pub_meas.publish(String(data=measurement_to_json(m)))
        self.n_pub += 1

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _start(self) -> None:
        if self.epoch is None and self.now() > 0.0:
            self.epoch = self.now() + self.start_delay - self.truth.t0_s
            self.get_logger().info(f"scenario starts at t = {self.epoch + self.truth.t0_s:.2f} s (ROS time)")

    def _on_ready(self, m: Bool) -> None:
        if m.data:
            self._start()

    def _tick(self) -> None:
        if not self.wait_for_drone and self.epoch is None:
            self._start()                               # sim clock may not have ticked yet during __init__
        t_now = self.now()
        if self._crash is not None:
            p, v_arr, q = self._crash.step(t_now)
            e, n, u = float(p[0]), float(p[1]), float(p[2])
            v = [float(v_arr[0]), float(v_arr[1]), float(v_arr[2])]
            od = Odometry()
            od.header.stamp = self.get_clock().now().to_msg()
            od.header.frame_id, od.child_frame_id = FRAME_ENU, "car"
            od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = e, n, u
            od.pose.pose.orientation.x, od.pose.pose.orientation.y, od.pose.pose.orientation.z, od.pose.pose.orientation.w = q
            od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.linear.z = v
            self.pub_truth.publish(od)
            if self.car is not None:
                self.car.set(e, n, u, 0.0, q_xyzw=q)
            # Emit live ISAC radar detections of the actual falling debris while airborne; stop once on ground
            if not self._crash.on_ground and u > 1.0 and t_now >= self._crash_next_meas_t:
                self._publish_crash_radar_scan(t_now, p, v_arr)
                self._crash_next_meas_t = t_now + 1.0 / max(float(self.link_cfg.rate_hz), 1.0)
            return
        tau = self.truth.t0_s if self.epoch is None else float(np.clip(t_now - self.epoch, self.truth.t0_s, self.truth.t1_s))
        g = self.truth.at([tau])
        e, n, u = (float(g[k][0]) for k in ("pE_m", "pN_m", "pU_m"))
        psi = float(g["psi_rad"][0])
        moving = self.epoch is not None and t_now - self.epoch <= self.truth.t1_s
        v = [float(g[k][0]) if moving else 0.0 for k in ("vE_mps", "vN_mps", "vU_mps")]
        self._last_pose = (np.array([e, n, u], dtype=np.float64), np.array(v, dtype=np.float64), psi)
        od = Odometry()
        od.header.stamp = self.get_clock().now().to_msg()
        od.header.frame_id, od.child_frame_id = FRAME_ENU, "car"
        od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = e, n, u
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(psi / 2), math.cos(psi / 2)
        od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.linear.z = v
        self.pub_truth.publish(od)
        if self.car is not None:
            self.car.set(e, n, u, psi)
        if self.epoch is None:
            return
        rel = t_now - self.epoch
        while self.k_next < len(self.meas):
            m = self.meas[self.k_next]
            t_rx = m.t_rx_s if m.t_rx_s is not None else m.t_meas_s
            if t_rx > rel:
                break
            out = replace(m, t_meas_s=m.t_meas_s + self.epoch, t_rx_s=t_rx + self.epoch, clock="SIM")
            self.pub_meas.publish(String(data=measurement_to_json(out)))
            self.k_next += 1
            self.n_pub += 1


def main() -> None:
    rclpy.init()
    node = ScenarioNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
