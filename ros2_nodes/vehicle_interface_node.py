"""vehicle_interface_node — sole interface to ArduPilot (via MAVROS). ArduCopter 4.6, GUIDED mode.

Inputs : /mavros/state, /mavros/global_position/global (NavSatFix, ellipsoidal altitude), /mavros/vfr_hud (AMSL),
         /mavros/local_position/velocity_local (ENU at FCU EKF origin), /mavros/local_position/pose (yaw; position used
         only to estimate EKF origin while stationary), /chase/plan (JSON PlanTable)
Outputs: /chase/drone/state (Odometry, project ENU about Origin; orientation = body FLU attitude), /chase/drone/ready (Bool),
         /mavros/setpoint_raw/local (PositionTarget, LOCAL_NED: position + velocity + acceleration + yaw) at `setpoint_rate_hz`
         (ArduCopter ignores acceleration on GLOBAL_INT — CONVENTIONS §6).
Sequence: wait FCU -> measure geoid undulation + EKF origin while stationary -> GUIDED + arm -> takeoff -> fly to hold_enu
          -> READY (hold) -> track /chase/plan when available; hold terminal point if plan expires.
Run: .venv/bin/python -m ros2_nodes.vehicle_interface_node --ros-args -p use_sim_time:=true
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import PositionTarget, State, VfrHud
from mavros_msgs.srv import CommandBool, CommandLong, CommandTOL, SetMode, StreamRate
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import NavSatFix
from std_msgs.msg import Bool, String

from core.geo import GeoFrame
from ros2_nodes.codec import FRAME_ENU, T_DRONE_READY, T_DRONE_STATE, T_IMPACT, T_PLAN, plan_from_json
from ros2_nodes.vehicle_core import FRAME_LOCAL_NED, VehicleCore

MAV_CMD_COMPONENT_ARM_DISARM = 400
ARDUPILOT_FORCE_DISARM_MAGIC = 21196.0

ROOT = Path(__file__).resolve().parents[1]
LATCHED = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

WAIT_FCU, WAIT_GEOID, ARMING, TAKEOFF, GOTO_HOLD, READY = "wait_fcu", "wait_geoid", "arming", "takeoff", "goto_hold", "ready"


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class VehicleInterface(Node):
    def __init__(self) -> None:
        super().__init__("vehicle_interface")
        p = self.declare_parameter
        origin = p("origin_json", str(ROOT / "configs" / "origin.json")).value
        hold = [float(x) for x in p("hold_enu", [5.0, 5.0, 10.0]).value]
        self.rate_hz = float(p("setpoint_rate_hz", 20.0).value)
        self.stream_hz = int(p("stream_rate_hz", 20).value)
        self.auto_takeoff = bool(p("auto_takeoff", True).value)
        self.hold_tol_m = float(p("hold_tol_m", 1.0).value)
        self.max_hold_dist_m = float(p("max_hold_dist_m", 200.0).value)
        self.frame = GeoFrame.from_json(origin)
        self.core = VehicleCore(self.frame, tuple(hold))

        self.stage = WAIT_FCU
        self.fcu = State()
        self.fix = None                 # (lat, lon, h_ell, t)
        self.vel_local = np.zeros(3)
        self.yaw = math.pi / 2
        self.quat = (0.0, 0.0, 0.0, 1.0)  # x, y, z, w: body FLU -> ENU (MAVROS local; aligned with project ENU to ~1e-4 rad)
        self.p_enu = None
        self.p_local = None             # (FCU local ENU, t)
        self.u_ground = None
        self.impacted = False
        self._pending = None            # in-flight async service future
        self._t_stage = self.now()

        q = qos_profile_sensor_data
        self.create_subscription(State, "/mavros/state", self._on_state, 10)
        self.create_subscription(NavSatFix, "/mavros/global_position/global", self._on_fix, q)
        self.create_subscription(VfrHud, "/mavros/vfr_hud", self._on_vfr, q)
        self.create_subscription(TwistStamped, "/mavros/local_position/velocity_local", self._on_vel, q)
        self.create_subscription(PoseStamped, "/mavros/local_position/pose", self._on_pose, q)
        self.create_subscription(String, T_PLAN, self._on_plan, 10)
        self.create_subscription(String, T_IMPACT, self._on_impact, 10)
        self.pub_sp = self.create_publisher(PositionTarget, "/mavros/setpoint_raw/local", 10)
        self.pub_state = self.create_publisher(Odometry, T_DRONE_STATE, 10)
        self.pub_ready = self.create_publisher(Bool, T_DRONE_READY, LATCHED)
        self.cli_mode = self.create_client(SetMode, "/mavros/set_mode")
        self.cli_arm = self.create_client(CommandBool, "/mavros/cmd/arming")
        self.cli_cmd = self.create_client(CommandLong, "/mavros/cmd/command")
        self.cli_tol = self.create_client(CommandTOL, "/mavros/cmd/takeoff")
        self.cli_rate = self.create_client(StreamRate, "/mavros/set_stream_rate")
        self.pub_ready.publish(Bool(data=False))
        self.create_timer(1.0 / self.rate_hz, self._tick)
        self.create_timer(1.0, self._supervise)
        self.get_logger().info(f"vehicle_interface: Origin {self.frame.origin}, hold ENU {hold}")

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_stage(self, s: str) -> None:
        if s != self.stage:
            self.get_logger().info(f"stage {self.stage} -> {s}")
            self.stage, self._t_stage = s, self.now()

    def _call(self, cli, req) -> bool:
        """Non-blocking service call; returns True if sent (at most one in-flight call at a time)."""
        if self._pending is not None and not self._pending.done():
            return False
        if not cli.service_is_ready():
            return False
        self._pending = cli.call_async(req)
        return True

    # ------------------------------------------------------------------ callbacks
    def _on_state(self, m: State) -> None:
        self.fcu = m

    def _on_fix(self, m: NavSatFix) -> None:
        # Before EKF has an origin, ArduPilot sends lat/lon = 0 and MAVROS adds undulation at (0, 0) (~17 m) -> ignore.
        if m.status.status < 0 or (abs(m.latitude) < 1e-6 and abs(m.longitude) < 1e-6):
            self.fix = None
            return
        self.fix = (m.latitude, m.longitude, m.altitude, self.now())
        if self.core.geoid.ready:
            self.p_enu = self.core.position_enu(m.latitude, m.longitude, m.altitude)
            # EKF origin: only while stationary (disarmed) with a fresh local pose
            if not self.fcu.armed and not self.core.ekf_origin.ready and self.p_local is not None \
                    and abs(self.now() - self.p_local[1]) < 0.2:
                was = self.core.ekf_origin.ready
                self.core.ekf_origin.add(m.latitude, m.longitude, m.altitude - self.core.geoid.value, self.p_local[0])
                if self.core.ekf_origin.ready and not was:
                    lat0, lon0, alt0 = self.core.ekf_origin.value
                    e, n, u = self.frame.geodetic_to_enu(lat0, lon0, alt0)
                    self.get_logger().info(f"EKF origin ({lat0:.7f}, {lon0:.7f}, {alt0:.2f} m AMSL) = ENU "
                                           f"({float(e):.2f}, {float(n):.2f}, {float(u):.2f})")

    def _on_vfr(self, m: VfrHud) -> None:
        if self.fix is not None and not self.fcu.armed and self.now() - self.fix[3] < 0.2:
            was = self.core.geoid.ready
            self.core.geoid.add(self.fix[2], float(m.altitude))
            if self.core.geoid.ready and not was:
                self.get_logger().info(f"geoid undulation N = {self.core.geoid.value:.2f} m (h_ell − h_AMSL)")

    def _on_vel(self, m: TwistStamped) -> None:
        self.vel_local = np.array([m.twist.linear.x, m.twist.linear.y, m.twist.linear.z])

    def _on_pose(self, m: PoseStamped) -> None:
        q = m.pose.orientation
        self.yaw = yaw_from_quat(q)
        pp = m.pose.position
        self.p_local = (np.array([pp.x, pp.y, pp.z]), self.now())
        self.quat = (q.x, q.y, q.z, q.w)

    def _on_plan(self, m: String) -> None:
        if self.impacted:
            return
        try:
            self.core.set_plan(plan_from_json(m.data))
        except Exception as e:
            self.get_logger().error(f"bad plan: {e}")

    def _on_impact(self, m: String) -> None:
        """On physical impact, cut all motors immediately (ArduPilot force-disarm) so interceptor falls with target."""
        if self.impacted:
            return
        self.impacted = True
        self.get_logger().info(f"IMPACT received ({m.data}): cutting motors (force-disarm) & stopping setpoints")
        self._force_disarm()

    def _force_disarm(self) -> None:
        if not self.cli_cmd.service_is_ready():
            return
        req = CommandLong.Request(
            broadcast=False,
            command=MAV_CMD_COMPONENT_ARM_DISARM,
            confirmation=0,
            param1=0.0,
            param2=ARDUPILOT_FORCE_DISARM_MAGIC,
        )
        self.cli_cmd.call_async(req)

    # ------------------------------------------------------------------ takeoff sequence
    def _supervise(self) -> None:
        st = self.fcu
        if self.impacted:
            if st.armed:
                self._force_disarm()
            return
        if self.stage == WAIT_FCU:
            if st.connected:
                self._call(self.cli_rate, StreamRate.Request(stream_id=0, message_rate=self.stream_hz, on_off=True))
                self._set_stage(WAIT_GEOID)
        elif self.stage == WAIT_GEOID:
            if not (self.core.geoid.ready and self.core.ekf_origin.ready):
                self._call(self.cli_rate, StreamRate.Request(stream_id=0, message_rate=self.stream_hz, on_off=True))
            elif self.p_enu is not None and self.auto_takeoff:
                d = float(np.linalg.norm(self.p_enu[:2] - self.core.hold_enu[:2]))
                if d > self.max_hold_dist_m:          # inconsistent GPS/Origin/geoid: refuse takeoff
                    self.get_logger().error(f"drone {d:.0f} m from the hold point (ENU {self.p_enu.round(1)}): "
                                            f"check Origin / SITL home / geoid; not taking off")
                    return
                self.u_ground = float(self.p_enu[2])
                if self.core.raise_hold_above(self.u_ground):
                    self.get_logger().warn(f"drone stands at U = {self.u_ground:.1f} m: hold height raised to "
                                           f"{self.core.hold_enu[2]:.1f} m")
                self._set_stage(ARMING)
        elif self.stage == ARMING:
            if st.armed and st.mode == "GUIDED":
                rel = float(self.core.hold_enu[2] - self.u_ground)
                if self._call(self.cli_tol, CommandTOL.Request(altitude=rel)):
                    self.get_logger().info(f"takeoff to {rel:.1f} m above ground")
                    self._set_stage(TAKEOFF)
            elif st.mode != "GUIDED":
                self._call(self.cli_mode, SetMode.Request(custom_mode="GUIDED"))
            else:
                self._call(self.cli_arm, CommandBool.Request(value=True))   # FCU rejects until EKF is ready; retry
        elif self.stage == TAKEOFF:
            if self.p_enu is not None and self.p_enu[2] >= self.core.hold_enu[2] - 1.0:
                self._set_stage(GOTO_HOLD)
            elif self.now() - self._t_stage > 60.0:
                self.get_logger().warn("takeoff timeout -> retry")
                self._set_stage(ARMING)
        elif self.stage == GOTO_HOLD:
            if self.p_enu is not None and np.linalg.norm(self.p_enu - self.core.hold_enu) <= self.hold_tol_m:
                self._set_stage(READY)
                self.pub_ready.publish(Bool(data=True))

    # ------------------------------------------------------------------ 20 Hz: state + setpoints
    def _tick(self) -> None:
        t = self.now()
        if self.p_enu is not None and self.fix is not None:
            v = self.core.velocity_enu(self.vel_local, self.fix[0], self.fix[1])
            od = Odometry()
            od.header.stamp = self.get_clock().now().to_msg()
            od.header.frame_id = FRAME_ENU
            od.child_frame_id = "drone"
            p_now = self.core.dead_reckon(self.p_enu, self.fix[3], v, t)   # extrapolate delayed/stalled fix by velocity (<= 2 s)
            od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = map(float, p_now)
            o = od.pose.pose.orientation
            o.x, o.y, o.z, o.w = map(float, self.quat)
            od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.linear.z = map(float, v)
            self.pub_state.publish(od)
        if self.impacted or self.stage not in (GOTO_HOLD, READY) or not self.fcu.armed or self.fcu.mode != "GUIDED":
            return
        sp = self.core.setpoint_at(t, fallback_yaw=self.yaw) if self.stage == READY else self.core.hold_setpoint(self.yaw)
        if sp.p_local_enu is None:          # EKF origin not yet ready (should not occur after WAIT_GEOID)
            return
        msg = PositionTarget()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.coordinate_frame = FRAME_LOCAL_NED
        msg.type_mask = sp.type_mask
        msg.position.x, msg.position.y, msg.position.z = map(float, sp.p_local_enu)
        msg.velocity.x, msg.velocity.y, msg.velocity.z = map(float, sp.vel_enu_local)
        msg.acceleration_or_force.x, msg.acceleration_or_force.y, msg.acceleration_or_force.z = map(float, sp.acc_enu_local)
        msg.yaw = sp.yaw_enu_rad
        self.pub_sp.publish(msg)


def main() -> None:
    rclpy.init()
    node = VehicleInterface()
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
