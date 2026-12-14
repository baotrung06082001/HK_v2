from __future__ import annotations

import argparse
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, CommandTOL, SetMode, StreamRate
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import NavSatFix


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--fly", action="store_true")
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("drone_chase_mavros_check")
    st = {"pos": None, "connected": False, "modes": [], "armed_seen": False, "z_max": float("-inf"),
          "n_pose": 0, "fix": None}

    def on_state(m: State):
        st["connected"] |= m.connected
        st["armed_seen"] |= m.armed
        if not st["modes"] or st["modes"][-1] != m.mode:
            st["modes"].append(m.mode)

    def on_pose(m: PoseStamped):
        st["n_pose"] += 1
        st["z_max"] = max(st["z_max"], m.pose.position.z)
        p = m.pose.position
        st["pos"] = (p.x, p.y, p.z)

    def on_fix(m: NavSatFix):
        st["fix"] = (m.latitude, m.longitude, m.altitude)

    node.create_subscription(State, "/mavros/state", on_state, 10)
    node.create_subscription(PoseStamped, "/mavros/local_position/pose", on_pose, qos_profile_sensor_data)
    node.create_subscription(NavSatFix, "/mavros/global_position/global", on_fix, qos_profile_sensor_data)

    # Request all ArduPilot data streams at 10 Hz via MAVROS.
    cli = node.create_client(StreamRate, "/mavros/set_stream_rate")
    if cli.wait_for_service(timeout_sec=10.0):
        fut = cli.call_async(StreamRate.Request(stream_id=0, message_rate=10, on_off=True))
        rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
    else:
        print("warning: /mavros/set_stream_rate service not found")

    def spin_for(sec, until=lambda: False):
        t_end = time.time() + sec
        while time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.1)
            if until():
                return True
        return False

    def call(srv_type, name, **kw):
        c = node.create_client(srv_type, name)
        if not c.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"service not found: {name}")
        f = c.call_async(srv_type.Request(**kw))
        rclpy.spin_until_future_complete(node, f, timeout_sec=10.0)
        return f.result()

    fly_ok = True
    if a.fly:
        fly_ok = False
        t0 = time.time()
        sp_pub = node.create_publisher(PoseStamped, "/mavros/setpoint_position/local", 10)
        while time.time() - t0 < 120:  # wait for EKF3 arming readiness
            call(SetMode, "/mavros/set_mode", custom_mode="GUIDED")
            if call(CommandBool, "/mavros/cmd/arming", value=True).success:
                break
            spin_for(2.0)
        print(f"armed sau {time.time() - t0:.1f} s")
        call(CommandTOL, "/mavros/cmd/takeoff", altitude=10.0)
        if spin_for(40, lambda: st["pos"] is not None and st["pos"][2] > 9.5):
            print(f"takeoff OK, pos ENU = {tuple(round(v, 2) for v in st['pos'])}")
            goal = (20.0, 10.0, 10.0)
            def reached():
                sp = PoseStamped()
                sp.header.frame_id = "map"
                sp.pose.position.x, sp.pose.position.y, sp.pose.position.z = goal
                sp.pose.orientation.w = 1.0
                sp_pub.publish(sp)
                q = st["pos"]
                return sum((q[i] - goal[i]) ** 2 for i in range(3)) ** 0.5 < 1.0
            if spin_for(60, reached):
                print(f"setpoint ENU {goal} OK, pos = {tuple(round(v, 2) for v in st['pos'])}")
                fly_ok = True
        call(SetMode, "/mavros/set_mode", custom_mode="LAND")
        spin_for(40, lambda: st["pos"] is not None and st["pos"][2] < 0.3)
        print(f"LAND, z = {st['pos'][2]:.2f} m")

    spin_for(a.duration)
    node.destroy_node()
    rclpy.shutdown()

    print(f"connected={st['connected']} modes={st['modes']} armed_seen={st['armed_seen']}")
    print(f"local pose msgs={st['n_pose']} z_max(ENU up)={st['z_max']:.2f} m  global={st['fix']}")
    ok = st["connected"] and st["n_pose"] > 0 and fly_ok
    print("MAVROS OK" if ok else "MAVROS FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
