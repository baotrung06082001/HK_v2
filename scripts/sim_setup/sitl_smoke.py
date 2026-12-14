from __future__ import annotations

import argparse
import sys
import time

from pymavlink import mavutil


def wait_msg(m, typ, timeout=10.0, cond=lambda msg: True):
    t_end = time.time() + timeout
    while time.time() < t_end:
        msg = m.recv_match(type=typ, blocking=True, timeout=0.5)
        if msg is not None and cond(msg):
            return msg
    raise TimeoutError(f"did not receive {typ} within {timeout} s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="tcp:127.0.0.1:5760")
    ap.add_argument("--alt", type=float, default=10.0)
    ap.add_argument("--timeout", type=float, default=120.0)
    a = ap.parse_args()

    m = mavutil.mavlink_connection(a.url, source_system=255)
    hb = m.wait_heartbeat(timeout=30)
    print(f"heartbeat: sys={m.target_system} type={hb.type} autopilot={hb.autopilot}")
    assert hb.autopilot == mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA, "not ArduPilot"

    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE, 0,
                            mavutil.mavlink.MAVLINK_MSG_ID_AUTOPILOT_VERSION, 0, 0, 0, 0, 0, 0)
    v = wait_msg(m, "AUTOPILOT_VERSION").flight_sw_version
    ver = f"{v >> 24 & 0xFF}.{v >> 16 & 0xFF}.{v >> 8 & 0xFF}"
    print("firmware:", ver)

    m.mav.request_data_stream_send(m.target_system, m.target_component,
                                   mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)

    # Wait for EKF3 GPS position lock before arming.
    t0 = time.time()
    while time.time() - t0 < a.timeout:
        m.set_mode("GUIDED")
        m.arducopter_arm()
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=2)
        if hb and m.motors_armed():
            break
        time.sleep(1)
    else:
        raise TimeoutError("failed to arm (EKF/GPS not ready?)")
    print(f"armed in mode {m.flightmode} after {time.time() - t0:.1f} s")

    m.mav.command_long_send(m.target_system, m.target_component,
                            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, a.alt)
    msg = wait_msg(m, "GLOBAL_POSITION_INT", timeout=60,
                   cond=lambda g: g.relative_alt / 1000.0 > 0.95 * a.alt)
    print(f"takeoff OK: rel_alt = {msg.relative_alt / 1000.0:.2f} m")

    m.set_mode("LAND")
    wait_msg(m, "HEARTBEAT", timeout=90, cond=lambda h: not (h.base_mode & 128))
    print("landed and disarmed")
    print("SMOKE OK", ver)
    return 0


if __name__ == "__main__":
    sys.exit(main())
