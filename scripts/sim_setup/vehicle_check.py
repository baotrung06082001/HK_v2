from __future__ import annotations

import argparse
import json
import math
import sys
import time
from statistics import mean, pstdev

from pymavlink import mavutil

G = 9.80665


def wait(m, typ, timeout=10.0, cond=lambda _m: True):
    t_end = time.time() + timeout
    while time.time() < t_end:
        msg = m.recv_match(type=typ, blocking=True, timeout=0.5)
        if msg is not None and cond(msg):
            return msg
    raise TimeoutError(f"did not receive {typ} within {timeout} s")


def collect(m, dur, types):
    out = {t: [] for t in types}
    t_end = time.time() + dur
    while time.time() < t_end:
        msg = m.recv_match(type=types, blocking=True, timeout=0.2)
        if msg is not None:
            out[msg.get_type()].append((time.time(), msg))
    return out


def get_param(m, name, timeout=5.0):
    m.mav.param_request_read_send(m.target_system, m.target_component, name.encode(), -1)
    msg = wait(m, "PARAM_VALUE", timeout, cond=lambda p: p.param_id.rstrip("\x00") == name)
    return float(msg.param_value)


def set_vel_ned(m, vn, ve, vd):
    mask = 0b1101_1100_0111          # velocity-only mask (ignore position, accel, yaw, yaw rate)
    m.mav.set_position_target_local_ned_send(0, m.target_system, m.target_component, mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                                             mask, 0, 0, 0, vn, ve, vd, 0, 0, 0, 0, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="tcp:127.0.0.1:5762")
    ap.add_argument("--alt", type=float, default=30.0)
    ap.add_argument("--v-cmd", type=float, default=45.0)
    ap.add_argument("--v-time", type=float, default=25.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res: dict = {}

    for _ in range(60):                       # retry while SITL opens port
        try:
            m = mavutil.mavlink_connection(a.url, source_system=255)   # 255 = SYSID_MYGCS required for RC override
            break
        except OSError:
            time.sleep(1)
    else:
        raise TimeoutError(f"failed to connect to {a.url}")
    m.wait_heartbeat(timeout=60)
    m.mav.request_data_stream_send(m.target_system, m.target_component, mavutil.mavlink.MAV_DATA_STREAM_ALL, 20, 1)
    for msg_id, hz in ((mavutil.mavlink.MAVLINK_MSG_ID_SCALED_IMU, 100), (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 50),
                       (mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 20), (mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 10)):
        m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                                msg_id, int(1e6 / hz), 0, 0, 0, 0, 0)
    t0 = time.time()
    while time.time() - t0 < 120:
        m.set_mode("GUIDED")
        m.arducopter_arm()
        hb = m.recv_match(type="HEARTBEAT", blocking=True, timeout=2)
        if hb and m.motors_armed():
            break
        time.sleep(1)
    else:
        raise TimeoutError("failed to arm")
    m.mav.command_long_send(m.target_system, m.target_component, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, 0, a.alt)
    t_to = time.time()
    wait(m, "GLOBAL_POSITION_INT", 90, cond=lambda g: g.relative_alt / 1000.0 > 0.95 * a.alt)
    res["takeoff_s"] = round(time.time() - t_to, 1)
    print("takeoff", res["takeoff_s"], "s", flush=True)

    # 1) Hover
    d = collect(m, 8.0, ["VFR_HUD", "ATTITUDE", "LOCAL_POSITION_NED"])
    thr = [x.throttle for _, x in d["VFR_HUD"]]
    rr = [math.degrees(x.rollspeed) for _, x in d["ATTITUDE"]]
    pr = [math.degrees(x.pitchspeed) for _, x in d["ATTITUDE"]]
    zz = [-x.z for _, x in d["LOCAL_POSITION_NED"]]
    res["hover"] = dict(throttle_pct=round(mean(thr), 1) if thr else None, thst_hover=round(get_param(m, "MOT_THST_HOVER"), 3),
                        roll_rate_std_dps=round(pstdev(rr), 2) if rr else None, pitch_rate_std_dps=round(pstdev(pr), 2) if pr else None,
                        alt_std_m=round(pstdev(zz), 3) if zz else None)
    print("hover", res["hover"], flush=True)

    # 2) TWR: brief 100% throttle pulse in STABILIZE
    m.mav.rc_channels_override_send(m.target_system, m.target_component, 1500, 1500, 1500, 1500, 0, 0, 0, 0)
    m.set_mode("STABILIZE")
    wait(m, "HEARTBEAT", 5, cond=lambda h: mavutil.mode_string_v10(h) == "STABILIZE")
    for _ in range(5):
        m.mav.rc_channels_override_send(m.target_system, m.target_component, 1500, 1500, 1500, 1500, 0, 0, 0, 0)
        time.sleep(0.1)
    m.mav.rc_channels_override_send(m.target_system, m.target_component, 1500, 1500, 2000, 1500, 0, 0, 0, 0)
    d = collect(m, 0.6, ["SCALED_IMU", "LOCAL_POSITION_NED"])
    m.mav.rc_channels_override_send(m.target_system, m.target_component, 1500, 1500, 1500, 1500, 0, 0, 0, 0)
    m.set_mode("GUIDED")
    m.mav.rc_channels_override_send(m.target_system, m.target_component, 0, 0, 0, 0, 0, 0, 0, 0)
    imu = [(t, -x.zacc / 1000.0) for t, x in d["SCALED_IMU"]]       # mG, FRD z-down: upward thrust gives negative zacc
    pos = [(t, -x.vz) for t, x in d["LOCAL_POSITION_NED"]]
    # Specific thrust decreases roughly linearly with climb speed; extrapolate back to v_climb = 0
    def vz_at(t):
        if not pos:
            return math.nan
        return min(pos, key=lambda p: abs(p[0] - t))[1]
    pts = [(vz_at(t), f) for t, f in imu]
    f_peak = max((f for _, f in pts), default=math.nan)
    i_pk = max(range(len(pts)), key=lambda i: pts[i][1]) if pts else 0
    fit = [(v, f) for v, f in pts[i_pk:] if v == v and v > 1.0]
    f0 = slope = math.nan
    if len(fit) >= 5:
        vx = [v for v, _ in fit]; fy = [f for _, f in fit]
        mv, mf = mean(vx), mean(fy)
        sxx = sum((v - mv) ** 2 for v in vx)
        if sxx > 0:
            slope = sum((v - mv) * (f - mf) for v, f in fit) / sxx
            f0 = mf - slope * mv
    res["twr"] = dict(peak_specific_force_g=round(f_peak, 2), climb_at_peak_mps=round(pts[i_pk][0], 1) if pts else None,
                      static_twr_extrapolated=round(f0, 2) if f0 == f0 else None,
                      dF_per_climb_g_per_mps=round(slope, 3) if slope == slope else None,
                      climb_end_mps=round(max((v for _, v in pos), default=math.nan), 1), n=len(imu))
    print("twr", res["twr"], flush=True)
    for _ in range(100):                       # stop climb after TWR test and hold altitude for 10 s
        set_vel_ned(m, 0.0, 0.0, 0.0)
        time.sleep(0.1)

    # 3) Horizontal speed test (hold initial altitude via vz)
    t_end = time.time() + a.v_time
    samples = []
    z_ref = None
    vz_last = []
    while time.time() < t_end:
        lp = m.recv_match(type="LOCAL_POSITION_NED", blocking=True, timeout=0.2)
        if lp is not None and z_ref is None:
            z_ref = lp.z
        vd = 0.0 if (lp is None or z_ref is None) else max(-3.0, min(3.0, 0.8 * (z_ref - lp.z)))   # hold initial altitude
        set_vel_ned(m, a.v_cmd, 0.0, vd)
        dd = collect(m, 0.2, ["LOCAL_POSITION_NED", "ATTITUDE"])
        for _, x in dd["LOCAL_POSITION_NED"]:
            samples.append(("p", time.time(), math.hypot(x.vx, x.vy), -x.z))
            if time.time() > t_end - 5.0:
                vz_last.append(-x.vz)
        for _, x in dd["ATTITUDE"]:
            samples.append(("a", time.time(), math.degrees(math.acos(max(-1, min(1, math.cos(x.roll) * math.cos(x.pitch))))), 0))
    tl = t_end - 5.0
    v_last = [s[2] for s in samples if s[0] == "p" and s[1] >= tl]
    tilt_last = [s[2] for s in samples if s[0] == "a" and s[1] >= tl]
    alt_all = [s[3] for s in samples if s[0] == "p"]
    v_ss, tilt_ss = (mean(v_last) if v_last else math.nan), (mean(tilt_last) if tilt_last else math.nan)
    k = G * math.tan(math.radians(tilt_ss)) / v_ss ** 2 if v_ss > 1 else math.nan
    res["speed"] = dict(v_cmd_mps=a.v_cmd, v_ss_mps=round(v_ss, 2), v_peak_mps=round(max(s[2] for s in samples if s[0] == "p"), 2),
                        tilt_ss_deg=round(tilt_ss, 1), tilt_max_deg=round(max(s[2] for s in samples if s[0] == "a"), 1),
                        alt_min_m=round(min(alt_all), 1), alt_max_m=round(max(alt_all), 1), drag_k_per_m=round(k, 4),
                        climb_last5s_mps=round(mean(vz_last), 2) if vz_last else None)
    print("speed", res["speed"], flush=True)
    # Brake
    for _ in range(40):
        set_vel_ned(m, 0, 0, 0)
        time.sleep(0.1)
    m.set_mode("LAND")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print("RESULT", json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
