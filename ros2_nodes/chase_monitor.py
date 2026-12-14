from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from rclpy.node import Node
from std_msgs.msg import String

from ros2_nodes.chase_node import planner_overrides, planner_params
from ros2_nodes.codec import T_CAM_DET, T_CAM_IMAGE, T_CAR_TRUTH, T_DRONE_STATE, T_IMPACT, T_STATUS, detection_from_json
from ros2_nodes.eval_core import ChaseMetrics, DetectionStats, detect_red_blob, quat_to_R


class ChaseMonitor(Node):
    def __init__(self) -> None:
        super().__init__("chase_monitor", allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)
        g = lambda name, default: self.get_parameter_or(name, rclpy.Parameter(name, value=default)).value
        self.prm = planner_params(g("planner_preset", "standard"), planner_overrides(self))
        self.out_dir = Path(g("out_dir", "/tmp/drone_chase_sim"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_after_go = float(g("run_after_go_s", 0.0))
        self.m = ChaseMetrics(self.prm, pos_tol_m=float(g("pos_tol_m", 3.0)), vel_tol_mps=float(g("vel_tol_mps", 2.0)))
        self.car = self.drone = None
        self.status = {}
        self.vf_rows = []                              # Visual follow status history for behavior_status.csv
        self.plan_status = {}
        self.done = False
        self.create_subscription(Odometry, T_CAR_TRUTH, self._on_car, 10)
        self.create_subscription(Odometry, T_DRONE_STATE, self._on_drone, 10)
        self.create_subscription(String, T_STATUS, self._on_status, 10)
        self.snapshot_period = float(g("snapshot_period_s", 5.0))
        self._next_snap = -math.inf
        self.cam = dict(n_img=0, n_img_after_arrive=0, n_visible_after_arrive=0, n_geom_in_img_out=0,
                        n_geom_out_img_in=0, last_blob=None, snapshots=[])
        self.create_subscription(Image, T_CAM_IMAGE, self._on_image, 2)
        self.det = DetectionStats()                      # Detector (YOLO) statistics after Go vs. geometric FOV
        self.last_det = None
        self.create_subscription(String, T_CAM_DET, self._on_det, 10)
        self.pub_impact = self.create_publisher(String, T_IMPACT, 10)
        self.impact = dict(hit=False, t_s=None, d_car_m=None, count=0, first_pair=None)
        self._gz_node = self._subscribe_gz_contact(str(g("gz_world", "chase")), str(g("gz_target_model", "Target")))
        self.create_timer(0.1, self._tick)
        self.create_timer(5.0, self._log)

    def _subscribe_gz_contact(self, world: str, target_model: str):
        """Subscribe to Gazebo contact sensor on target model to detect real physical impact."""
        try:
            if "/usr/lib/python3/dist-packages" not in sys.path:
                sys.path.append("/usr/lib/python3/dist-packages")
            from gz.msgs10.contacts_pb2 import Contacts
            from gz.transport13 import Node as GzNode
            gz_node = GzNode()
            topic = f"/world/{world}/model/{target_model}/link/body/sensor/impact_contact/contact"
            ok = gz_node.subscribe(Contacts, topic, self._on_gz_contact)
            if ok:
                self.get_logger().info(f"impact contact listener active on {topic}")
            return gz_node
        except Exception as e:
            self.get_logger().warning(f"impact contact listener unavailable: {e}")
            return None

    def _on_gz_contact(self, msg) -> None:
        if self.done or self.m.t_go is None:
            return
        for c in msg.contact:
            c1 = getattr(c.collision1, "name", "")
            c2 = getattr(c.collision2, "name", "")
            low = (c1 + " " + c2).lower()
            if any(k in low for k in ("ground", "road", "workshop", "base::")):
                continue
            self.impact["count"] += 1
            if not self.impact["hit"]:
                t_hit = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nsec if msg.header.stamp.sec else self.now()
                d_now = float(np.linalg.norm(self.drone[0] - self.car[0])) if (self.drone and self.car) else None
                self.impact["hit"] = True
                self.impact["t_s"] = round(float(t_hit), 4)
                self.impact["d_car_m"] = None if d_now is None else round(d_now, 4)
                self.impact["first_pair"] = [c1, c2]
                self.pub_impact.publish(String(data=json.dumps(self.impact)))
                self.get_logger().info(
                    f"IMPACT DETECTED at t = {t_hit:.3f} s (d_car = {d_now if d_now is not None else -1:.3f} m, "
                    f"pair = {c1} <-> {c2})"
                )

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def _unpack(m: Odometry):
        p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
        return np.array([p.x, p.y, p.z]), (q.x, q.y, q.z, q.w), np.array([v.x, v.y, v.z])

    def _on_car(self, m: Odometry) -> None:
        self.car = self._unpack(m)

    def _on_drone(self, m: Odometry) -> None:
        self.drone = self._unpack(m)

    def _on_status(self, m: String) -> None:
        self.status = json.loads(m.data)
        if "vf_mode" in self.status:
            s = self.status
            ve, vc = s.get("vf_v_target_enu") or [None, None], s.get("vf_v_cmd_enu") or [None, None, None]
            self.vf_rows.append([round(self.now(), 3), s.get("vf_mode"), s.get("vf_h_meas"), s.get("vf_h_target"),
                                 s.get("vf_r_target_m"), s.get("vf_err_m"), ve[0], ve[1], vc[0], vc[1], s.get("vf_used"),
                                 s.get("vf_size_rejected"), s.get("vf_resync"), s.get("vf_holds"), s.get("zoom_target")])
        if self.m.t_go is None and self.status.get("t_go") is not None:
            self.m.t_go = float(self.status["t_go"])
            self.get_logger().info(f"Go detected at t = {self.m.t_go:.2f}")
        ps = self.status.get("plan_status")
        if self.m.t_go is not None and ps:
            self.plan_status[ps] = self.plan_status.get(ps, 0) + 1

    def _on_image(self, m: Image) -> None:
        if self.done or m.encoding not in ("rgb8", "bgr8") or m.step < 3 * m.width:
            return
        rgb = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :3 * m.width].reshape(m.height, m.width, 3)
        if m.encoding == "bgr8":
            rgb = rgb[..., ::-1]
        blob = detect_red_blob(rgb)
        c = self.cam
        c["n_img"] += 1
        c["last_blob"] = blob
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        go, arr = self.m.t_go, self.m.t_arrive
        if go is not None and arr is not None and t >= go + arr and self.m.rows:
            c["n_img_after_arrive"] += 1
            c["n_visible_after_arrive"] += blob is not None
            geom_in = self.m.rows[-1][ChaseMetrics.COLUMNS.index("fov_margin_deg")] >= 0.0
            c["n_geom_in_img_out"] += geom_in and blob is None
            c["n_geom_out_img_in"] += (not geom_in) and blob is not None
        if self.snapshot_period > 0 and go is not None and t >= self._next_snap:
            self._next_snap = t + self.snapshot_period
            path = self.out_dir / f"camera_{t - go:+07.1f}s.png"
            try:
                from PIL import Image as PILImage
                PILImage.fromarray(np.ascontiguousarray(rgb)).save(path)
                c["snapshots"].append(path.name)
            except Exception as e:                       # Ignore missing PIL or write errors
                self.get_logger().warning(f"snapshot failed: {e}")

    def _on_det(self, m: String) -> None:
        if self.done:
            return
        try:
            d = detection_from_json(m.data)
        except ValueError:
            return
        self.last_det = d
        if self.m.t_go is not None and d["t"] >= self.m.t_go:
            geom = self.m.rows[-1][ChaseMetrics.COLUMNS.index("fov_margin_deg")] >= 0.0 if self.m.rows else None
            self.det.add(d, geom)

    def _tick(self) -> None:
        if self.car is None or self.drone is None or self.done:
            return
        t = self.now()
        cp, cq, cv = self.car
        psi = 2.0 * math.atan2(cq[2], cq[3])
        p, q, v = self.drone
        self.m.add(t, p, v, quat_to_R(*q), cp, cv, psi)
        if self.run_after_go > 0 and self.m.t_go is not None and t >= self.m.t_go + self.run_after_go:
            self.finish()

    def _log(self) -> None:
        if self.m.rows and not self.done:
            r = dict(zip(ChaseMetrics.COLUMNS, self.m.rows[-1]))
            self.get_logger().info(f"phase={self.status.get('phase')} plan={self.status.get('plan_status')} "
                                   f"d_car={r['d_car_m']:.1f} m d_follow={r['d_follow_m']:.1f} m dv={r['dv_mps']:.1f} m/s "
                                   f"fov={r['fov_margin_deg']:.0f}° "
                                   f"cam={'car' if self.cam['last_blob'] else '-'} "
                                   f"det={self._det_text()} "
                                   f"t_arrive={self.m.t_arrive}")

    def _det_text(self) -> str:
        d = self.last_det
        if d is None:
            return "-"
        return f"{d['state']}" + (f"({d['conf']:.2f})" if d.get("conf") is not None and d.get("bbox") else "")

    def finish(self) -> dict:
        self.done = True
        s = self.m.summary()
        c = {k: v for k, v in self.cam.items() if k != "last_blob"}
        n = c["n_img_after_arrive"]
        c["visible_ratio_after_arrive"] = c["n_visible_after_arrive"] / n if n else None
        s.update(plan_status_counts=self.plan_status, final_status=self.status, camera=c,
                 detection=self.det.summary(), impact=self.impact)
        with (self.out_dir / "chase_monitor.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(ChaseMetrics.COLUMNS)
            w.writerows(self.m.rows)
        if self.vf_rows:
            with (self.out_dir / "behavior_status.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_s", "mode", "h_meas", "h_target", "r_target_m", "err_m", "v_target_E", "v_target_N",
                            "v_cmd_E", "v_cmd_N", "used", "size_rejected", "resync", "holds", "zoom_target"])
                w.writerows(self.vf_rows)
        (self.out_dir / "chase_summary.json").write_text(json.dumps(s, indent=2))
        print("SUMMARY " + json.dumps(s), flush=True)
        return s


def main() -> None:
    rclpy.init()
    node = ChaseMonitor()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if not node.done:
            node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
