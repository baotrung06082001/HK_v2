"""chase_node — EKF + 60 s prediction + planner + mission logic, wiring ROS 2 to core.pipeline.ChasePipeline.

Inputs : /chase/isac/measurement (JSON Measurement), /chase/drone/state (Odometry ENU), /chase/drone/ready (Bool)
Outputs: /chase/prediction (JSON 120 rows + sigma, GPS/NED), /chase/prediction/path (Path ENU), /chase/car/estimate (Odometry),
         /chase/plan (JSON PlanTable ENU, after Go only), /chase/plan/path (Path), /chase/status (JSON, 2 Hz),
         /chase/plan/preview (JSON PlanTable, pre-Go GUI preview only; disable with -p preview_plan:=false)
Service: /chase/go (std_srvs/Trigger) = "Let's go". Or auto-Go: auto_go_after_s >= 0 s after drone READY and EKF initialized.

Planner parameters: preset "standard" (camera drone, default PlannerParams) or "fpv", then override individual fields via
ROS parameters `planner.<field_name>` (e.g., -p planner.offset_dx_m:=-20.0).
Run: .venv/bin/python -m ros2_nodes.chase_node --ros-args -p use_sim_time:=true -p auto_go_after_s:=8.0
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as PathMsg
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger

from core.ekf import TrackerConfig
from core.geo import GeoFrame
from core.mission import PHASE_TRACKING
from core.pipeline import ChasePipeline, PipelineConfig
from core.planner_api import DroneState, PlannerParams
from core.visual import quat_to_R
from ros2_nodes.codec import (FRAME_ENU, S_GO, T_CAR_EST, T_DRONE_READY, T_DRONE_STATE, T_IMPACT, T_MEAS, T_PLAN, T_PLAN_PATH, T_PLAN_PREVIEW,
                              T_PRED, T_PRED_PATH, T_STATUS, T_CAM_DET, T_ZOOM, T_BEHAVIOR, detection_from_json, measurement_from_json,
                              plan_to_json, prediction_to_json, status_to_json, vf_overrides_from_env,
                              drop_windows_from_env, follow_factory_from_env)

ROOT = Path(__file__).resolve().parents[1]
LATCHED = QoSProfile(depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)


def planner_params(preset: str, overrides: dict) -> PlannerParams:
    if preset == "fpv":
        base = PlannerParams.fpv(20.0)
    elif preset == "standard":
        base = PlannerParams()
    else:
        raise ValueError(f"unknown preset: {preset!r}")
    return replace(base, **overrides)


def planner_overrides(node: Node) -> dict:
    """ROS parameters `planner.<field>` -> PlannerParams override dict (unknown field raises to catch typos)."""
    names = {f.name for f in fields(PlannerParams)}
    out = {}
    for name, prm in node.get_parameters_by_prefix("planner").items():
        if name not in names:
            raise ValueError(f"planner.{name}: not a field of PlannerParams")
        out[name] = prm.value
    return out


class ChaseNode(Node):
    def __init__(self) -> None:
        super().__init__("chase", allow_undeclared_parameters=True, automatically_declare_parameters_from_overrides=True)
        g = lambda name, default: self.get_parameter_or(name, rclpy.Parameter(name, value=default)).value
        origin = g("origin_json", str(ROOT / "configs" / "origin.json"))
        tracker_yaml = g("tracker_yaml", str(ROOT / "configs" / "tracker_default.yaml"))
        preset = g("planner_preset", "standard")
        self.auto_go_after = float(g("auto_go_after_s", -1.0))
        cfg = PipelineConfig(predict_period_s=1.0 / float(g("predict_rate_hz", 10.0)),
                             plan_period_s=1.0 / float(g("plan_rate_hz", 1.5)),
                             closed_loop=bool(g("closed_loop", False)),
                             preview_plan=bool(g("preview_plan", True)),
                             lock_approach=bool(g("lock_approach", True)),
                             lock_abort_m=float(g("lock_abort_m", 15.0)),
                             lock_abort_mps=float(g("lock_abort_mps", 6.0)),
                             visual_correction=bool(g("visual_correction", True)),
                             follow_a_max_mps2=float(g("follow_a_max_mps2", 3.0)),
                             follow_j_max_mps3=float(g("follow_j_max_mps3", 4.0)),
                             v_max_target_mps=float(g("target_v_max_mps", 40.0)) or None)
        prm = planner_params(preset, planner_overrides(self))
        self.frame = GeoFrame.from_json(origin)
        tcfg = replace(TrackerConfig.from_yaml(tracker_yaml), model="auto")
        self.pipe = ChasePipeline(self.frame, tcfg, prm, cfg=cfg, clock="SIM")
        self._drop_det = drop_windows_from_env()
        if self._drop_det:
            self.get_logger().info(f"TEST: detections dropped in windows (s after behaviour start): {self._drop_det}")
        ff = follow_factory_from_env()
        if ff is not None:                            # custom behavior override for the Follow and film slot (BEHAVIOR_GUIDE.md)
            self.pipe.behavior._follow_factory = ff
            self.get_logger().info(f"Follow and film implementation (DRONE_CHASE_FOLLOW_IMPL): {ff.__module__}.{ff.__name__}")
        vf_over = vf_overrides_from_env()
        if vf_over:                                   # override VisualFollowConfig (Follow and film) via environment variable
            from core.visual_follow import VisualFollow, VisualFollowConfig
            vf_cfg = replace(VisualFollowConfig(), **vf_over)
            self.pipe.behavior._follow_factory = lambda: VisualFollow(vf_cfg)
            self.get_logger().info(f"Follow and film config overrides (DRONE_CHASE_VF): {vf_over}")
        self.get_logger().info(f"planner preset {preset} + {planner_overrides(self) or 'no overrides'}; warming up solver...")
        self.pipe.planner.warmup(prm)
        self._n_notes = 0
        self._poses: deque = deque(maxlen=60)        # (t, p_enu, quat) drone pose history (~3 s at 20 Hz) for bbox timestamp matching
        self.get_logger().info(f"ready (closed_loop={cfg.closed_loop}, lock_approach={cfg.lock_approach}, "
                               f"auto_go_after_s={self.auto_go_after})")

        self.drone = None
        self.t_ready = None
        self._last_pred = self._last_plan = self._last_preview = 0
        self.pub_pred = self.create_publisher(String, T_PRED, 10)
        self.pub_pred_path = self.create_publisher(PathMsg, T_PRED_PATH, 10)
        self.pub_est = self.create_publisher(Odometry, T_CAR_EST, 10)
        self.pub_plan = self.create_publisher(String, T_PLAN, 10)
        self.pub_plan_path = self.create_publisher(PathMsg, T_PLAN_PATH, 10)
        self.pub_preview = self.create_publisher(String, T_PLAN_PREVIEW, 10)
        self.pub_status = self.create_publisher(String, T_STATUS, 10)
        self.create_subscription(String, T_MEAS, self._on_meas, 100)
        self.create_subscription(Odometry, T_DRONE_STATE, self._on_drone, 10)
        self.create_subscription(Bool, T_DRONE_READY, self._on_ready, LATCHED)
        self.create_subscription(String, T_CAM_DET, self._on_detection, 10)      # bbox -> Zoom (core/zoom.py)
        self.create_subscription(Float32, T_ZOOM, self._on_zoom, LATCHED)
        self.create_subscription(String, T_BEHAVIOR, self._on_behavior, 10)    # post-arrival breakpoint -> next behavior
        self.create_subscription(String, T_IMPACT, self._on_impact, 10)        # physical collision notification
        self.create_service(Trigger, S_GO, self._on_go)
        self.create_timer(0.1, self._tick)
        self.create_timer(0.5, self._publish_status)

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ------------------------------------------------------------------ callback
    def _on_meas(self, m: String) -> None:
        try:
            self.pipe.ingest(measurement_from_json(m.data))
        except Exception as e:
            self.get_logger().warn(f"bad measurement: {e}")

    def _pose_at(self, t: float):
        """Return (p_enu, R_body) closest to image timestamp t (~3 s history); None if delta > 0.1 s."""
        if not self._poses:
            return None
        k = min(range(len(self._poses)), key=lambda i: abs(self._poses[i][0] - t))
        tk, p, q = self._poses[k]
        return (p, quat_to_R(*q)) if abs(tk - t) <= 0.1 else None

    def _on_detection(self, m: String) -> None:
        try:
            d = detection_from_json(m.data)
            bs = self.pipe.behavior.t_start_s
            if self._drop_det and bs is not None and any(a <= float(d["t"]) - bs < b for a, b in self._drop_det):
                d = dict(d, state="LOST", bbox=None, conf=None)      # test hook: simulate lost bbox (DRONE_CHASE_DROP_DET)
            self.pipe.add_detection(d, self._pose_at(float(d["t"])))
        except Exception as e:
            self.get_logger().warn(f"bad detection: {e}")
            return
        if self.pipe.fast_replan and self.drone is not None:     # LAST_PHASE: replan and publish immediately without waiting for 10 Hz tick
            t = self.now()
            self.pipe.step(t, replace(self.drone, t_s=t))
            self._publish_plan()

    def _on_zoom(self, m: Float32) -> None:
        v = float(m.data)
        self.pipe.set_zoom(v if math.isfinite(v) and v >= 0 else None)

    def _on_behavior(self, m: String) -> None:
        try:
            self.pipe.begin_behavior(m.data.strip(), self.now())      # pipeline notes are logged automatically by the node
        except Exception as e:
            self.get_logger().warn(f"bad behavior {m.data!r}: {e}")

    def _on_impact(self, _m: String) -> None:
        t = self.now()
        d = None if self.drone is None else replace(self.drone, t_s=t)
        self.pipe.on_impact(t, d)
        self._publish_plan()

    def _on_drone(self, m: Odometry) -> None:
        p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.drone = DroneState(t_s=self.now(), p_enu=np.array([p.x, p.y, p.z]), v_enu=np.array([v.x, v.y, v.z]), yaw_rad=yaw)
        st = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        self._poses.append((st, self.drone.p_enu.copy(), (q.x, q.y, q.z, q.w)))
        self.pipe.add_drone_state(st, self.drone.p_enu, self.drone.v_enu, (q.x, q.y, q.z, q.w))   # LAST_PHASE: interpolate at image timestamp

    def _on_ready(self, m: Bool) -> None:
        if m.data and self.t_ready is None:
            self.t_ready = self.now()
            self.get_logger().info("drone READY at the hold point")

    def _go(self) -> str:
        if self.drone is None:
            raise ValueError("drone state not yet available")
        d = self.drone
        return self.pipe.go(self.now(), replace(d, t_s=self.now()))

    def _on_go(self, req, res):
        try:
            res.message, res.success = self._go(), True
            self._publish_plan()
            self._publish_status()
        except ValueError as e:
            res.message, res.success = str(e), False
        self.get_logger().info(f"/chase/go: {res.message}")
        return res

    # ------------------------------------------------------------------ 10 Hz
    def _tick(self) -> None:
        t = self.now()
        if self.auto_go_after >= 0 and self.t_ready is not None and self.pipe.can_go and \
                t >= self.t_ready + self.auto_go_after and self.drone is not None:
            self.get_logger().info(self._go())
        if self.drone is not None:
            self.pipe.step(t, replace(self.drone, t_s=t))
        new = self.pipe.n_notes - self._n_notes
        if new > 0:
            for msg in self.pipe.notes[-min(new, len(self.pipe.notes)):]:
                if not msg.startswith("Go t="):           # Go message already logged in _go()
                    self.get_logger().info(msg)
            self._n_notes = self.pipe.n_notes
        if self.pipe.pred_version != self._last_pred:
            self._last_pred = self.pipe.pred_version
            self.pub_pred.publish(String(data=prediction_to_json(self.pipe.table())))
            self.pub_pred_path.publish(self._path(self.pipe.pred.t_s, self.pipe.pred.p_enu))
        self._publish_plan()
        if self.pipe.preview is not None and self.pipe.preview_version != self._last_preview:
            self._last_preview = self.pipe.preview_version
            self.pub_preview.publish(String(data=plan_to_json(self.pipe.preview)))
        est = self.pipe.estimate(t)
        if est is not None:
            od = Odometry()
            od.header.stamp = self.get_clock().now().to_msg()
            od.header.frame_id, od.child_frame_id = FRAME_ENU, "car_estimate"
            od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.position.z = map(float, est.p_enu)
            if math.isfinite(est.psi_rad):
                od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(est.psi_rad / 2), math.cos(est.psi_rad / 2)
            od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.linear.z = map(float, est.v_enu)
            self.pub_est.publish(od)

    def _publish_plan(self) -> None:
        if self.pipe.plan_version == self._last_plan or self.pipe.plan is None or self.pipe.phase == PHASE_TRACKING:
            return
        self._last_plan = self.pipe.plan_version
        self.pub_plan.publish(String(data=plan_to_json(self.pipe.plan)))
        self.pub_plan_path.publish(self._path(self.pipe.plan.t_s, self.pipe.plan.p_enu))

    def _path(self, t_s, p_enu) -> PathMsg:
        path = PathMsg()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = FRAME_ENU
        for p in p_enu:
            ps = PoseStamped()
            ps.header.frame_id = FRAME_ENU
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, p)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        return path

    def _publish_status(self) -> None:
        self.pub_status.publish(String(data=status_to_json(self.pipe.status(), dict(t=self.now(), drone_ready=self.t_ready is not None))))


def main() -> None:
    rclpy.init()
    node = ChaseNode()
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
