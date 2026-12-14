from __future__ import annotations

import threading
import time
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from ros2_nodes.codec import T_CAM_DET, T_CAM_IMAGE, detection_to_json
from ros2_nodes.detector_core import DEFAULT_DETECTOR_DIR, DetectorCore, image_to_bgr, load_tracker


class DetectorNode(Node):
    def __init__(self) -> None:
        super().__init__("detector")
        g = lambda name, default: self.declare_parameter(name, default).value
        ddir = Path(g("detector_dir", str(DEFAULT_DETECTOR_DIR)))
        compute = g("compute", "gpu")
        fps = float(g("camera_fps", 60.3))
        model = str(g("model", ""))              # Empty string uses default weights/best.pt
        self.get_logger().info(f"loading Drone Detection from {ddir} (compute={compute}, "
                               f"model={model or 'default weights/best.pt'}) ...")
        self.core = DetectorCore(load_tracker(ddir, compute, fps, model))
        self.pub = self.create_publisher(String, T_CAM_DET, 10)
        self.create_subscription(Image, T_CAM_IMAGE, self._on_image, qos_profile_sensor_data)
        self._lock = threading.Lock()
        self._latest = None
        self._event = threading.Event()
        self._stop = False
        self._n_in = self._n_drop = 0
        self._last_log, self._last_n = time.monotonic(), 0
        self._ms = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.get_logger().info("ready: waiting for camera images")

    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_image(self, m: Image) -> None:
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        with self._lock:
            self._n_in += 1
            self._n_drop += self._latest is not None
            self._latest = (bytes(m.data), m.width, m.height, m.step, m.encoding, t)
        self._event.set()

    def _run(self) -> None:
        while not self._stop:
            if not self._event.wait(0.5):
                continue
            with self._lock:
                item, self._latest = self._latest, None
                self._event.clear()
            if item is None:
                continue
            data, w, h, step, enc, t = item
            try:
                d = self.core.process(image_to_bgr(data, w, h, step, enc), t, now=self.now())
            except Exception as e:                       # noqa: BLE001 - keep node alive if a single frame fails
                self.get_logger().error(f"detector: {type(e).__name__}: {e}")
                continue
            if self._stop or not rclpy.ok():
                break
            try:
                self.pub.publish(String(data=detection_to_json(d)))
            except Exception:                            # noqa: BLE001 - ignore publish error during shutdown
                break
            self._ms.append(d["pipeline_ms"])
            self._log(d)

    def _log(self, d: dict) -> None:
        now = time.monotonic()
        if now - self._last_log < 5.0:
            return
        n = self.core.n - self._last_n
        ms = sorted(self._ms)
        self.get_logger().info(f"{n / (now - self._last_log):.1f} frame/s, pipeline median {ms[len(ms) // 2]:.0f} ms, "
                               f"images in {self._n_in}, dropped {self._n_drop}, TRACK {self.core.n_track}/{self.core.n}, "
                               f"last {d['state']} conf={d['conf']} bbox={d['bbox']}")
        self._last_log, self._last_n, self._ms = now, self.core.n, []

    def close(self) -> None:
        self._stop = True
        self._event.set()
        self.thread.join(timeout=2.0)


def main() -> None:
    rclpy.init()
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:                                    # Exit quietly if ROS context shut down via SIGTERM
        if rclpy.ok():
            raise
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
