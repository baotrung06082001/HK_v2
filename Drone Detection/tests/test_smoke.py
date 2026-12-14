from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from drone_detection import DetectorConfig, DroneTracker  # noqa: E402

SAMPLE = ROOT / "samples/v9_gazebo_1.mp4"


class TestConfig(unittest.TestCase):
    def test_gpu_args_match_hk_new(self):
        # Default GPU tracker arguments (SAHI + centroid association).
        self.assertEqual(DetectorConfig(compute="gpu").tracker_args(), [
            "--imgsz", "1472", "--ego", "phase", "--sahi", "--sahi_slice_size", "640",
            "--sahi_imgsz", "1472", "--sahi_overlap", "0.1", "--sahi_batch_size", "1",
            "--asso_func", "centroid", "--roi_apparent", "64"])

    def test_cpu_has_no_sahi(self):
        self.assertNotIn("--sahi", DetectorConfig(compute="cpu").tracker_args())

    def test_weights_present(self):
        self.assertTrue(DetectorConfig().model_path.is_file())


@unittest.skipUnless(SAMPLE.is_file(), "sample video missing")
class TestTrackerOnSample(unittest.TestCase):
    def test_cpu_runs_and_returns_valid_boxes(self):
        cap = cv2.VideoCapture(str(SAMPLE))
        trk = DroneTracker(DetectorConfig(compute="cpu"), fps=20.0)
        dets = []
        for i in range(30):
            ok, frame = cap.read()
            self.assertTrue(ok)
            dets.append(trk.step(frame, i / 20.0))
        cap.release()
        h, w = frame.shape[:2]
        for d in dets:
            self.assertIsInstance(d.state, str)
            if d.bbox is not None:
                x1, y1, x2, y2 = d.bbox
                self.assertEqual(d.state, "TRACK")
                self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h)
                self.assertIsNotNone(d.track_id)


if __name__ == "__main__":
    unittest.main()
