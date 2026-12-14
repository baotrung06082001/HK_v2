from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_detection import multiscale as ms  # noqa: E402
from drone_detection.config import DetectorConfig  # noqa: E402


def d(*rows):
    return np.array(rows, np.float32).reshape(-1, 6)


class TestMerge(unittest.TestCase):
    def test_big_coarse_replaces_sahi_pieces(self):
        fine = d([100, 300, 640, 700, .8, 0], [600, 300, 1300, 700, .7, 0], [1350, 50, 1370, 62, .5, 0])
        coarse = d([95, 290, 1310, 720, .9, 0])
        out = ms.merge(fine, coarse, 256)
        self.assertEqual(len(out), 2)                              # keep large coarse box and distant small target
        np.testing.assert_allclose(out[0, :4], coarse[0, :4])
        self.assertTrue(any(abs(r[0] - 1350) < 1 for r in out))

    def test_small_coarse_duplicate_keeps_fine(self):
        fine = d([500, 500, 540, 530, .6, 0])
        coarse = d([498, 501, 541, 532, .4, 0], [10, 10, 30, 25, .3, 0])
        out = ms.merge(fine, coarse, 256)
        self.assertEqual(len(out), 2)
        self.assertTrue(any(np.allclose(r[:4], fine[0, :4]) for r in out))
        self.assertTrue(any(np.allclose(r[:4], [10, 10, 30, 25]) for r in out))

    def test_empty_inputs(self):
        self.assertEqual(ms.merge(d(), d(), 256).shape, (0, 6))
        self.assertEqual(len(ms.merge(d([0, 0, 10, 10, .5, 0]), d(), 256)), 1)
        self.assertEqual(len(ms.merge(d(), d([0, 0, 400, 300, .5, 0]), 256)), 1)


class TestConfig(unittest.TestCase):
    def test_roi_apparent_arg(self):
        args = DetectorConfig(compute="cpu").tracker_args()
        self.assertEqual(args[args.index("--roi_apparent") + 1], "64")
        args = DetectorConfig(compute="cpu", extra_tracker_args=("--roi_apparent", "40")).tracker_args()
        self.assertEqual(args[len(args) - 1 - args[::-1].index("--roi_apparent") + 1], "40")   # trailing extra arg wins


class TestWrapper(unittest.TestCase):
    def test_calls_inner_and_coarse(self):
        calls = []

        def run_yolo(model, img, conf, iou, imgsz, ox=0, oy=0, kw=None):
            calls.append(imgsz)
            return d([0, 0, 900, 700, .9, 0]) if imgsz == 640 else d()

        inner = lambda model, frame, conf, iou, kw=None: d([0, 0, 400, 300, .8, 0])  # noqa: E731
        m = ms.MultiScaleFull(inner, run_yolo, 1472, 640, 256)
        out = m(None, None, .25, .5)
        self.assertEqual(calls, [640])
        self.assertEqual(len(out), 1)
        self.assertEqual(m.n_big, 1)
        m2 = ms.MultiScaleFull(None, run_yolo, 1472, 640, 256)     # without SAHI: fine pass uses original full-frame imgsz
        m2(None, None, .25, .5)
        self.assertEqual(calls[-2:], [1472, 640])

    def test_install_and_disable(self):
        class T:
            sahi_detector = None
        t = T()
        ms.install(t, DetectorConfig(compute="cpu", coarse_imgsz=0))
        self.assertIsNone(t.sahi_detector)
        ms.install(t, DetectorConfig(compute="cpu"))
        self.assertIsInstance(t.sahi_detector, ms.MultiScaleFull)
        first = t.sahi_detector
        ms.install(t, DetectorConfig(compute="cpu"))
        self.assertIs(t.sahi_detector, first)                      # do not double-wrap


if __name__ == "__main__":
    unittest.main()
