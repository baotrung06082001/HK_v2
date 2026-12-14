from __future__ import annotations

import numpy as np

IOS_DROP = 0.5        # drop fine boxes with >= 50% of their area inside a large coarse box
IOU_DUP = 0.5         # deduplicate small coarse boxes overlapping fine boxes (IoU >= 0.5), keeping fine


def _inter(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise intersection area (Na, Nb) for xyxy boxes."""
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return ix * iy


def _area(a: np.ndarray) -> np.ndarray:
    return np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)


def merge(fine: np.ndarray, coarse: np.ndarray, large_px: float) -> np.ndarray:
    """Merge fine and coarse (N, 6) [x1, y1, x2, y2, conf, cls] detections in original image coordinates."""
    fine = np.asarray(fine, np.float32).reshape(-1, 6)
    coarse = np.asarray(coarse, np.float32).reshape(-1, 6)
    side = np.maximum(coarse[:, 2] - coarse[:, 0], coarse[:, 3] - coarse[:, 1])
    big, small = coarse[side >= large_px], coarse[side < large_px]
    if len(big) and len(fine):
        ios = _inter(fine, big) / np.maximum(_area(fine), 1e-6)[:, None]
        fine = fine[ios.max(1) < IOS_DROP]
    if len(small) and len(fine):
        it = _inter(small, fine)
        iou = it / np.maximum(_area(small)[:, None] + _area(fine)[None, :] - it, 1e-6)
        small = small[iou.max(1) < IOU_DUP]
    return np.concatenate([big, fine, small]).astype(np.float32).reshape(-1, 6)


class MultiScaleFull:
    """Multi-scale full-frame detector callable matching SahiDetector: (model, frame, conf, iou, kw) -> (N, 6)."""

    def __init__(self, inner, run_yolo, imgsz_fine: int, imgsz_coarse: int = 640, large_px: float = 256.0):
        self.inner, self.run_yolo = inner, run_yolo
        self.imgsz_fine, self.imgsz_coarse, self.large_px = int(imgsz_fine), int(imgsz_coarse), float(large_px)
        self.n_big = 0                     # diagnostic counter for frames with large coarse detections

    def __call__(self, model, frame, conf, iou, kw=None):
        fine = (self.inner(model, frame, conf, iou, kw) if self.inner is not None
                else self.run_yolo(model, frame, conf, iou, self.imgsz_fine, kw=kw))
        coarse = self.run_yolo(model, frame, conf, iou, self.imgsz_coarse, kw=kw)
        out = merge(fine, coarse, self.large_px)
        self.n_big += bool(len(coarse)) and bool((np.maximum(coarse[:, 2] - coarse[:, 0],
                                                            coarse[:, 3] - coarse[:, 1]) >= self.large_px).any())
        return out


def install(tracker, cfg) -> None:
    """Attach MultiScaleFull to a DuckTracker instance (no-op if cfg.coarse_imgsz <= 0)."""
    if cfg.coarse_imgsz <= 0 or isinstance(tracker.sahi_detector, MultiScaleFull):
        return
    from duck_tracking import run_yolo
    tracker.sahi_detector = MultiScaleFull(tracker.sahi_detector, run_yolo, cfg.imgsz, cfg.coarse_imgsz,
                                           cfg.coarse_large_px)
