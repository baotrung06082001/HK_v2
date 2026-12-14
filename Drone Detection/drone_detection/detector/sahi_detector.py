"""SAHI slicing/merging with the project's existing Ultralytics model.

Only full-frame detection uses this adapter. Input stays OpenCV BGR; output
is float32 Nx6 [x1,y1,x2,y2,confidence,class] in original image coordinates.
"""
import numpy as np


class SahiDetector:
    def __init__(self, args):
        self.size = args.sahi_slice_size
        self.imgsz = args.sahi_imgsz
        self.overlap = args.sahi_overlap
        self.batch_size = args.sahi_batch_size
        if self.size <= 0 or self.imgsz <= 0 or self.batch_size <= 0:
            raise ValueError("SAHI slice size, imgsz and batch size must be positive")
        if not 0 <= self.overlap < 1:
            raise ValueError("SAHI overlap must be >= 0 and < 1")
        try:
            from sahi.slicing import get_slice_bboxes
            from sahi.prediction import ObjectPrediction
            from sahi.postprocess.combine import GreedyNMMPostprocess
        except ImportError as exc:
            raise ImportError("SAHI is enabled. Install requirements_sahi.txt in the game venv; "
                              "see README_VI.md. Or set AI_USE_SAHI = False.") from exc
        self.get_slice_bboxes = get_slice_bboxes
        self.ObjectPrediction = ObjectPrediction
        self.merge = GreedyNMMPostprocess(
            match_threshold=0.5, match_metric="IOS", class_agnostic=False)

    def __call__(self, model, frame, conf, iou, kw=None):
        height, width = frame.shape[:2]
        slices = self.get_slice_bboxes(
            image_height=height, image_width=width,
            slice_height=self.size, slice_width=self.size,
            overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
            auto_slice_resolution=False)
        objects = []
        for start in range(0, len(slices), self.batch_size):
            group = slices[start:start + self.batch_size]
            crops = [np.ascontiguousarray(frame[y1:y2, x1:x2])
                     for x1, y1, x2, y2 in group]
            # BGR ndarray/list is the same input convention as run_yolo.
            # Forward device, quantize/half and classes without changing them.
            results = model.predict(crops, conf=conf, iou=iou,
                                    imgsz=self.imgsz, verbose=False, **(kw or {}))
            if len(results) != len(group):
                raise RuntimeError("YOLO returned an unexpected number of tile results")
            for result, (ox, oy, x2, y2) in zip(results, group):
                if result.boxes is None or len(result.boxes) == 0:
                    continue
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy().reshape(-1)
                classes = result.boxes.cls.cpu().numpy().reshape(-1)
                for box, score, cls in zip(boxes, scores, classes):
                    if not np.isfinite([*box, score, cls]).all():
                        continue
                    # Clip in tile coordinates before translating to full frame.
                    bx1, by1, bx2, by2 = map(float, box)
                    bx1, bx2 = np.clip([bx1, bx2], 0, x2 - ox)
                    by1, by2 = np.clip([by1, by2], 0, y2 - oy)
                    if bx2 <= bx1 or by2 <= by1:
                        continue
                    obj = self.ObjectPrediction(
                        bbox=[bx1, by1, bx2, by2], score=float(score),
                        category_id=int(cls), category_name=str(int(cls)),
                        shift_amount=[ox, oy], full_shape=[height, width])
                    objects.append(obj.get_shifted_object_prediction())
        if not objects:
            return np.empty((0, 6), dtype=np.float32)
        merged = self.merge(objects)
        return np.asarray([obj.bbox.to_xyxy() + [obj.score.value, obj.category.id]
                           for obj in merged], dtype=np.float32).reshape(-1, 6)
