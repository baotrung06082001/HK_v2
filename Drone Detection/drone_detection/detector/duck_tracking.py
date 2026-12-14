"""
duck_tracking.py
=======================
Pipeline: Detect -> Confirm -> Track -> Monitor -> Re-detect (YOLO + OC-SORT)
Theo doi nhan vat vit trong video tro choi bang YOLO + OC-SORT.
Chi doi ten va mo ta; lop du doan van phu thuoc vao model YOLO duoc nap.
Thong so camera tham chieu: 1456x1088, FOV rong, 20-30 FPS thay doi.

Thay doi so voi v7
------------------
 1. Moi tham so "so frame" doi sang THOI GIAN (giay): --lost_time, --full_period,
    --reacquire_time, --max_age_s, --delta_t_s ; van toc tinh bang px/giay.
    Nguon thoi gian: file -> frame_idx/fps ; --sim_fps -> dong ho gia lap ; --live -> perf_counter.
 2. imgsz YOLO toan anh mac dinh 1472 (~native 1456) de khong mat vit nho.
 3. Bu ego-motion bang phase correlation (--ego phase) cho vi tri du doan, ROI, trigger motion,
    van toc va vi tri khoi phuc (kiem tra dau bang --ego_sign neu bi nguoc).
 4. imgsz ROI luong tu hoa ve cac bucket (--roi_buckets 128,192,256,384); ho tro mot engine/bucket
    (--model_roi_pattern "best_{size}.engine") cho TensorRT shape co dinh.
 5. Tach --conf_full / --conf_roi.
 6. Kiem tra dinh ky chay BAT DONG BO (--async_full): thread rieng + model rieng. Neu full-frame thay
    vat the tin cay cao o cho khac track nhieu lan lien tiep -> chuyen LOST (trigger "verify").
 7. Suy giam co kiem soat: frame truoc vuot ngan sach (--budget_ms) -> hoan full-frame dinh ky.
 8. Doc camera bang thread, luon lay frame moi nhat (--live).
 9. Mo phong stream thoi gian thuc (--sim_fps 25): bo frame khi pipeline chua xong, frame bi bo
    giu nguyen ket qua cu khi tinh metric. Bao cao p95/p99/max, ti le vuot ngan sach, ti le bo frame.
10. Nguong goc (--motion_deg + --focal_px hoac --hfov_deg) thay cho nguong pixel co dinh.
11. --device / --half cho YOLO; do thoi gian khong tinh ve/ghi video.

Vi du
-----
  # co GT, mo phong 25 FPS
  python duck_tracking.py --model best.pt --sequence .../visible.json --sim_fps 25 \
      --no_write_video --output out/dyn.mp4 --metrics_json out/dyn.json
  # baseline (YOLO toan anh moi frame, cung logic xac nhan)
  python duck_tracking.py ... --baseline
  # video khong co vit (do false alarm)
  python duck_tracking.py --model best.pt --no_gt --video empty_sky.mp4 --output out/neg.mp4
  # camera that / RTSP
  python duck_tracking.py --model best.engine --no_gt --live --video rtsp://... \
      --async_full --nominal_fps 25 --output out/live.mp4

# Vi du duong dan: thay models/best.pt va recordings/video.mp4 bang file cua ban.
python duck_tracking.py \
    --model models/best.pt \
    --no_gt \
    --video recordings/video.mp4 \
    --conf 0.1 \
    --roi_scale 5 --roi_min 32 --roi_apparent 40 \
    --output ./duck_tracking_output/result.mp4 \
    --metrics_json ./duck_tracking_output/result.json

"""
import cv2
import json
import math
import time
import queue
import argparse
import threading
import numpy as np
from pathlib import Path
from ultralytics import YOLO

# try:
#     from boxmot import OcSort as OCSortTracker
# except ImportError:
#     from boxmot import OCSORT as OCSortTracker
from boxmot import OcSort as OCSortTracker

# ----------------------------------------------------------------------------
# Hinh hoc co ban
# ----------------------------------------------------------------------------
def compute_iou(boxA, boxB):
    # box format: [x, y, w, h]
    ax1, ay1, ax2, ay2 = boxA[0], boxA[1], boxA[0] + boxA[2], boxA[1] + boxA[3]
    bx1, by1, bx2, by2 = boxB[0], boxB[1], boxB[0] + boxB[2], boxB[1] + boxB[3]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    areaA = max(0, boxA[2]) * max(0, boxA[3])
    areaB = max(0, boxB[2]) * max(0, boxB[3])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def xyxy_to_xywh(b):
    return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def center(box_xywh):
    x, y, w, h = box_xywh
    return x + w / 2.0, y + h / 2.0


def row_center(r):
    return (r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# ----------------------------------------------------------------------------
# Danh gia DETECTION (1 lop, toi da 1 GT / frame)
# ----------------------------------------------------------------------------
def eval_detection(records):
    n_gt = sum(g is not None for _, g in records)
    if n_gt == 0 or not records:
        return None
    per_frame = []
    for d, g in records:
        if len(d) == 0:
            continue
        ious = np.zeros(len(d), dtype=np.float64)
        if g is not None:
            for j in range(len(d)):
                ious[j] = compute_iou(xyxy_to_xywh(d[j, :4]), g)
        per_frame.append((d[:, 4].astype(np.float64), ious, g is not None))

    iou_thrs = np.linspace(0.5, 0.95, 10)
    x101 = np.linspace(0, 1, 101)
    aps, best_pr = [], (0.0, 0.0, 0.0)
    for ti, thr in enumerate(iou_thrs):
        confs, tps = [], []
        for c, ious, has_gt in per_frame:
            order = np.argsort(-c)
            matched = False
            for j in order:
                is_tp = has_gt and (not matched) and ious[j] >= thr
                if is_tp:
                    matched = True
                confs.append(c[j])
                tps.append(1.0 if is_tp else 0.0)
        if not confs:
            aps.append(0.0)
            continue
        confs, tps = np.array(confs), np.array(tps)
        o = np.argsort(-confs)
        confs, tps = confs[o], tps[o]
        tp_c = np.cumsum(tps)
        fp_c = np.cumsum(1.0 - tps)
        rec = tp_c / (n_gt + 1e-16)
        prec = tp_c / (tp_c + fp_c + 1e-16)
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([1.0], prec, [0.0]))
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        aps.append(float(np.mean(np.interp(x101, mrec, mpre))))
        if ti == 0:
            f1 = 2 * prec * rec / (prec + rec + 1e-16)
            k = int(np.argmax(f1))
            best_pr = (float(prec[k]), float(rec[k]), float(confs[k]))
    return dict(P=best_pr[0], R=best_pr[1], conf_at_best_f1=best_pr[2],
                mAP50=aps[0], mAP50_95=float(np.mean(aps)), n_gt=n_gt,
                n_frames_eval=len(records))


# ----------------------------------------------------------------------------
# Danh gia TRACKING (chi tinh frame co exist == 1)
# ----------------------------------------------------------------------------
def eval_tracking(ious, cerrs, nerrs, iou_success_thresh):
    if not ious:
        return None
    ious, cerrs, nerrs = np.array(ious), np.array(cerrs), np.array(nerrs)
    thr_s = np.linspace(0, 1, 21)
    succ_curve = np.array([(ious > t).mean() for t in thr_s])
    thr_p = np.arange(0, 51)
    prec_curve = np.array([(cerrs <= t).mean() for t in thr_p])
    thr_n = np.linspace(0, 0.5, 51)
    nprec_curve = np.array([(nerrs <= t).mean() for t in thr_n])
    return dict(
        success_rate=float((ious >= iou_success_thresh).mean()),
        success_score_auc=float(succ_curve.mean()),
        precision_20px=float(prec_curve[20]),
        precision_auc_50px=float(prec_curve.mean()),
        norm_precision_auc=float(nprec_curve.mean()),
        mean_iou=float(ious.mean()),
        n_frames_eval=int(len(ious)),
    )


def stats_ms(arr):
    if len(arr) == 0:
        return dict(mean=0.0, p50=0.0, p95=0.0, p99=0.0, max=0.0)
    a = np.array(arr) * 1000.0
    return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)), p99=float(np.percentile(a, 99)),
                max=float(a.max()))


# ----------------------------------------------------------------------------
# YOLO helpers
# ----------------------------------------------------------------------------
def run_yolo(model, img, conf, iou, imgsz, ox=0, oy=0, kw=None):
    """Chay YOLO tren img (toan anh hoac crop). Tra ve dets [x1,y1,x2,y2,conf,cls]
    theo toa do anh goc (da cong offset ox, oy)."""
    det = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False, **(kw or {}))[0]
    if det.boxes is not None and len(det.boxes) > 0:
        xyxy = det.boxes.xyxy.cpu().numpy().astype(np.float32)
        xyxy[:, [0, 2]] += ox
        xyxy[:, [1, 3]] += oy
        confs = det.boxes.conf.cpu().numpy().reshape(-1, 1)
        clss = det.boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, confs, clss]).astype(np.float32)
    return np.empty((0, 6), dtype=np.float32)


def make_sahi_detector(a):
    if not a.sahi:
        return None
    from sahi_detector import SahiDetector
    return SahiDetector(a)


def compute_roi(pred_c, box_wh, speed, t_lost, W, H, a):
    """ROI vuong tam tai vi tri du doan. speed: px/giay. t_lost: so giay da mat muc tieu."""
    bmax = max(box_wh[0], box_wh[1], 1.0)
    base = max(a.roi_min, a.roi_scale * bmax, 2.0 * (bmax + speed * a.roi_lookahead_s))
    side = base * (1.0 + a.roi_grow_s * t_lost)
    side = int(max(32, min(side, min(W, H))))
    x0 = int(round(pred_c[0] - side / 2.0))
    y0 = int(round(pred_c[1] - side / 2.0))
    x0 = min(max(x0, 0), W - side)
    y0 = min(max(y0, 0), H - side)
    return x0, y0, side


def compute_roi_imgsz(side, box_wh, a, buckets):
    """imgsz ROI luong tu hoa ve bucket. Giu kich thuoc bieu kien ~ roi_apparent px.
    roi_apparent <= 0 -> imgsz co dinh --roi_imgsz."""
    if a.roi_apparent <= 0:
        return int(a.roi_imgsz)
    bmax = max(box_wh[0], box_wh[1], 1.0)
    want = a.roi_apparent * side / bmax
    for b in buckets:
        if b >= want:
            return min(b, a.imgsz)
    return min(buckets[-1], a.imgsz)


def build_tracker(a, fps):
    """Constructor for the pinned BoxMOT 16.0.11 API (no OcSortConfig)."""
    max_age = max(5, int(round(a.max_age_s * fps)))
    delta_t = max(1, int(round(a.delta_t_s * fps)))
    return OCSortTracker(
        det_thresh=a.det_thresh,
        max_age=max_age,
        max_obs=max(50, max_age + 5),
        min_hits=a.min_hits,
        iou_threshold=a.asso_threshold,
        asso_func=a.asso_func,
        min_conf=a.min_conf,
        delta_t=delta_t,
        inertia=a.inertia,
        use_byte=a.use_byte,
    )


def resolve_sequence(a):
    data_root = Path(a.data_root) if a.data_root else None
    seq_arg = Path(a.sequence)
    candidates = []
    if seq_arg.is_absolute() or seq_arg.exists():
        candidates.append(seq_arg.parent if seq_arg.suffix == ".json" else seq_arg)
    if data_root is not None:
        candidates.append(data_root / a.sequence)
        for phys in ["train", "test"]:
            candidates.append(data_root / phys / a.sequence)
    for cand in candidates:
        if cand.is_dir() and (cand / f"{a.video_type}.json").exists():
            return cand
    raise FileNotFoundError(f"Khong tim thay sequence: {a.sequence}")


# ----------------------------------------------------------------------------
# Ego-motion (phase correlation tren anh thu nho)
# ----------------------------------------------------------------------------
class EgoEstimator:
    """Uoc luong dich chuyen nen (dx, dy) giua 2 frame xu ly lien tiep.
    Noi dung anh dich (dx, dy) -> vat the dung yen trong the gioi cung dich (dx, dy)."""

    def __init__(self, scale=4):
        self.scale = max(1, int(scale))
        self.prev = None
        self.win = None

    def update(self, frame):
        h, w = frame.shape[:2]
        sm = cv2.resize(frame, (max(8, w // self.scale), max(8, h // self.scale)),
                        interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        out = (0.0, 0.0, 0.0)
        if self.prev is not None and self.prev.shape == g.shape:
            if self.win is None or self.win.shape != g.shape:
                self.win = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(self.prev, g, self.win)
            out = (dx * self.scale, dy * self.scale, float(resp))
        self.prev = g
        return out


# ----------------------------------------------------------------------------
# Doc camera bang thread: luon giu frame moi nhat
# ----------------------------------------------------------------------------
class LatestFrame:
    def __init__(self, cap):
        self.cap, self.frame, self.ts = cap, None, 0.0
        self.lock = threading.Lock()
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.ts = f, time.perf_counter()
            else:
                time.sleep(0.01)

    def get(self):
        with self.lock:
            return self.frame, self.ts

    def stop(self):
        self.alive = False


# ----------------------------------------------------------------------------
# YOLO toan anh bat dong bo (kiem tra dinh ky)
# ----------------------------------------------------------------------------
class AsyncFull:
    """Thread rieng + model rieng. busy = True tu luc submit den luc poll() lay ket qua."""

    def __init__(self, model, a, kw):
        self.model, self.a, self.kw = model, a, kw
        self.sahi_detector = make_sahi_detector(a)
        self.q = queue.Queue(maxsize=1)
        self.lock = threading.Lock()
        self.result = None
        self.busy = False
        self.alive = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def submit(self, frame, ts, gt):
        if self.busy:
            return False
        self.busy = True
        self.q.put((frame.copy(), ts, gt))
        return True

    def _run(self):
        while self.alive:
            try:
                frame, ts, gt = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                if self.sahi_detector is not None:
                    dets = self.sahi_detector(self.model, frame, self.a.conf_full,
                                              self.a.iou_nms, self.kw)
                else:
                    dets = run_yolo(self.model, frame, self.a.conf_full, self.a.iou_nms,
                                    self.a.imgsz, kw=self.kw)
            except Exception as e:  # khong de thread chet im lang
                print(f"[AsyncFull] loi: {e}")
                dets = np.empty((0, 6), dtype=np.float32)
            dur = time.perf_counter() - t0
            with self.lock:
                self.result = (ts, dets, dur, gt)

    def poll(self):
        with self.lock:
            r, self.result = self.result, None
        if r is not None:
            self.busy = False
        return r

    def stop(self):
        self.alive = False


# ----------------------------------------------------------------------------
# Bo cap frame: file / mo phong stream / live
# ----------------------------------------------------------------------------
class Feeder:
    def __init__(self, a, cap, fps_video, n_limit):
        self.a, self.cap = a, cap
        self.mode = "live" if a.live else ("sim" if a.sim_fps > 0 else "file")
        self.fps_video = fps_video if fps_video > 0 else 25.0
        self.n_limit = n_limit
        self.idx, self.vt, self.start = 0, 0.0, 0.0
        self.t0 = time.perf_counter()
        self.last_ts = -1.0
        self.live = LatestFrame(cap) if self.mode == "live" else None

    def next(self):
        """Tra ve (held, item). held = [(idx, frame)] cac frame bi bo (chi o mode sim).
        item = (idx, frame, ts, arrival) hoac None khi het."""
        held = []
        a = self.a
        if self.mode == "live":
            while True:
                if a.max_seconds > 0 and time.perf_counter() - self.t0 > a.max_seconds:
                    return held, None
                fr, ts = self.live.get()
                if fr is not None and ts != self.last_ts:
                    break
                time.sleep(0.001)
            self.last_ts = ts
            i = self.idx
            self.idx += 1
            return held, (i, fr, ts, ts)

        if self.n_limit is not None and self.idx >= self.n_limit:
            return held, None
        if self.mode == "sim":
            target = max(self.idx, int(self.vt * a.sim_fps))
            while self.idx < target:
                if self.n_limit is not None and self.idx >= self.n_limit:
                    return held, None
                ret, fr = self.cap.read()
                if not ret:
                    return held, None
                held.append((self.idx, fr))
                self.idx += 1
            if self.n_limit is not None and self.idx >= self.n_limit:
                return held, None
        ret, fr = self.cap.read()
        if not ret:
            return held, None
        i = self.idx
        self.idx += 1
        if self.mode == "sim":
            arrival = i / a.sim_fps
            self.start = max(self.vt, arrival)
            ts = arrival
        else:
            ts = arrival = i / self.fps_video
        return held, (i, fr, ts, arrival)

    def report(self, dt):
        if self.mode == "sim":
            self.vt = self.start + dt

    def stop(self):
        if self.live is not None:
            self.live.stop()


# ----------------------------------------------------------------------------
# Metric tich luy (moi frame video, ke ca frame bi bo)
# ----------------------------------------------------------------------------
class Metrics:
    def __init__(self, a):
        self.a = a
        self.ious, self.cerrs, self.nerrs = [], [], []
        self.lost_streak = self.max_lost_streak = 0
        self.id_switches, self.prev_track_id = 0, None
        self.n_frames = self.n_frames_tracked = 0
        self.n_neg = self.fa_frames = self.fa_events = 0
        self.in_fa = False
        self.mislock_frames = self.n_alarm_pos = 0
        self.first_exist = self.first_pred_on_exist = None

    def update(self, ex, gt, pred_box, track_id, idx):
        self.n_frames += 1
        if ex == 1 and self.first_exist is None:
            self.first_exist = idx
        if pred_box is not None:
            self.n_frames_tracked += 1
            if self.prev_track_id is not None and track_id != self.prev_track_id:
                self.id_switches += 1
            self.prev_track_id = track_id
            if ex == 1 and self.first_pred_on_exist is None:
                self.first_pred_on_exist = idx
        if ex == 1:
            if pred_box is not None:
                iou = compute_iou(pred_box, gt)
                pc_, gc_ = center(pred_box), center(gt)
                ce = dist(pc_, gc_)
                ne = math.hypot((pc_[0] - gc_[0]) / max(gt[2], 1.0),
                                (pc_[1] - gc_[1]) / max(gt[3], 1.0))
                self.n_alarm_pos += 1
                if iou < 0.05:
                    self.mislock_frames += 1
            else:
                iou, ce, ne = 0.0, float("inf"), float("inf")
            self.ious.append(iou)
            self.cerrs.append(ce)
            self.nerrs.append(ne)
            ok = iou >= self.a.iou_success_thresh
            self.lost_streak = 0 if ok else self.lost_streak + 1
            self.max_lost_streak = max(self.max_lost_streak, self.lost_streak)
            self.in_fa = False
        else:
            self.n_neg += 1
            if pred_box is not None:
                self.fa_frames += 1
                if not self.in_fa:
                    self.fa_events += 1
                    self.in_fa = True
            else:
                self.in_fa = False


# ----------------------------------------------------------------------------
# Bo theo doi nhan vat vit: state machine SEARCH / TRACK / LOST
# ----------------------------------------------------------------------------
class DuckTracker:
    def __init__(self, a, model, W, H, fps_nom, kw, async_worker=None, motion_min_px=30.0):
        self.a, self.model, self.W, self.H = a, model, W, H
        self.sahi_detector = make_sahi_detector(a)
        self.fps_nom = fps_nom
        self.kw = kw
        self.async_worker = async_worker
        self.motion_min_px = motion_min_px
        self.buckets = sorted(int(x) for x in a.roi_buckets.split(",") if x.strip())
        self.roi_default = YOLO(a.model_roi, task="detect") if a.model_roi else model
        self.roi_cache = {}
        self.diag = math.hypot(W, H)
        self.reacq_radius = a.max_reacquire_dist_ratio * self.diag
        self.track_gate = a.track_gate_ratio * self.diag
        self.budget_s = (a.budget_ms if a.budget_ms > 0 else 1000.0 / fps_nom) / 1000.0
        self.tracker = build_tracker(a, fps_nom)
        self.ego = EgoEstimator(a.ego_scale) if a.ego == "phase" else None

        # state
        self.state = "SEARCH"
        self.duck_id = None
        self.anchor_box = None
        self.anchor_ts = 0.0
        self.last_seen_ts = 0.0
        self.vel = (0.0, 0.0)                 # px/giay
        self.ego_acc = (0.0, 0.0)             # dich chuyen nen tich luy tu lan thay cuoi
        self.last_full_ts = 0.0
        self.last_known_center = None
        self.lost_start_ts = None
        self.ever_locked = False
        self.verify_miss = 0
        self.over_budget = False
        self.streak, self.confsum = {}, {}

        # thong ke
        self.det_records = []
        self.t_pipe, self.t_full, self.t_full_async = [], [], []
        self.t_roi, self.t_track = [], []
        self.roi_sz_list = []
        self.roi_pix_sum = 0.0
        self.recover_times = []
        self.st = dict(n_full=0, n_roi=0, n_async_sub=0, n_async_done=0,
                       trig_lost=0, trig_motion=0, trig_periodic=0, trig_verify=0,
                       n_locks=0, frames_search_lost=0, ego_valid=0, n_degraded=0)

    # ---- helper ----
    def _roi_model(self, size):
        pat = self.a.model_roi_pattern
        if not pat:
            return self.roi_default
        if size not in self.roi_cache:
            self.roi_cache[size] = YOLO(pat.format(size=size), task="detect")
        return self.roi_cache[size]

    def _full(self, frame, gt):
        t0 = time.perf_counter()
        if self.sahi_detector is not None:
            dets = self.sahi_detector(self.model, frame, self.a.conf_full,
                                      self.a.iou_nms, self.kw)
        else:
            dets = run_yolo(self.model, frame, self.a.conf_full, self.a.iou_nms, self.a.imgsz, kw=self.kw)
        self.t_full.append(time.perf_counter() - t0)
        self.st["n_full"] += 1
        self.det_records.append((dets[:, :5].copy(), gt))
        return dets

    def _go_lost(self, ts, reason):
        ac = center(self.anchor_box)
        if reason == "verify":
            self.last_known_center = None       # co the dang bam nham -> khong gioi han vung nhan lai
        else:
            self.last_known_center = (ac[0] + self.ego_acc[0], ac[1] + self.ego_acc[1])
        self.state = "LOST"
        self.lost_start_ts = ts
        self.duck_id = None
        self.verify_miss = 0
        self.streak.clear()
        self.confsum.clear()
        self.st["trig_verify" if reason == "verify" else "trig_lost"] += 1

    def _verify(self, dets, ts, ts_sub):
        """Ket qua full-frame bat dong bo: co vat the tin cay cao gan track khong?"""
        a = self.a
        cand = dets[dets[:, 4] >= a.det_thresh]
        if len(cand) == 0:
            return                               # full khong thay gi -> khong ket luan
        ac = center(self.anchor_box)
        pc = (ac[0] + self.ego_acc[0], ac[1] + self.ego_acc[1])
        age = max(ts - ts_sub, 0.0)
        gate = self.track_gate + math.hypot(*self.vel) * age
        if any(dist(row_center(r), pc) <= gate for r in cand):
            self.verify_miss = 0
        else:
            self.verify_miss += 1
            if self.verify_miss >= a.verify_miss_n:
                self._go_lost(ts, "verify")

    # ---- xu ly 1 frame ----
    def step(self, frame, ts, gt=None):
        a, st, W, H = self.a, self.st, self.W, self.H
        t_p0 = time.perf_counter()
        nominal_dt = 1.0 / self.fps_nom

        # (1) ego-motion
        if self.ego is not None:
            dx, dy, resp = self.ego.update(frame)
            if resp >= a.ego_min_resp:
                dx, dy = dx * a.ego_sign, dy * a.ego_sign
                st["ego_valid"] += 1
                self.ego_acc = (self.ego_acc[0] + dx, self.ego_acc[1] + dy)
                if self.state != "TRACK" and self.last_known_center is not None:
                    self.last_known_center = (self.last_known_center[0] + dx,
                                              self.last_known_center[1] + dy)

        # (2) ket qua full-frame bat dong bo (neu co)
        if self.async_worker is not None:
            r = self.async_worker.poll()
            if r is not None:
                ts_sub, dets_a, dur, gt_sub = r
                self.det_records.append((dets_a[:, :5].copy(), gt_sub))
                self.t_full_async.append(dur)
                st["n_full"] += 1
                st["n_async_done"] += 1
                if self.state == "TRACK":
                    self._verify(dets_a, ts, ts_sub)

        call_type, roi_draw, roi_sz, trig = "FULL", None, None, None
        pred_c, gap_frames = None, 1.0

        # (3) chon cach goi YOLO
        if self.state != "TRACK":
            st["frames_search_lost"] += 1
            dets = self._full(frame, gt)
            self.last_full_ts = ts
        else:
            ac = center(self.anchor_box)
            dt_gap = max(ts - self.anchor_ts, 0.5 * nominal_dt)
            gap_frames = max(dt_gap / nominal_dt, 1.0)
            ac_e = (ac[0] + self.ego_acc[0], ac[1] + self.ego_acc[1])
            pred_c = (min(max(ac_e[0] + self.vel[0] * dt_gap, 0.0), W - 1.0),
                      min(max(ac_e[1] + self.vel[1] * dt_gap, 0.0), H - 1.0))
            forced = None
            if a.baseline:
                forced = "baseline"
            elif a.full_period > 0 and (ts - self.last_full_ts) >= a.full_period:
                if self.async_worker is not None:
                    if self.async_worker.submit(frame, ts, gt):
                        self.last_full_ts = ts
                        st["n_async_sub"] += 1
                else:
                    if (not self.over_budget) or (ts - self.last_full_ts) >= 2.0 * a.full_period:
                        forced = "periodic"
                    else:
                        st["n_degraded"] += 1

            dets = None
            if forced is None:
                speed = math.hypot(self.vel[0], self.vel[1])
                t_lost = max(0.0, (ts - self.last_seen_ts) - nominal_dt)
                rx, ry, rs = compute_roi(pred_c, self.anchor_box[2:4], speed, t_lost, W, H, a)
                roi_draw = (rx, ry, rs)
                crop = np.ascontiguousarray(frame[ry:ry + rs, rx:rx + rs])
                roi_sz = compute_roi_imgsz(rs, self.anchor_box[2:4], a, self.buckets)
                t0 = time.perf_counter()
                dets = run_yolo(self._roi_model(roi_sz), crop, a.conf_roi, a.iou_nms,
                                roi_sz, rx, ry, self.kw)
                self.t_roi.append(time.perf_counter() - t0)
                st["n_roi"] += 1
                self.roi_sz_list.append(roi_sz)
                self.roi_pix_sum += float(roi_sz) ** 2
                call_type = "ROI"
                # Trigger 2: dich chuyen bat thuong (da tru ego-motion)
                cand = dets[dets[:, 4] >= a.det_thresh]
                if len(cand) > 0:
                    cc = [row_center(r) for r in cand]
                    k = int(np.argmin([dist(c, pred_c) for c in cc]))
                    if a.motion_mode == "disp":
                        q = dist(cc[k], ac_e) / gap_frames        # px / frame danh nghia
                    else:
                        q = dist(cc[k], pred_c)
                    thr = max(a.motion_ratio * max(self.anchor_box[2], self.anchor_box[3]),
                              self.motion_min_px)
                    if q > thr:
                        forced = "motion"

            if forced is not None:
                dets = self._full(frame, gt)
                call_type, trig = "FULL", forced
                self.last_full_ts = ts
                if forced == "motion":
                    st["trig_motion"] += 1
                elif forced == "periodic":
                    st["trig_periodic"] += 1

        # (4) OC-SORT
        t_t0 = time.perf_counter()
        tracks = self.tracker.update(dets, frame)
        if tracks is None:
            tracks = np.empty((0, 8))
        tracks = np.asarray(tracks)
        ids = tracks[:, 4].astype(int).tolist() if len(tracks) > 0 else []
        pred_box, track_id, conf = None, None, None

        if self.state == "TRACK":
            chosen = None
            if len(tracks) > 0:
                if self.duck_id in ids:
                    chosen = tracks[ids.index(self.duck_id)]
                else:
                    best_i, best_d = None, float("inf")
                    for i in range(len(tracks)):
                        d = dist(row_center(tracks[i]), pred_c)
                        if d < best_d:
                            best_d, best_i = d, i
                    if best_i is not None and best_d <= self.track_gate:
                        chosen = tracks[best_i]
            if chosen is not None:
                x1, y1, x2, y2 = [float(v) for v in chosen[:4]]
                pred_box = [x1, y1, x2 - x1, y2 - y1]
                track_id, conf = int(chosen[4]), float(chosen[5])
                self.duck_id = track_id
                dt_gap = max(ts - self.anchor_ts, 0.5 * nominal_dt)
                nc = center(pred_box)
                pc0 = center(self.anchor_box)
                pc0 = (pc0[0] + self.ego_acc[0], pc0[1] + self.ego_acc[1])
                vn = ((nc[0] - pc0[0]) / dt_gap, (nc[1] - pc0[1]) / dt_gap)
                self.vel = (0.6 * vn[0] + 0.4 * self.vel[0], 0.6 * vn[1] + 0.4 * self.vel[1])
                self.anchor_box = pred_box
                self.anchor_ts = ts
                self.last_seen_ts = ts
                self.ego_acc = (0.0, 0.0)
                self.last_known_center = nc
            elif (ts - self.last_seen_ts) >= a.lost_time:        # Trigger 1
                self._go_lost(ts, "lost")
        else:
            cur = set(ids)
            for i in list(self.streak.keys()):
                if i not in cur:
                    self.streak.pop(i, None)
                    self.confsum.pop(i, None)
            for r in tracks:
                i = int(r[4])
                self.streak[i] = self.streak.get(i, 0) + 1
                self.confsum[i] = self.confsum.get(i, 0.0) + float(r[5])
            need = a.confirm_hits if not self.ever_locked else a.reconfirm_hits
            confirmed = [r for r in tracks
                         if self.streak[int(r[4])] >= need
                         and self.confsum[int(r[4])] / self.streak[int(r[4])] >= a.confirm_conf]
            picked = None
            if confirmed:
                elapsed = (ts - self.lost_start_ts) if self.lost_start_ts is not None else 1e9
                if self.last_known_center is not None and elapsed <= a.reacquire_time:
                    best_d = float("inf")
                    for r in confirmed:
                        d = dist(row_center(r), self.last_known_center)
                        if d < best_d:
                            best_d, picked = d, r
                    if best_d > self.reacq_radius:
                        picked = None
                else:
                    picked = max(confirmed, key=lambda r: self.confsum[int(r[4])] / self.streak[int(r[4])])
            if picked is not None:
                x1, y1, x2, y2 = [float(v) for v in picked[:4]]
                pred_box = [x1, y1, x2 - x1, y2 - y1]
                track_id, conf = int(picked[4]), float(picked[5])
                self.state = "TRACK"
                self.duck_id = track_id
                self.anchor_box = pred_box
                self.anchor_ts = ts
                self.last_seen_ts = ts
                self.last_full_ts = ts
                self.vel = (0.0, 0.0)
                self.ego_acc = (0.0, 0.0)
                self.verify_miss = 0
                self.last_known_center = center(pred_box)
                self.ever_locked = True
                st["n_locks"] += 1
                if self.lost_start_ts is not None:
                    self.recover_times.append(ts - self.lost_start_ts)
                    self.lost_start_ts = None
                self.streak.clear()
                self.confsum.clear()

        t_now = time.perf_counter()
        self.t_track.append(t_now - t_t0)
        t_pipe = t_now - t_p0
        self.t_pipe.append(t_pipe)
        self.over_budget = t_pipe > self.budget_s

        return dict(pred_box=pred_box, track_id=track_id, conf=conf, state=self.state,
                    call_type=call_type, trig=trig, roi_draw=roi_draw, roi_sz=roi_sz,
                    t_pipeline=t_pipe)


# ----------------------------------------------------------------------------
# Ve
# ----------------------------------------------------------------------------
def draw_frame(frame, ex, gt, pred_box, track_id, conf, roi_draw, header, held=False):
    if ex == 1 and gt is not None:
        gx, gy, gw, gh = map(int, gt)
        cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
    if roi_draw is not None:
        rx, ry, rs = roi_draw
        cv2.rectangle(frame, (rx, ry), (rx + rs, ry + rs), (0, 255, 255), 1)
    if pred_box is not None:
        px, py, pw, ph = map(int, pred_box)
        color = (0, 165, 255) if held else (0, 0, 255)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), color, 2)
        label = "HELD" if held else f"ID:{track_id} {conf:.2f}"
        cv2.putText(frame, label, (px, max(py - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    else:
        cv2.putText(frame, "NO TRACK", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(frame, header, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def build_arg_parser():
    """Shared CLI defaults for standalone use and the camera bridge."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model_roi", default=None, help="Model rieng cho ROI (tuy chon)")
    p.add_argument("--model_roi_pattern", default=None,
                   help="Mau duong dan engine theo bucket, vd best_{size}.engine (TensorRT shape co dinh)")
    p.add_argument("--device", default=None)
    p.add_argument("--half", action="store_true")
    p.add_argument("--data_root", default=None)
    p.add_argument("--sequence", default=None)
    p.add_argument("--video_type", default="visible", choices=["visible", "infrared"])
    p.add_argument("--no_gt", action="store_true",
                   help="Video khong co annotation (vd. video khong co vit de do false alarm)")
    p.add_argument("--conf", type=float, default=None,
               help="Tien ich: dat dong thoi --conf_full va --conf_roi")
    p.add_argument("--empty_video", action="store_true",
               help="(voi --no_gt) khang dinh video KHONG co vit -> moi tinh false alarm")
    p.add_argument("--video", default=None, help="(voi --no_gt) duong dan video / RTSP / chi so camera")
    p.add_argument("--live", action="store_true", help="Nguon live: thread doc, luon lay frame moi nhat")
    p.add_argument("--max_seconds", type=float, default=0.0, help="(live) dung sau N giay, 0 = vo han")
    p.add_argument("--sim_fps", type=float, default=0.0,
                   help="Mo phong stream FPS nay: bo frame khi pipeline chua xong (chi voi file)")
    p.add_argument("--nominal_fps", type=float, default=0.0, help="FPS danh nghia (0 = FPS video, hoac 25)")
    p.add_argument("--budget_ms", type=float, default=0.0, help="Ngan sach latency/frame (0 = 1000/nominal_fps)")

    # Camera
    p.add_argument("--focal_px", type=float, default=0.0, help="Tieu cu (px). Can kiem chung bang calibration")
    p.add_argument("--hfov_deg", type=float, default=0.0, help="FOV ngang (do), dung khi khong co focal_px")
    p.add_argument("--motion_deg", type=float, default=0.0,
                   help="Nguong motion toi thieu theo goc (do/frame). 0 = dung --motion_min_px")

    # Optional SAHI for full-frame detection only.
    p.add_argument("--sahi", action="store_true")
    p.add_argument("--sahi_slice_size", type=int, default=640)
    p.add_argument("--sahi_imgsz", type=int, default=640)
    p.add_argument("--sahi_overlap", type=float, default=0.20)
    p.add_argument("--sahi_batch_size", type=int, default=1)

    # Detector
    p.add_argument("--conf_full", type=float, default=0.25)
    p.add_argument("--conf_roi", type=float, default=0.10)
    p.add_argument("--iou_nms", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=1472, help="imgsz YOLO toan anh (~native 1456, boi so 32)")
    p.add_argument("--roi_imgsz", type=int, default=256, help="imgsz co dinh cho ROI (khi --roi_apparent 0)")
    p.add_argument("--roi_apparent", type=float, default=40.0,
                   help="Kich thuoc bieu kien (px) cua canh box lon trong anh dua vao ROI. 0 = tat")
    p.add_argument("--roi_buckets", default="128,192,256,384", help="Cac imgsz ROI cho phep")
    p.add_argument("--iou_success_thresh", type=float, default=0.5)

    # OC-SORT
    p.add_argument("--det_thresh", type=float, default=0.25)
    p.add_argument("--min_conf", type=float, default=0.08)
    p.add_argument("--max_age_s", type=float, default=2.4, help="max_age tinh theo giay")
    p.add_argument("--delta_t_s", type=float, default=0.12, help="delta_t tinh theo giay")
    p.add_argument("--min_hits", type=int, default=1)
    p.add_argument("--asso_threshold", type=float, default=0.2)
    p.add_argument("--asso_func", default="iou", choices=["iou", "giou", "diou", "ciou", "centroid"])
    p.add_argument("--inertia", type=float, default=0.2)
    p.add_argument("--use_byte", action="store_true", default=True)
    p.add_argument("--no_use_byte", dest="use_byte", action="store_false")

    # Xac nhan muc tieu
    p.add_argument("--confirm_hits", type=int, default=3)
    p.add_argument("--reconfirm_hits", type=int, default=2)
    p.add_argument("--confirm_conf", type=float, default=0.3)
    p.add_argument("--reacquire_time", type=float, default=3.0, help="Giay dau sau khi mat: chi nhan gan vi tri cu")
    p.add_argument("--max_reacquire_dist_ratio", type=float, default=0.25)
    p.add_argument("--track_gate_ratio", type=float, default=0.10)

    # ROI + trigger
    p.add_argument("--roi_scale", type=float, default=4.0)
    p.add_argument("--roi_min", type=float, default=160.0)
    p.add_argument("--roi_lookahead_s", type=float, default=0.12, help="ROI phu them ~ van toc(px/s) * lookahead")
    p.add_argument("--roi_grow_s", type=float, default=12.0, help="ROI no them (ti le) moi giay mat muc tieu")
    p.add_argument("--lost_time", type=float, default=0.2, help="Trigger 1: mat muc tieu >= N giay -> LOST")
    p.add_argument("--motion_mode", default="disp", choices=["disp", "accel"])
    p.add_argument("--motion_ratio", type=float, default=3.0)
    p.add_argument("--motion_min_px", type=float, default=30.0)
    p.add_argument("--full_period", type=float, default=1.0, help="An toan: moi N giay chay full-frame (0 = tat)")
    p.add_argument("--async_full", action="store_true", help="Full-frame dinh ky chay bat dong bo (verify)")
    p.add_argument("--verify_miss_n", type=int, default=2, help="So lan verify lech lien tiep -> LOST")
    p.add_argument("--baseline", action="store_true")

    # Ego-motion
    p.add_argument("--ego", default="phase", choices=["phase", "none"])
    p.add_argument("--ego_scale", type=int, default=4)
    p.add_argument("--ego_min_resp", type=float, default=0.1)
    p.add_argument("--ego_sign", type=float, default=1.0, help="Dat -1 neu kiem tra thay bu nguoc dau")

    p.add_argument("--precision_px", type=float, default=20.0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--no_write_video", action="store_true")
    p.add_argument("--metrics_json", default=None)
    p.add_argument("--output", required=True)
    return p


def main():
    a = build_arg_parser().parse_args()

    if a.conf is not None:
        a.conf_full = a.conf_roi = a.conf
    if a.video and not a.sequence and not a.no_gt:
        a.no_gt = True

    # ---------- Nguon video + annotation ----------
    if a.live and not a.no_gt:
        raise ValueError("--live can di kem --no_gt --video <nguon>")
    if a.live and a.sim_fps > 0:
        raise ValueError("--live va --sim_fps khong dung cung nhau")
    if a.no_gt:
        if a.video is None:
            raise ValueError("--no_gt can di kem --video")
        vsrc = int(a.video) if str(a.video).isdigit() else str(a.video)
        seq_name = Path(str(a.video)).stem if not isinstance(vsrc, int) else f"camera{vsrc}"
        exist, gt_rect = None, None
    else:
        if not a.sequence:
            raise ValueError("Can --sequence (hoac dung --no_gt --video ...)")
        seq_dir = resolve_sequence(a)
        seq_name = a.sequence
        vsrc = str(seq_dir / f"{a.video_type}.mp4")
        with open(seq_dir / f"{a.video_type}.json") as f:
            ann = json.load(f)
        exist, gt_rect = ann["exist"], ann["gt_rect"]

    cap = cv2.VideoCapture(vsrc)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc video: {vsrc}")
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 0.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if a.live and (W == 0 or H == 0):
        raise RuntimeError("Khong mo duoc nguon live")
    fps_nom = a.nominal_fps if a.nominal_fps > 0 else (a.sim_fps if a.sim_fps > 0 else (fps_video or 25.0))

    # nguong goc -> pixel
    focal = a.focal_px
    if focal <= 0 and a.hfov_deg > 0:
        focal = (W / 2.0) / math.tan(math.radians(a.hfov_deg) / 2.0)
    motion_min_px = a.motion_min_px
    if a.motion_deg > 0 and focal > 0:
        motion_min_px = focal * math.tan(math.radians(a.motion_deg))

    kw = {}
    if a.device:
        kw["device"] = a.device
    if a.half:
        kw["half"] = True
    model = YOLO(a.model, task="detect")
    async_worker = None
    if a.async_full and not a.baseline:
        async_worker = AsyncFull(YOLO(a.model, task="detect"), a, kw)

    dt = DuckTracker(a, model, W, H, fps_nom, kw, async_worker, motion_min_px)
    metrics = Metrics(a)

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out_fps = a.sim_fps if a.sim_fps > 0 else (fps_video or fps_nom)
    writer = None
    if not a.no_write_video:
        writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))

    # ---------- Warm-up ----------
    dummy = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(max(0, a.warmup)):
        model.predict(dummy, conf=a.conf_full, iou=a.iou_nms, imgsz=a.imgsz, verbose=False, **kw)
        if async_worker is not None:
            async_worker.model.predict(dummy, conf=a.conf_full, iou=a.iou_nms, imgsz=a.imgsz,
                                       verbose=False, **kw)
    if not a.baseline:
        sizes = dt.buckets if a.roi_apparent > 0 else [a.roi_imgsz]
        for s in sizes:
            s = min(int(s), a.imgsz)
            d = np.zeros((s, s, 3), dtype=np.uint8)
            for _ in range(max(1, a.warmup // 2)):
                dt._roi_model(s).predict(d, conf=a.conf_roi, iou=a.iou_nms, imgsz=s, verbose=False, **kw)

    n_limit = len(exist) if exist is not None else None
    feeder = Feeder(a, cap, fps_video, n_limit)

    t_loop, t_total_lat = [], []
    n_proc = n_dropped = 0
    n_over_budget = 0
    last_out = (None, None, None)

    def gt_of(i):
        if exist is not None and i < len(exist) and int(exist[i]) == 1:
            return 1, [float(v) for v in gt_rect[i]]
        return 0, None

    try:
        while True:
            t_l0 = time.perf_counter()
            held, item = feeder.next()
            # frame bi bo (mo phong stream): giu ket qua cu
            for (hi, hfr) in held:
                ex_h, gt_h = gt_of(hi)
                metrics.update(ex_h, gt_h, last_out[0], last_out[1], hi)
                n_dropped += 1
                if writer is not None:
                    draw_frame(hfr, ex_h, gt_h, last_out[0], last_out[1], last_out[2], None,
                               f"frame {hi} [DROPPED - giu ket qua cu]", held=True)
                    writer.write(hfr)
            if item is None:
                break
            i, frame, ts, arrival = item
            ex, gt = gt_of(i)

            res = dt.step(frame, ts, gt)
            feeder.report(res["t_pipeline"])
            n_proc += 1
            if res["t_pipeline"] > dt.budget_s:
                n_over_budget += 1
            if feeder.mode == "sim":
                t_total_lat.append(feeder.vt - arrival)
            last_out = (res["pred_box"], res["track_id"], res["conf"])
            metrics.update(ex, gt, res["pred_box"], res["track_id"], i)

            if writer is not None:
                extra = f" trig={res['trig']}" if res["trig"] else ""
                if res["roi_sz"] is not None:
                    extra += f" sz={res['roi_sz']}"
                draw_frame(frame, ex, gt, res["pred_box"], res["track_id"], res["conf"], res["roi_draw"],
                           f"frame {i} [{res['state']}|{res['call_type']}{extra}] GT=xanh Pred=do ROI=vang")
                writer.write(frame)
            t_loop.append(time.perf_counter() - t_l0)
    except KeyboardInterrupt:
        print("\nDung boi nguoi dung (Ctrl-C)")
    finally:
        feeder.stop()
        if async_worker is not None:
            async_worker.stop()
        cap.release()
        if writer is not None:
            writer.release()

    # ======================= TONG HOP =======================
    st = dt.st
    n_frames = metrics.n_frames
    det_res = eval_detection(dt.det_records)
    trk_res = eval_tracking(metrics.ious, metrics.cerrs, metrics.nerrs, a.iou_success_thresh)
    if trk_res is not None:
        trk_res["precision_score"] = float((np.array(metrics.cerrs) <= a.precision_px).mean())

    neg_recs = [d for d, g in dt.det_records if g is None]
    raw_fp_frames = sum(1 for d in neg_recs if len(d) > 0 and (d[:, 4] >= a.det_thresh).any())
    raw_fp_rate = raw_fp_frames / len(neg_recs) if neg_recs else None

    n_neg = metrics.n_neg
    fa_rate = metrics.fa_frames / n_neg if n_neg else None
    neg_minutes = n_neg / fps_nom / 60.0 if n_neg else 0.0
    fa_per_min = metrics.fa_events / neg_minutes if neg_minutes > 0 else None
    lock_delay = None
    if metrics.first_exist is not None and metrics.first_pred_on_exist is not None:
        lock_delay = metrics.first_pred_on_exist - metrics.first_exist
    unrecovered = 1 if (dt.state == "LOST" and dt.lost_start_ts is not None) else 0

    lat_pipe, lat_full = stats_ms(dt.t_pipe), stats_ms(dt.t_full)
    lat_full_async = stats_ms(dt.t_full_async)
    lat_roi, lat_trk = stats_ms(dt.t_roi), stats_ms(dt.t_track)
    lat_loop, lat_total = stats_ms(t_loop), stats_ms(t_total_lat)
    sum_pipe = float(np.sum(dt.t_pipe)) if dt.t_pipe else 0.0
    thr_fps = n_proc / sum_pipe if sum_pipe > 0 else 0.0
    loop_fps = n_proc / float(np.sum(t_loop)) if t_loop and np.sum(t_loop) > 0 else 0.0
    over_ratio = n_over_budget / n_proc if n_proc else 0.0
    drop_ratio = n_dropped / n_frames if n_frames else 0.0
    full_pix = a.imgsz * (int(math.ceil(a.imgsz * H / max(W, 1) / 32.0)) * 32)
    cost = ((st["n_full"] * full_pix + dt.roi_pix_sum) / (max(n_proc, 1) * full_pix)) if n_proc else 0.0
    yolo_ms = ((sum(dt.t_full) + sum(dt.t_roi)) * 1000.0 / n_proc) if n_proc else 0.0
    roi_sz_stats = None
    if dt.roi_sz_list:
        arr = np.array(dt.roi_sz_list)
        vals, cnts = np.unique(arr, return_counts=True)
        roi_sz_stats = dict(mean=float(arr.mean()), min=int(arr.min()), max=int(arr.max()),
                            hist={int(v): int(c) for v, c in zip(vals, cnts)})

    mode = "BASELINE (YOLO toan anh moi frame)" if a.baseline else \
        ("DYNAMIC (ROI + trigger" + (" + async verify)" if async_worker else ")"))
    print(f"\n{'=' * 70}")
    print(f"KET QUA: {seq_name} | YOLO + OC-SORT v8 | {mode} | nguon={feeder.mode}")
    print(f"{'=' * 70}")
    if n_frames == 0:
        print("Khong doc duoc frame")
        return
    print(f"Tong frame video: {n_frames} | da xu ly: {n_proc} | bi bo: {n_dropped} ({drop_ratio:.1%})"
          f" | frame co output: {metrics.n_frames_tracked} ({metrics.n_frames_tracked / n_frames:.1%})")
    print(f"FPS danh nghia: {fps_nom:.1f} | ngan sach: {dt.budget_s * 1000:.1f} ms"
          f" | focal={focal:.1f}px | nguong motion toi thieu={motion_min_px:.1f}px"
          f" | ego hop le: {st['ego_valid']}/{n_proc}")
    print(f"Doi ID muc tieu: {metrics.id_switches} | Chuoi that bai lien tiep dai nhat: {metrics.max_lost_streak}")

    print("\n--- [1] DETECTION (chi tren frame chay YOLO toan anh) ---")
    if det_res:
        print(f"Precision     : {det_res['P']:.4f}  (conf={det_res['conf_at_best_f1']:.2f}, F1 max, IoU=0.5)")
        print(f"Recall        : {det_res['R']:.4f}")
        print(f"mAP@0.5       : {det_res['mAP50']:.4f}")
        print(f"mAP@0.5:0.95  : {det_res['mAP50_95']:.4f}")
        print(f"(so frame danh gia: {det_res['n_frames_eval']}, so GT: {det_res['n_gt']})")
        if not a.baseline:
            print("  luu y: bi lech vi chi tinh frame full-frame; chay --baseline de co so lieu detector day du")
    else:
        print("Khong co GT trong cac frame chay YOLO toan anh -> khong tinh duoc.")

    print("\n--- [2] TRACKING (frame co exist=1, ke ca frame bi bo) ---")
    if trk_res:
        print(f"Success Rate (IoU>={a.iou_success_thresh}) : {trk_res['success_rate']:.4f}")
        print(f"Success Score (AUC)       : {trk_res['success_score_auc']:.4f}")
        print(f"Precision Score (<={a.precision_px:.0f}px)   : {trk_res['precision_score']:.4f}")
        print(f"Precision AUC (0-50px)    : {trk_res['precision_auc_50px']:.4f}")
        print(f"Norm. Precision (AUC)     : {trk_res['norm_precision_auc']:.4f}")
        print(f"Mean IoU                  : {trk_res['mean_iou']:.4f}")
        if lock_delay is not None:
            print(f"Lock delay: {lock_delay} frame ({lock_delay / fps_nom * 1000:.0f} ms)")
        elif metrics.first_exist is not None:
            print("Lock delay: khong bao gio khoa duoc muc tieu dung luc vit xuat hien")
        print(f"Wrong-lock: {metrics.mislock_frames}/{metrics.n_alarm_pos} frame co output nhung IoU<0.05")
    else:
        print("Khong co frame exist=1.")

    print("\n--- [3] FALSE ALARM (frame khong co vit, exist=0) ---")
    if n_neg > 0 and (not a.no_gt or a.empty_video):
        print(f"So frame khong co vit       : {n_neg}")
        print(f"He thong bao nham (frame)     : {metrics.fa_frames} -> FA frame rate = {fa_rate:.2%}")
        print(f"So su kien bao nham lien tiep : {metrics.fa_events}"
              + (f"  (~{fa_per_min:.2f} su kien/phut)" if fa_per_min is not None else ""))
        if raw_fp_rate is not None:
            print(f"Detector tho co box>=det_thresh: {raw_fp_frames}/{len(neg_recs)} frame ({raw_fp_rate:.2%})")
    elif a.no_gt:
        print("Video khong co GT: bo qua false alarm (them --empty_video neu chac chan khong co vit).")
    else:
        print("Khong co frame exist=0. Dung --no_gt --video <video_khong_co_vit>.")

    print("\n--- [4] REAL-TIME ---")
    print(f"Throughput FPS (n_xu_ly / tong thoi gian pipeline)  : {thr_fps:.2f}")
    print(f"Loop FPS (gom doc + ve + ghi)                       : {loop_fps:.2f}")
    print(f"Latency pipeline (ms): mean {lat_pipe['mean']:.2f} | p50 {lat_pipe['p50']:.2f} | "
          f"p95 {lat_pipe['p95']:.2f} | p99 {lat_pipe['p99']:.2f} | max {lat_pipe['max']:.2f}")
    print(f"  - YOLO toan anh (dong bo): mean {lat_full['mean']:.2f} | p95 {lat_full['p95']:.2f} | max {lat_full['max']:.2f}")
    if async_worker is not None:
        print(f"  - YOLO toan anh (async)  : mean {lat_full_async['mean']:.2f} | p95 {lat_full_async['p95']:.2f}"
              f" (khong nam trong latency pipeline)")
    print(f"  - YOLO ROI               : mean {lat_roi['mean']:.2f} | p95 {lat_roi['p95']:.2f} | max {lat_roi['max']:.2f}")
    print(f"  - Tracker                : mean {lat_trk['mean']:.2f} | p95 {lat_trk['p95']:.2f}")
    if feeder.mode == "sim":
        print(f"Latency tong (den -> xong, gom hang doi, ms): mean {lat_total['mean']:.2f} | "
              f"p95 {lat_total['p95']:.2f} | p99 {lat_total['p99']:.2f} | max {lat_total['max']:.2f}")
    print(f"Vuot ngan sach: {n_over_budget}/{n_proc} frame ({over_ratio:.1%})"
          f" | hoan full-frame do qua tai: {st['n_degraded']} lan")
    ok_rt = thr_fps >= fps_nom and lat_pipe["p95"] <= dt.budget_s * 1000.0
    print(f"Danh gia: {'DAT' if ok_rt else 'CHUA DAT'} real-time"
          f" (throughput >= {fps_nom:.1f} FPS va p95 <= ngan sach)")

    print("\n--- [5] DYNAMIC UPDATE ---")
    print(f"YOLO toan anh : {st['n_full']}/{n_proc} frame ({st['n_full'] / max(n_proc, 1):.1%})"
          f" (async: gui {st['n_async_sub']}, xong {st['n_async_done']})")
    print(f"YOLO ROI      : {st['n_roi']}/{n_proc} frame ({st['n_roi'] / max(n_proc, 1):.1%})")
    if roi_sz_stats:
        print(f"imgsz ROI: TB {roi_sz_stats['mean']:.0f} | min {roi_sz_stats['min']} | max {roi_sz_stats['max']}")
        top = sorted(roi_sz_stats["hist"].items(), key=lambda kv: -kv[1])[:5]
        print("  phan bo imgsz ROI (top): " + ", ".join(f"{k}:{v}" for k, v in top))
    print(f"Chi phi YOLO uoc tinh theo pixel so voi baseline: {cost:.1%}")
    print(f"Thoi gian YOLO dong bo moi frame: {yolo_ms:.2f} ms")
    print(f"Frame o SEARCH/LOST: {st['frames_search_lost']}")
    print(f"Trigger: lost={st['trig_lost']} | motion={st['trig_motion']} | periodic={st['trig_periodic']}"
          f" | verify={st['trig_verify']}")
    print(f"So lan khoa: {st['n_locks']} | Khoi phuc: {len(dt.recover_times)}"
          + (f" (TB {np.mean(dt.recover_times):.2f} s)" if dt.recover_times else "")
          + (" | dang mat muc tieu o cuoi" if unrecovered else ""))
    print(f"Video ket qua: {a.output}" if writer is not None else "Khong ghi video (--no_write_video)")

    if a.metrics_json:
        out = dict(
            sequence=seq_name, mode="baseline" if a.baseline else "dynamic", source=feeder.mode,
            config={k: v for k, v in vars(a).items() if k not in ("model", "output", "metrics_json")},
            detection=det_res, tracking=trk_res,
            false_alarm=dict(n_neg_frames=n_neg, fa_frames=metrics.fa_frames, fa_frame_rate=fa_rate,
                             fa_events=metrics.fa_events, fa_events_per_min=fa_per_min,
                             raw_detector_fp_frames=raw_fp_frames if neg_recs else None,
                             raw_detector_fp_rate=raw_fp_rate,
                             wrong_lock_frames=metrics.mislock_frames,
                             alarm_frames_on_positive=metrics.n_alarm_pos),
            lock=dict(first_exist=metrics.first_exist, first_pred_on_exist=metrics.first_pred_on_exist,
                      lock_delay_frames=lock_delay, n_locks=st["n_locks"],
                      recover_times_s=dt.recover_times, unrecovered=unrecovered),
            realtime=dict(throughput_fps=thr_fps, loop_fps=loop_fps, budget_ms=dt.budget_s * 1000.0,
                          over_budget_ratio=over_ratio, drop_ratio=drop_ratio,
                          n_processed=n_proc, n_dropped=n_dropped,
                          latency_pipeline_ms=lat_pipe, latency_yolo_full_ms=lat_full,
                          latency_yolo_full_async_ms=lat_full_async, latency_yolo_roi_ms=lat_roi,
                          latency_tracker_ms=lat_trk, latency_loop_ms=lat_loop,
                          latency_total_ms=lat_total, yolo_ms_per_frame=yolo_ms),
            dynamic=dict(n_frames=n_frames, n_processed=n_proc, counters=st,
                         full_ratio=st["n_full"] / max(n_proc, 1), roi_ratio=st["n_roi"] / max(n_proc, 1),
                         yolo_cost_vs_baseline=cost, roi_imgsz_stats=roi_sz_stats),
            id_switches=metrics.id_switches, max_lost_streak=metrics.max_lost_streak,
        )
        Path(a.metrics_json).parent.mkdir(parents=True, exist_ok=True)
        with open(a.metrics_json, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"Da luu chi so: {a.metrics_json}")


if __name__ == "__main__":
    main()
