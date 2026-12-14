#!/usr/bin/env python3
import argparse
import csv
import signal
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drone_detection import DetectorConfig, DroneTracker, LiveDroneTracker  # noqa: E402
from drone_detection.sources import LatestFrameReader, parse_source, source_fps  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="video file | camera index | rtsp://... | udp:<port> | gst:<pipeline>")
    p.add_argument("--compute", choices=["cpu", "gpu"], default="gpu",
                   help="gpu = CUDA + half + SAHI (default); cpu = full-frame YOLO only")
    p.add_argument("--model", default=None, help="YOLO weights (default weights/best.pt)")
    p.add_argument("--asso-func", default="centroid",
                   choices=["iou", "giou", "diou", "ciou", "centroid"])
    p.add_argument("--fps", type=float, default=0.0, help="override source FPS (0 = from source)")
    p.add_argument("--native-size", default=None,
                   help="WxH pixel frame of the output boxes (default = frame size)")
    p.add_argument("--csv", default=None, help="write one row per processed frame")
    p.add_argument("--video-out", default=None, help="write an annotated MP4")
    p.add_argument("--raw-out", default=None,
                   help="write the unannotated frames as MP4 (to build test videos from a stream)")
    p.add_argument("--show", action="store_true", help="preview window (q to quit)")
    p.add_argument("--max-seconds", type=float, default=0.0, help="stop after N s (0 = until end)")
    p.add_argument("--max-frames", type=int, default=0, help="offline: stop after N frames")
    p.add_argument("--stream-timeout", type=float, default=10.0,
                   help="live: after the first frame, stop when no frame arrives for N s")
    p.add_argument("--quiet", action="store_true", help="only print state changes + summary")
    p.add_argument("--tracker-arg", action="append", default=[],
                   help="extra DuckTracker flag, repeatable, e.g. --tracker-arg=--confirm_hits=3")
    return p.parse_args()


def draw(frame, bbox, track_id, text):
    if bbox is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(frame, f"id={track_id}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)


def main():
    a = parse_args()
    extra = []
    for item in a.tracker_arg:
        extra += item.split("=", 1) if item.startswith("--") and "=" in item else [item]
    cfg = DetectorConfig(compute=a.compute, asso_func=a.asso_func, extra_tracker_args=tuple(extra),
                         **({"model_path": a.model} if a.model else {}))
    cap_args, live, desc = parse_source(a.source)
    reader = cap = None
    if live:
        reader = LatestFrameReader(cap_args)   # opens in its own thread (may block on GStreamer)
        fps = a.fps or 20.0
    else:
        cap = cv2.VideoCapture(*cap_args)
        if not cap.isOpened():
            sys.exit(f"[DETECT] cannot open source: {desc}")
        fps = a.fps or source_fps(cap)
    native = tuple(int(v) for v in a.native_size.lower().split("x")) if a.native_size else None
    print(f"[DETECT] source={desc} live={live} fps={fps:g} compute={cfg.compute} "
          f"sahi={cfg.use_sahi} model={cfg.model_path}")
    print(f"[DETECT] tracker args: {' '.join(cfg.tracker_args())}")

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    writer = csv_file = None
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        csv_file = open(a.csv, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["frame", "t_s", "state", "track_id", "conf",
                         "x1", "y1", "x2", "y2", "cx", "cy", "pipeline_ms"])
    vout = rout = None

    tracker = None
    n = n_track = 0
    last_state = None
    t_start = time.monotonic()
    last_frame_t = t_start
    seq = 0
    try:
        while not stop["flag"]:
            if a.max_seconds and time.monotonic() - t_start >= a.max_seconds:
                print("[DETECT] --max-seconds reached")
                break
            if live:
                if reader.failed:
                    sys.exit(f"[DETECT] cannot open source: {desc}")
                frame, seq = reader.read(seq)
                ok = frame is not None
            else:
                ok, frame = cap.read()
            if not ok:
                # Live: tolerate short gaps; a stream silent for --stream-timeout s has ended.
                if live and (tracker is None or time.monotonic() - last_frame_t < a.stream_timeout):
                    continue
                if live:
                    print(f"[DETECT] no frame for {a.stream_timeout:g} s; stream ended")
                break
            last_frame_t = time.monotonic()
            h, w = frame.shape[:2]
            if tracker is None:
                if live:
                    tracker = LiveDroneTracker(cfg, fps, native or (w, h)).start()
                else:
                    tracker = DroneTracker(cfg, fps, native)
                print(f"[DETECT] frame {w}x{h}; model loaded")

            if live:
                t = time.monotonic()
                tracker.submit(frame, t)
                if tracker.error is not None:
                    sys.exit(f"[DETECT] worker error: {tracker.error}")
                bbox, tid, _ = tracker.latest()
                state, conf, pipe_ms = ("TRACK" if bbox else "-"), None, 0.0
                t_rel = t - t_start
            else:
                t_rel = n / fps
                det = tracker.step(frame, t_rel)
                bbox, tid, state, conf, pipe_ms = (det.bbox, det.track_id, det.state,
                                                   det.conf, det.pipeline_ms)
            n += 1
            n_track += bbox is not None

            if writer:
                row = [n - 1, f"{t_rel:.3f}", state, "" if bbox is None else tid,
                       "" if conf is None else f"{conf:.3f}"]
                if bbox is None:
                    row += [""] * 6
                else:
                    x1, y1, x2, y2 = bbox
                    row += [f"{v:.1f}" for v in (x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2)]
                writer.writerow(row + [f"{pipe_ms:.1f}"])

            if not a.quiet or state != last_state:
                if bbox is None:
                    print(f"[DETECT] #{n-1} t={t_rel:.2f}s state={state} no box", flush=True)
                else:
                    x1, y1, x2, y2 = bbox
                    ctext = "" if conf is None else f" conf={conf:.2f}"
                    print(f"[DETECT] #{n-1} t={t_rel:.2f}s state={state} id={tid}{ctext} "
                          f"box=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f}) {pipe_ms:.0f}ms", flush=True)
            last_state = state

            if a.raw_out:
                if rout is None:
                    Path(a.raw_out).parent.mkdir(parents=True, exist_ok=True)
                    rout = cv2.VideoWriter(a.raw_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                rout.write(frame)
            if a.video_out or a.show:
                draw(frame, bbox, tid, f"{state} t={t_rel:.2f}s")
                if a.video_out:
                    if vout is None:
                        Path(a.video_out).parent.mkdir(parents=True, exist_ok=True)
                        vout = cv2.VideoWriter(a.video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    vout.write(frame)
                if a.show:
                    cv2.imshow("Drone Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if a.max_frames and n >= a.max_frames:
                break
            if a.max_seconds and time.monotonic() - t_start >= a.max_seconds:
                break
    finally:
        if reader is not None:
            reader.stop()   # daemon thread; a blocked GStreamer read ends with the process
        else:
            cap.release()
        if live and tracker is not None:
            tracker.close()
        for out in (vout, rout):
            if out is not None:
                out.release()
        if csv_file:
            csv_file.close()
        if a.show:
            cv2.destroyAllWindows()
    wall = time.monotonic() - t_start
    print(f"[DETECT] done: frames={n} with_box={n_track} ({100.0*n_track/max(n,1):.1f}%) "
          f"wall={wall:.1f}s ({n/max(wall,1e-9):.1f} frame/s)")


if __name__ == "__main__":
    main()
