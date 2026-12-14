import threading
import time

import cv2


def udp_h264_pipeline(port):
    # Low-latency RTP/H.264 pipeline that always delivers the newest frame.
    return (f"udpsrc port={int(port)} ! application/x-rtp, payload=96 ! "
            "rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! "
            "queue max-size-buffers=1 leaky=downstream ! "
            "appsink drop=true max-buffers=1 sync=false")


def parse_source(spec):
    """Return (VideoCapture args tuple, is_live, description)."""
    spec = str(spec)
    if spec.isdigit():
        return (int(spec),), True, f"camera {spec}"
    if spec.startswith("udp:"):
        return (udp_h264_pipeline(spec.split(":", 1)[1]), cv2.CAP_GSTREAMER), True, f"RTP/H.264 {spec}"
    if spec.startswith("gst:"):
        return (spec[4:], cv2.CAP_GSTREAMER), True, "GStreamer pipeline"
    return (spec,), "://" in spec, spec


def open_source(spec):
    """Blocking open (use for files). Returns (cv2.VideoCapture, is_live, description)."""
    args, live, desc = parse_source(spec)
    return cv2.VideoCapture(*args), live, desc


def source_fps(cap, fallback=20.0):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and 1.0 <= fps <= 240.0 else fallback


class LatestFrameReader:
    """Open + read a live source in a daemon thread; keep only the newest frame.

    read(last_seq, timeout) never blocks longer than timeout. `failed` is set if the source
    could not be opened.
    """

    def __init__(self, capture_args):
        self.args = capture_args
        self.cond = threading.Condition()
        self.frame, self.seq = None, 0
        self.opened = self.failed = self.ended = False
        self.cap = None
        self.thread = threading.Thread(target=self._run, name="frame-reader", daemon=True)
        self.thread.start()

    def _run(self):
        self.cap = cv2.VideoCapture(*self.args)
        if not self.cap.isOpened():
            self.failed = True
            return
        self.opened = True
        while not self.ended:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self.cond:
                self.frame, self.seq = frame, self.seq + 1
                self.cond.notify_all()
        self.cap.release()

    def read(self, last_seq, timeout=0.1):
        """(frame, seq) newer than last_seq, or (None, last_seq) after timeout."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq, timeout=timeout)
            if self.seq == last_seq:
                return None, last_seq
            return self.frame, self.seq

    def stop(self):
        self.ended = True   # a read blocked inside GStreamer ends with the process
