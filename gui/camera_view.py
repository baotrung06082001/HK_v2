"""gui/camera_view.py -- KSISR drone camera FOV display with military-style flight HUD overlay.

Renders:
  * Gazebo camera RGB frame (aspect-preserving) or dark tactical standby horizon when camera is offline
  * Detector bounding box and status badge (bottom-left)
  * White-with-black-outline KSISR flight HUD:
      - Top-left: ALT (AGL, m), VEL (km/h), ACC (G), THR (%)
      - Top-center: Roll readout + circular roll icon
      - Top-right: Fixed G-meter circle with moving acceleration direction dot
      - Center: Gyro artificial horizon + pitch ladder + inward horizon triangles + pitch readout
      - Bottom-right: KSISR geodetic LAT / LON
      - Tracks which KSISR index is selected via TARGET QUEUE
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath,
                           QPen, QPolygonF)
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme

DET_STALE_S = 0.6        # ignore detector bbox older than current image by more than this
DET_COLOR = QColor(40, 230, 90)
G_FULL_SCALE = 2.5       # full-scale radius of the HUD G-meter circle [G]


@dataclass
class CameraHudData:
    ksisr_index: int = 1
    alt_agl_m: float = math.nan
    vel_kmh: float = math.nan
    acc_g: float = math.nan
    acc_fwd_g: float = math.nan
    acc_right_g: float = math.nan
    throttle_pct: float = math.nan
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    lat_deg: float = math.nan
    lon_deg: float = math.nan


def bbox_to_widget(bbox, img_w: int, img_h: int, r: QRectF, det_w: Optional[int] = None,
                   det_h: Optional[int] = None) -> QRectF:
    """Map detector bbox [x1,y1,x2,y2] (det_w x det_h pixels) into widget image rectangle r."""
    dw, dh = det_w or img_w, det_h or img_h
    sx, sy = r.width() / dw, r.height() / dh
    x1, y1, x2, y2 = bbox
    return QRectF(r.left() + x1 * sx, r.top() + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)


def _draw_outlined_text(p: QPainter, x: float, y: float, text: str, font: QFont,
                        fill: QColor = QColor("#ffffff"), outline: QColor = QColor("#000000"),
                        stroke_w: float = 2.6) -> None:
    """Draw crisp white text with a dark outline using cached glyph rendering (fast at 60 Hz)."""
    d = max(1.0, 0.5 * stroke_w)
    p.setFont(font)
    p.setPen(outline)
    p.drawText(QPointF(x - d, y), text)
    p.drawText(QPointF(x + d, y), text)
    p.drawText(QPointF(x, y - d), text)
    p.drawText(QPointF(x, y + d), text)
    p.setPen(fill)
    p.drawText(QPointF(x, y), text)


def _draw_outlined_line(p: QPainter, a: QPointF, b: QPointF, width: float = 1.6) -> None:
    p.setPen(QPen(QColor(0, 0, 0, 220), width + 2.0, Qt.SolidLine, Qt.FlatCap))
    p.drawLine(a, b)
    p.setPen(QPen(QColor("#ffffff"), width, Qt.SolidLine, Qt.FlatCap))
    p.drawLine(a, b)


def _draw_outlined_poly(p: QPainter, poly: QPolygonF, fill: QColor = QColor("#ffffff")) -> None:
    p.setPen(QPen(QColor("#000000"), 1.6, Qt.SolidLine, Qt.SquareCap, Qt.MiterJoin))
    p.setBrush(fill)
    p.drawPolygon(poly)


class CameraView(QWidget):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._img: Optional[QImage] = None
        self._buf: Optional[np.ndarray] = None            # keep numpy backing buffer alive with QImage
        self._t = math.nan
        self._version = -1
        self._arrivals: deque = deque(maxlen=61)          # ~1 s at 60.3 Hz
        self.title = "Camera"
        self.hint = "No camera image — Start Gazebo in Settings -> Mission"
        self.crosshair = True
        self._det: Optional[dict] = None
        self._det_arrivals: deque = deque(maxlen=30)
        self._hud: CameraHudData = CameraHudData()
        self._signal_lost: bool = False
        self._signal_lost_reason: str = ""
        self._mission_accomplished: bool = False
        self.paint_ms: list = []                          # paintEvent timings (logged by MainWindow)

    @property
    def has_image(self) -> bool:
        return self._img is not None

    @property
    def signal_lost(self) -> bool:
        return self._signal_lost

    @property
    def ksisr_index(self) -> int:
        return self._hud.ksisr_index

    def set_signal_lost(self, lost: bool, reason: str = "", accomplished: bool = False) -> None:
        """Cut or restore the camera FOV feed (e.g., immediate link loss on interceptor impact)."""
        lost = bool(lost)
        accomplished = bool(accomplished)
        if (lost == self._signal_lost and reason == self._signal_lost_reason
                and accomplished == self._mission_accomplished):
            return
        self._signal_lost = lost
        self._signal_lost_reason = reason
        self._mission_accomplished = accomplished
        if lost:
            self._img, self._buf, self._version = None, None, -1
            self._arrivals.clear()
            self._det = None
            self._det_arrivals.clear()
        self.update()

    def set_ksisr_index(self, idx: int) -> None:
        if idx != self._hud.ksisr_index:
            self._hud.ksisr_index = int(idx)
            self.update()

    def set_hud(self, hud: CameraHudData) -> None:
        self._hud = hud
        # During live 60 Hz camera streaming, set_frame() already drives repaints; avoid redundant 30 Hz repaints.
        if self._img is None and not self._signal_lost:
            self.update()

    def fps(self) -> float:
        a = self._arrivals
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) >= 2 and a[-1] > a[0] else math.nan

    def set_frame(self, rgb: Optional[np.ndarray], t_s: float = math.nan, version: int = 0) -> None:
        """rgb: HxWx3 uint8. Same version -> skip (cheap to call every tick)."""
        if self._signal_lost:
            return
        if rgb is None:
            if self._img is not None:
                self._img, self._buf, self._version = None, None, -1
                self.update()
            return
        if version == self._version:
            return
        self._version = version
        buf = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = buf.shape[:2]
        self._buf = buf
        self._img = QImage(buf.data, w, h, 3 * w, QImage.Format_RGB888)
        self._t = t_s
        self._arrivals.append(time.monotonic())
        self.update()

    def set_detection(self, det: Optional[dict]) -> None:
        if self._signal_lost:
            return
        if det is self._det:
            return
        if det is not None and (self._det is None or det.get("n") != self._det.get("n")):
            self._det_arrivals.append(time.monotonic())
        self._det = det
        self.update()

    def det_fps(self) -> float:
        a = self._det_arrivals
        return (len(a) - 1) / (a[-1] - a[0]) if len(a) >= 2 and a[-1] > a[0] else math.nan

    def visible_bbox(self) -> Optional[list]:
        d = self._det
        if d is None or d.get("bbox") is None:
            return None
        if math.isfinite(self._t) and abs(self._t - float(d["t"])) > DET_STALE_S:
            return None
        return d["bbox"]

    def clear(self, hint: Optional[str] = None) -> None:
        if hint is not None:
            self.hint = hint
        self._img, self._buf, self._version = None, None, -1
        self._arrivals.clear()
        self._det = None
        self._det_arrivals.clear()
        self._signal_lost = False
        self._signal_lost_reason = ""
        self._mission_accomplished = False
        self.update()

    def paintEvent(self, e) -> None:
        t0 = time.perf_counter()
        self._paint(e)
        if len(self.paint_ms) < 2000:
            self.paint_ms.append(1e3 * (time.perf_counter() - t0))

    def _paint(self, _e) -> None:
        p = QPainter(self)

        W, H = self.width(), self.height()
        if self._signal_lost:
            r = QRectF(0, 0, W, H)
            self._paint_signal_lost(p, r)
            p.end()
            return
        if self._img is not None:
            p.fillRect(self.rect(), QColor("#05080d"))
            iw, ih = self._img.width(), self._img.height()
            k = min(W / iw, H / ih)
            r = QRectF((W - iw * k) / 2, (H - ih * k) / 2, iw * k, ih * k)
            # Fast transform for 60 Hz 1440x1080 live video avoids multi-ms CPU bilinear spikes.
            p.drawImage(r, self._img)
        else:
            r = QRectF(0, 0, W, H)
            self._paint_standby_bg(p, r)

        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)

        # ---- Flight HUD overlay (white text/graphics with crisp black outline)
        self._paint_hud(p, r)

        # ---- Detector bbox + status badge
        if self._img is not None:
            self._paint_detection(p, r, self._img.width(), self._img.height())

        # ---- Top-left camera / KSISR header badge
        f = QFont(theme.mono_font_family())
        f.setPointSizeF(8.5)
        f.setBold(True)
        p.setFont(f)
        if self._img is not None:
            fps = self.fps()
            txt = (f"{self.title} [KSISR {self._hud.ksisr_index}]   {self._img.width()}\u00d7{self._img.height()}"
                   + (f"   t={self._t:.1f} s" if math.isfinite(self._t) else "")
                   + (f"   {fps:.1f} Hz" if math.isfinite(fps) else ""))
        else:
            txt = f"{self.title} [KSISR {self._hud.ksisr_index}]   STANDBY"
        br = p.fontMetrics().boundingRect(txt)
        box = QRectF(r.left() + 6, r.top() + 6, br.width() + 12, br.height() + 6)
        p.fillRect(box, QColor(0, 0, 0, 165))
        p.setPen(QColor("#ffffff"))
        p.drawText(box, Qt.AlignCenter, txt)

        if self._img is None and self.hint:
            hf = QFont(theme.ui_font_family())
            hf.setPointSizeF(8.5)
            p.setFont(hf)
            p.setPen(QColor(180, 195, 210, 170))
            p.drawText(QRectF(r.left() + 8, r.bottom() - 56, r.width() - 16, 20),
                       Qt.AlignCenter, self.hint.splitlines()[0])
        p.end()

    def _paint_standby_bg(self, p: QPainter, r: QRectF) -> None:
        """Clean tactical dark sky/ground horizon backdrop when live Gazebo camera is offline."""
        cy = r.center().y()
        sky = QLinearGradient(0, r.top(), 0, cy)
        sky.setColorAt(0.0, QColor("#0d1520"))
        sky.setColorAt(1.0, QColor("#1e2d3d"))
        p.fillRect(QRectF(r.left(), r.top(), r.width(), cy - r.top()), sky)
        gnd = QLinearGradient(0, cy, 0, r.bottom())
        gnd.setColorAt(0.0, QColor("#181e26"))
        gnd.setColorAt(1.0, QColor("#0c1015"))
        p.fillRect(QRectF(r.left(), cy, r.width(), r.bottom() - cy), gnd)

    def _paint_signal_lost(self, p: QPainter, r: QRectF) -> None:
        """Draw severed-link tactical screen once KSISR impacts and its FOV feed is disconnected."""
        p.fillRect(r, QColor("#05070b"))
        # Subtle horizontal tactical scanlines
        scan_pen = QPen(QColor(255, 255, 255, 10), 1.0)
        p.setPen(scan_pen)
        y = r.top() + 2.0
        while y < r.bottom():
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            y += 4.0

        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        mono = theme.mono_font_family()

        # Top-left header badge
        hf = QFont(mono)
        hf.setPointSizeF(8.5)
        hf.setBold(True)
        p.setFont(hf)
        status_tag = "DISCONNECTED" if self._mission_accomplished else "SIGNAL LOST"
        hdr = f"{self.title} [KSISR {self._hud.ksisr_index}]   {status_tag}"
        br = p.fontMetrics().boundingRect(hdr)
        hbox = QRectF(r.left() + 6, r.top() + 6, br.width() + 14, br.height() + 6)
        p.fillRect(hbox, QColor(0, 0, 0, 195))
        p.setPen(QColor("#39e58c" if self._mission_accomplished else "#ff5c5c"))
        p.drawText(hbox, Qt.AlignCenter, hdr)

        # Centered tactical status box
        w, h = r.width(), r.height()
        box_w = min(max(w * 0.78, 220.0), 460.0)
        box_h = 84.0 if self._mission_accomplished else 74.0
        cx, cy = r.center().x(), r.center().y()
        card = QRectF(cx - 0.5 * box_w, cy - 0.5 * box_h, box_w, box_h)

        accent = QColor("#39e58c") if self._mission_accomplished else QColor("#ff5c5c")
        bg = QColor(6, 22, 14, 230) if self._mission_accomplished else QColor(24, 8, 10, 225)
        p.setBrush(bg)
        p.setPen(QPen(accent, 1.8))
        p.drawRoundedRect(card, 3.0, 3.0)

        tf = QFont(mono)
        tf.setPointSizeF(max(11.0, min(15.0, h * 0.045)))
        tf.setBold(True)
        p.setFont(tf)
        p.setPen(accent)
        title = "MISSION ACCOMPLISHED" if self._mission_accomplished else "SIGNAL LOST"
        p.drawText(QRectF(card.left() + 8, card.top() + 10, card.width() - 16, 28), Qt.AlignCenter, title)

        sf = QFont(mono)
        sf.setPointSizeF(max(8.0, min(9.5, h * 0.028)))
        sf.setBold(True)
        p.setFont(sf)
        p.setPen(QColor("#e6edf3"))
        sub1 = (
            f"KSISR {self._hud.ksisr_index} FOV DISCONNECTED"
            if not self._signal_lost_reason else self._signal_lost_reason
        )
        p.drawText(QRectF(card.left() + 8, card.top() + 38, card.width() - 16, 18), Qt.AlignCenter, sub1)

        df = QFont(mono)
        df.setPointSizeF(max(7.5, min(8.5, h * 0.024)))
        p.setFont(df)
        p.setPen(QColor("#9aa6b2"))
        sub2 = (
            f"KSISR {self._hud.ksisr_index} LINK TERMINATED · GAZEBO DISCONNECTED"
            if self._mission_accomplished
            else "IMPACT CONFIRMED · MONITORING TARGET ON RADAR"
        )
        p.drawText(QRectF(card.left() + 8, card.top() + 56, card.width() - 16, 18), Qt.AlignCenter, sub2)

    def _paint_hud(self, p: QPainter, r: QRectF) -> None:
        hud = self._hud
        mono = theme.mono_font_family()
        w, h = r.width(), r.height()
        if w < 120 or h < 100:
            return

        # ---- Upper-left telemetry: ALT, VEL, ACC, THR
        tf = QFont(mono)
        tf.setPointSizeF(max(9.0, min(12.0, h * 0.029)))
        tf.setBold(True)
        lh = tf.pointSizeF() * 1.55
        x0 = r.left() + max(14.0, w * 0.04)
        y0 = r.top() + max(44.0, h * 0.13)

        alt_s = f"{hud.alt_agl_m:6.0f} M" if math.isfinite(hud.alt_agl_m) else "   --- M"
        vel_s = f"{hud.vel_kmh:6.1f} km/h" if math.isfinite(hud.vel_kmh) else "   --- km/h"
        acc_s = f"{hud.acc_g:6.2f} G" if math.isfinite(hud.acc_g) else "   --- G"
        thr_s = f"{hud.throttle_pct:6.0f} %" if math.isfinite(hud.throttle_pct) else "   --- %"
        _draw_outlined_text(p, x0, y0, f"ALT  {alt_s}", tf)
        _draw_outlined_text(p, x0, y0 + lh, f"VEL  {vel_s}", tf)
        _draw_outlined_text(p, x0, y0 + 2 * lh, f"ACC  {acc_s}", tf)
        _draw_outlined_text(p, x0, y0 + 3 * lh, f"THR  {thr_s}", tf)

        # ---- Upper-right G-meter: fixed circle + moving dot showing body-frame acceleration direction
        self._paint_g_meter(p, r, hud, mono)

        # ---- Top-center Roll angle + circular arrow indicator
        roll_deg = hud.roll_deg if math.isfinite(hud.roll_deg) else 0.0
        pitch_deg = hud.pitch_deg if math.isfinite(hud.pitch_deg) else 0.0
        rf = QFont(mono)
        rf.setPointSizeF(max(9.5, min(13.5, h * 0.033)))
        rf.setBold(True)
        roll_txt = f"{roll_deg:+.0f}\u00b0" if abs(roll_deg) >= 0.5 else "0\u00b0"
        rx = r.center().x() - 18.0
        ry = r.top() + max(34.0, h * 0.095)
        _draw_outlined_text(p, rx, ry, roll_txt, rf)
        # Small circular arrow icon beside roll readout
        arc_c = QPointF(rx + len(roll_txt) * (rf.pointSizeF() * 0.72) + 12.0, ry - rf.pointSizeF() * 0.45)
        arc_r = max(6.0, rf.pointSizeF() * 0.55)
        arc_rect = QRectF(arc_c.x() - arc_r, arc_c.y() - arc_r, 2 * arc_r, 2 * arc_r)
        p.setPen(QPen(QColor("#000000"), 3.2))
        p.drawArc(arc_rect, -50 * 16, 260 * 16)
        p.setPen(QPen(QColor("#ffffff"), 1.5))
        p.drawArc(arc_rect, -50 * 16, 260 * 16)

        # ---- Center Gyro Artificial Horizon & Pitch Ladder
        cx, cy = r.center().x(), r.center().y() + h * 0.04
        half_span = min(w * 0.33, 235.0)
        ladder_x = half_span * 0.86
        px_per_deg = max(2.0, min(3.4, h * 0.0072))
        pitch_shift = float(np.clip(pitch_deg * px_per_deg, -h * 0.15, h * 0.15))

        p.save()
        # Clip gyro ladder cleanly below upper-left telemetry & above bottom badges
        p.setClipRect(QRectF(r.left() + 12, r.top() + max(122.0, h * 0.30), w - 24, max(h * 0.54, 40.0)))
        p.translate(cx, cy)
        p.rotate(-float(np.clip(roll_deg, -60.0, 60.0)))

        # Main horizon line (with slight gap for center crosshair)
        hy = pitch_shift
        _draw_outlined_line(p, QPointF(-half_span, hy), QPointF(-10.0, hy), 1.6)
        _draw_outlined_line(p, QPointF(10.0, hy), QPointF(half_span, hy), 1.6)

        # Left and right pitch ladder bars (±5, ±10, ±15, ±20 deg)
        for deg in (-20, -15, -10, -5, 5, 10, 15, 20):
            yy = hy - deg * px_per_deg
            bar_w = 24.0 if deg % 10 == 0 else 15.0
            _draw_outlined_line(p, QPointF(-ladder_x, yy), QPointF(-ladder_x + bar_w, yy), 1.4)
            _draw_outlined_line(p, QPointF(ladder_x - bar_w, yy), QPointF(ladder_x, yy), 1.4)

        # Left & right inward-pointing horizon triangles
        ts = 9.0
        left_tri = QPolygonF([QPointF(-half_span - ts * 1.4, hy - ts * 0.8),
                              QPointF(-half_span, hy),
                              QPointF(-half_span - ts * 1.4, hy + ts * 0.8)])
        right_tri = QPolygonF([QPointF(half_span + ts * 1.4, hy - ts * 0.8),
                               QPointF(half_span, hy),
                               QPointF(half_span + ts * 1.4, hy + ts * 0.8)])
        _draw_outlined_poly(p, left_tri)
        _draw_outlined_poly(p, right_tri)
        p.restore()

        # Fixed center boresight crosshair '+'
        cs = 9.0
        _draw_outlined_line(p, QPointF(cx - cs, cy), QPointF(cx + cs, cy), 2.0)
        _draw_outlined_line(p, QPointF(cx, cy - cs), QPointF(cx, cy + cs), 2.0)

        # Right-side numeric Pitch readout + vertical double-arrow
        pitch_txt = f"{pitch_deg:+.0f}\u00b0" if abs(pitch_deg) >= 0.5 else "0\u00b0"
        px_lbl = min(cx + half_span + 20.0, r.right() - 56.0)
        _draw_outlined_text(p, px_lbl, cy + 5.0, f"{pitch_txt}\u2195", rf)

        # ---- Bottom-right KSISR Geodetic Coordinates: LAT / LON
        cf = QFont(mono)
        cf.setPointSizeF(max(8.5, min(11.5, h * 0.028)))
        cf.setBold(True)
        lat_s = f"LAT  {hud.lat_deg:10.6f}" if math.isfinite(hud.lat_deg) else "LAT         ---"
        lon_s = f"LON  {hud.lon_deg:10.6f}" if math.isfinite(hud.lon_deg) else "LON         ---"
        fm = p.fontMetrics()
        # Use QFontMetrics of cf
        p.setFont(cf)
        cw = max(p.fontMetrics().horizontalAdvance(lat_s), p.fontMetrics().horizontalAdvance(lon_s))
        cx_ll = r.right() - cw - 14.0
        cy_ll = r.bottom() - 34.0
        _draw_outlined_text(p, cx_ll, cy_ll, lat_s, cf)
        _draw_outlined_text(p, cx_ll, cy_ll + cf.pointSizeF() * 1.55, lon_s, cf)

    def _paint_g_meter(self, p: QPainter, r: QRectF, hud: CameraHudData, mono: str) -> None:
        """Draw fixed circular G-meter in the upper-right with a moving dot indicating acceleration direction.
        Up = forward acceleration, down = braking, right = rightward acceleration, left = leftward."""
        w, h = r.width(), r.height()
        g_r = max(18.0, min(30.0, min(w, h) * 0.068))
        gx = r.right() - g_r - max(14.0, w * 0.038)
        gy = r.top() + g_r + max(24.0, h * 0.075)
        center = QPointF(gx, gy)

        p.save()
        # Dark translucent backdrop inside the fixed circle
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(QColor(0, 0, 0, 115)))
        p.drawEllipse(center, g_r, g_r)

        # Subtle inner 1 G reference ring and crosshairs
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 80), 1.0))
        r_1g = g_r * (1.0 / G_FULL_SCALE)
        p.drawEllipse(center, r_1g, r_1g)
        p.drawLine(QPointF(gx - g_r, gy), QPointF(gx + g_r, gy))
        p.drawLine(QPointF(gx, gy - g_r), QPointF(gx, gy + g_r))

        # Fixed outer circle (dark outline + crisp white ring) + top forward tick
        p.setPen(QPen(QColor("#000000"), 3.2))
        p.drawEllipse(center, g_r, g_r)
        p.setPen(QPen(QColor("#ffffff"), 1.6))
        p.drawEllipse(center, g_r, g_r)
        _draw_outlined_line(p, QPointF(gx, gy - g_r - 3.0), QPointF(gx, gy - g_r + 2.0), 1.6)

        # Moving acceleration dot (and direction vector from center)
        dot_r = max(3.2, g_r * 0.16)
        has_vec = math.isfinite(hud.acc_fwd_g) and math.isfinite(hud.acc_right_g)
        if has_vec:
            nx = hud.acc_right_g / G_FULL_SCALE
            ny = -hud.acc_fwd_g / G_FULL_SCALE
            mag = math.hypot(nx, ny)
            max_frac = 0.86
            if mag > max_frac and mag > 1e-9:
                sc = max_frac / mag
                nx *= sc
                ny *= sc
            dx, dy = nx * g_r, ny * g_r
            g_tot = hud.acc_g if math.isfinite(hud.acc_g) else math.hypot(hud.acc_fwd_g, hud.acc_right_g)
            if g_tot >= 2.5:
                dot_col = QColor("#ff5c5c")
            elif g_tot >= 1.5:
                dot_col = QColor("#f59e0b")
            else:
                dot_col = QColor("#22d3ee")
            dot_pt = QPointF(gx + dx, gy + dy)
            if math.hypot(dx, dy) > 2.0:
                p.setPen(QPen(QColor("#000000"), 3.2))
                p.drawLine(center, dot_pt)
                p.setPen(QPen(dot_col, 1.8))
                p.drawLine(center, dot_pt)
            p.setPen(QPen(QColor("#000000"), 1.5))
            p.setBrush(QBrush(dot_col))
            p.drawEllipse(dot_pt, dot_r, dot_r)
        else:
            p.setPen(QPen(QColor("#000000"), 1.2))
            p.setBrush(QBrush(QColor(170, 185, 200, 190)))
            p.drawEllipse(center, dot_r * 0.85, dot_r * 0.85)
        p.restore()

        # Compact numeric G label centered below the circle
        gf = QFont(mono)
        gf.setPointSizeF(max(8.0, min(10.0, h * 0.024)))
        gf.setBold(True)
        g_txt = f"{hud.acc_g:.2f} G" if math.isfinite(hud.acc_g) else "--- G"
        p.setFont(gf)
        tw = p.fontMetrics().horizontalAdvance(g_txt)
        _draw_outlined_text(p, gx - 0.5 * tw, gy + g_r + gf.pointSizeF() + 4.0, g_txt, gf)

    def _paint_detection(self, p: QPainter, r: QRectF, iw: int, ih: int) -> None:
        d = self._det
        if d is None:
            return
        bb = self.visible_bbox()
        f = QFont(theme.mono_font_family())
        f.setPointSizeF(8.5)
        f.setBold(True)
        p.setFont(f)
        if bb is not None:
            rect = bbox_to_widget(bb, iw, ih, r, d.get("width"), d.get("height"))
            if rect.width() < 16 or rect.height() < 16:
                c = rect.center()
                w, h = max(rect.width(), 16.0), max(rect.height(), 16.0)
                rect = QRectF(c.x() - w / 2, c.y() - h / 2, w, h)
            p.setPen(QPen(DET_COLOR, 2))
            p.setBrush(Qt.NoBrush)
            p.drawRect(rect)
            lab = "drone" + (f" {d['conf']:.2f}" if d.get("conf") is not None else "") + \
                  (f" #{d['track_id']}" if d.get("track_id") is not None else "")
            br = p.fontMetrics().boundingRect(lab)
            lb = QRectF(rect.left(), max(r.top(), rect.top() - br.height() - 6), br.width() + 10, br.height() + 4)
            p.fillRect(lb, QColor(0, 0, 0, 165))
            p.setPen(DET_COLOR)
            p.drawText(lb, Qt.AlignCenter, lab)
        fps = self.det_fps()
        txt = f"detector: {d.get('state', '?')}" + (f"   {fps:.1f} Hz" if math.isfinite(fps) else "") + \
              (f"   {d['pipeline_ms']:.0f} ms" if d.get("pipeline_ms") is not None else "")
        br = p.fontMetrics().boundingRect(txt)
        box = QRectF(r.left() + 6, r.bottom() - br.height() - 10, br.width() + 12, br.height() + 6)
        p.fillRect(box, QColor(0, 0, 0, 165))
        p.setPen(DET_COLOR if bb is not None else QColor("#ffffff"))
        p.drawText(box, Qt.AlignCenter, txt)
