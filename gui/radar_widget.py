"""gui/radar_widget.py -- GPU-accelerated tactical PPI radar display (QOpenGLWidget + QPainter).

Renders military NTDS symbology, 0-350 deg azimuth ring, concentric range rings, 300 m dashed-red
protected-zone circle, optional GPU phosphor sweep, optional satellite/terrain chart underlay,
optional engineering detail overlays (60 s prediction, uncertainty ellipses, planned path, ISAC
measurements, LOS), and corner tactical controls matching the C2 console layout.
"""
from __future__ import annotations

import math
import os
import time
from datetime import datetime, timezone
from typing import List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QConicalGradient, QFont, QPainter, QPainterPath, QPen,
                           QPolygonF, QSurfaceFormat)
from PySide6.QtWidgets import (QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider,
                               QVBoxLayout, QWidget)

try:
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
except Exception:  # pragma: no cover
    QOpenGLWidget = None

from . import theme
from .radar_chart import RadarChartImage, load_radar_chart
from .radar_tracks import (PROTECTED_ZONE_RADIUS_M, RadarTrack, extract_tactical_state,
                           format_latlon_dm)
from .render import ELLIPSE_SECONDS, K_LEVEL, ViewOptions
from .snapshot import (FrameSnapshot, MISSION_CONFIRM_DELAY_S, drone_speed_line, mission_lines,
                       plan_visible)

RANGE_MIN_M = 100.0
RANGE_MAX_M = 5000.0
RANGE_DEFAULT_M = 1500.0
ZOOM_SLIDER_STEPS = 1000


def _use_opengl_widget() -> bool:
    """Default to lightweight raster QWidget so the radar never contends for GPU queues with Gazebo Ogre2 + YOLO CUDA.

    Set DRONE_CHASE_USE_GL=1 to explicitly opt into QOpenGLWidget.
    """
    if QOpenGLWidget is None:
        return False
    if os.environ.get("DRONE_CHASE_USE_GL") != "1":
        return False
    if os.environ.get("DRONE_CHASE_NO_GL") == "1":
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
        return False
    return True


def _range_to_slider(range_m: float) -> int:
    """Logarithmic slider mapping: left = zoomed out (5000 m), right = zoomed in (100 m)."""
    r = float(np.clip(range_m, RANGE_MIN_M, RANGE_MAX_M))
    t = math.log(RANGE_MAX_M / r) / math.log(RANGE_MAX_M / RANGE_MIN_M)
    return int(round(np.clip(t, 0.0, 1.0) * ZOOM_SLIDER_STEPS))


def _slider_to_range(val: int) -> float:
    t = float(np.clip(val, 0, ZOOM_SLIDER_STEPS)) / ZOOM_SLIDER_STEPS
    return RANGE_MAX_M * ((RANGE_MIN_M / RANGE_MAX_M) ** t)


def _ellipse_points(mean_en: np.ndarray, cov_2x2: np.ndarray, k: float, n: int = 36) -> Optional[np.ndarray]:
    if not (np.all(np.isfinite(mean_en)) and np.all(np.isfinite(cov_2x2))):
        return None
    sym = 0.5 * (cov_2x2 + cov_2x2.T)
    vals, vecs = np.linalg.eigh(sym)
    vals = np.maximum(vals, 0.0)
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    circ = np.vstack([np.cos(th), np.sin(th)])
    pts = mean_en[:, None] + (vecs @ (np.sqrt(vals)[:, None] * (k * circ)))
    return pts.T  # (n, 2)


class RadarState:
    """Renderer state compatible with legacy MapRenderer attributes used by MainWindow and tests."""

    def __init__(self) -> None:
        self.opts = ViewOptions()
        self._geo: Optional[Tuple[float, float, float, float]] = None   # lat0, lon0, deg/m N, deg/m E
        self._snap: Optional[FrameSnapshot] = None
        self.tracks: List[RadarTrack] = []
        self.hud_lines: List[str] = []
        self.last_draw_ms: float = 0.0

        # Radar display state
        self.range_m: float = RANGE_DEFAULT_M
        self.center_enu: np.ndarray = np.zeros(2, dtype=float)          # world center [E, N]
        self.center_mode: str = "BASE"                                  # "BASE" | "TRK" | "FREE"
        self.up_mode: str = "N"                                         # "N" (North-Up, Course 000 deg)
        self.course_deg: float = 0.0                                    # map rotation clockwise [deg]
        self.show_labels: bool = True
        self.show_vectors: bool = True
        self.show_trails: bool = False
        self.show_grid: bool = False
        self.show_chart: bool = False
        self.show_detail: bool = False
        self.show_sweep: bool = False
        self.sweep_deg: float = 0.0
        self._selected_track_id: Optional[str] = "0001"
        self._user_selected_track: bool = False
        self.protected_radius_m: float = PROTECTED_ZONE_RADIUS_M
        self.chart: Optional[RadarChartImage] = None
        self.terrain_spec: str = ""
        self._chart_loaded_for: Optional[str] = None
        self._auto_ranged: bool = False

    def set_geo(self, lat0: float, lon0: float, ky: float, kx: float) -> None:
        self._geo = (float(lat0), float(lon0), float(ky), float(kx))

    def set_options(self, opts: ViewOptions) -> None:
        self.opts = opts

    def set_view_manual(self) -> None:
        self.opts.view_mode = "manual"
        self.center_mode = "FREE"

    def request_full(self) -> None:
        pass

    @property
    def selected_track_id(self) -> Optional[str]:
        return self._selected_track_id

    @selected_track_id.setter
    def selected_track_id(self, val: Optional[str]) -> None:
        self._selected_track_id = val

    def reset_view(self) -> None:
        self.opts.view_mode = "fit"
        self.center_mode = "BASE"
        self.center_enu[:] = 0.0
        self.range_m = RANGE_DEFAULT_M
        self._auto_ranged = False
        self._user_selected_track = False
        self._selected_track_id = "0001"

    def zoom_about(self, x_enu: float, y_enu: float, factor: float) -> None:
        new_r = float(np.clip(self.range_m * factor, RANGE_MIN_M, RANGE_MAX_M))
        if abs(new_r - self.range_m) < 1e-6:
            return
        scale = new_r / self.range_m
        if self.center_mode == "FREE":
            self.center_enu[0] = x_enu + (self.center_enu[0] - x_enu) * scale
            self.center_enu[1] = y_enu + (self.center_enu[1] - y_enu) * scale
        self.range_m = new_r

    def update(self, snap: FrameSnapshot) -> None:
        self._snap = snap
        self.tracks, _ = extract_tactical_state(snap)
        # Keep selection valid if track exists; prefer primary target '0001' until user picks another track
        ids = {t.track_id for t in self.tracks}
        if not self._user_selected_track and "0001" in ids:
            self._selected_track_id = "0001"
        elif self._selected_track_id not in ids:
            self._selected_track_id = "0001" if "0001" in ids else (self.tracks[0].track_id if self.tracks else None)
        # Update center according to center_mode
        base = np.asarray(snap.base_enu, float)[:2] if snap.base_enu is not None else np.zeros(2)
        if self.center_mode == "BASE":
            self.center_enu = base.copy()
        elif self.center_mode == "TRK":
            tgt = next((t for t in self.tracks if t.track_id == self.selected_track_id), None)
            if tgt is None:
                tgt = next((t for t in self.tracks if t.is_target), None)
            if tgt is not None:
                self.center_enu = tgt.pos_enu[:2].copy()
        # One-time auto-fit range on initial data load so the target is visible inside the PPI
        if not self._auto_ranged and self.opts.view_mode == "fit" and self.tracks:
            max_d = max((float(np.hypot(*(t.pos_enu[:2] - self.center_enu))) for t in self.tracks), default=0.0)
            if max_d > 50.0:
                self.range_m = float(np.clip(max_d * 1.35, 350.0, RANGE_MAX_M))
                self._auto_ranged = True
        # Maintain legacy hud_lines for status inspection & compatibility
        lines = list(mission_lines(snap))
        ds = drone_speed_line(snap)
        if ds:
            lines.append(ds)
        self.hud_lines = lines


class RadarPainter:
    """Stateless-host QPainter renderer for the tactical NTDS PPI display."""

    def __init__(self, state: RadarState) -> None:
        self.s = state
        self._last_screen_tracks: List[Tuple[str, QPointF]] = []

    def geometry(self, w: int, h: int) -> Tuple[QPointF, float]:
        """Return (center_px, radius_px) of the outer azimuth circle inside widget bounds."""
        pad_top = 34.0
        pad_bot = 36.0
        pad_side = 38.0
        avail_w = max(w - 2.0 * pad_side, 80.0)
        avail_h = max(h - pad_top - pad_bot, 80.0)
        radius = 0.5 * min(avail_w, avail_h)
        cx = 0.5 * w
        cy = pad_top + 0.5 * avail_h
        return QPointF(cx, cy), radius

    def world_to_screen(self, e_m: float, n_m: float, cx: float, cy: float, px_per_m: float) -> QPointF:
        dx = e_m - self.s.center_enu[0]
        dy = n_m - self.s.center_enu[1]
        if abs(self.s.course_deg) > 1e-6:
            rad = math.radians(self.s.course_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            dx, dy = dx * ca - dy * sa, dx * sa + dy * ca
        return QPointF(cx + dx * px_per_m, cy - dy * px_per_m)

    def screen_to_world(self, sx: float, sy: float, w: int, h: int) -> Tuple[float, float]:
        center, radius = self.geometry(w, h)
        px_per_m = radius / max(self.s.range_m, 1e-3)
        dx = (sx - center.x()) / px_per_m
        dy = -(sy - center.y()) / px_per_m
        if abs(self.s.course_deg) > 1e-6:
            rad = math.radians(-self.s.course_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            dx, dy = dx * ca - dy * sa, dx * sa + dy * ca
        return float(self.s.center_enu[0] + dx), float(self.s.center_enu[1] + dy)

    def hit_test_track(self, pos: QPointF, max_dist_px: float = 22.0) -> Optional[str]:
        best_id, best_d = None, max_dist_px
        for tid, pt in self._last_screen_tracks:
            d = math.hypot(pos.x() - pt.x(), pos.y() - pt.y())
            if d < best_d:
                best_d, best_id = d, tid
        return best_id

    def paint(self, p: QPainter, w: int, h: int) -> None:
        t0 = time.perf_counter()
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)

        p.fillRect(0, 0, w, h, QColor(theme.RADAR_BG))
        center, radius = self.geometry(w, h)
        cx, cy = center.x(), center.y()
        px_per_m = radius / max(self.s.range_m, 1e-3)

        # Clip region inside the radar PPI disk for map/grid/sweep/details
        clip_path = QPainterPath()
        clip_path.addEllipse(center, radius, radius)

        p.save()
        p.setClipPath(clip_path)
        if self.s.show_chart and self.s.chart is not None:
            self._draw_chart(p, cx, cy, radius, px_per_m)
        if self.s.show_grid:
            self._draw_grid(p, cx, cy, radius, px_per_m)
        if self.s.show_sweep:
            self._draw_sweep(p, cx, cy, radius)
        self._draw_rings_and_spokes(p, cx, cy, radius, px_per_m)
        self._draw_protected_zone(p, cx, cy, px_per_m)
        if self.s.show_detail and self.s._snap is not None:
            self._draw_details(p, self.s._snap, cx, cy, px_per_m)
        if self.s.show_trails:
            self._draw_trails(p, cx, cy, px_per_m)
        self._draw_base_symbol(p, cx, cy, px_per_m)
        p.restore()

        # Compass azimuth ring + ticks + degree labels (unclipped so numbers sit outside ring)
        self._draw_azimuth_ring(p, cx, cy, radius)

        # NTDS track symbols (drawn above rings so they remain crisp even near edge)
        self._last_screen_tracks = []
        p.save()
        p.setClipPath(clip_path)
        for trk in self.s.tracks:
            pt = self.world_to_screen(float(trk.pos_enu[0]), float(trk.pos_enu[1]), cx, cy, px_per_m)
            self._last_screen_tracks.append((trk.track_id, pt))
            self._draw_ntds_track(p, trk, pt)
        p.restore()

        # Post-impact confirmation pill or MISSION ACCOMPLISHED tactical banner
        if self.s._snap is not None:
            self._draw_mission_banner(p, cx, cy, radius, self.s._snap)

        self.s.last_draw_ms = 1e3 * (time.perf_counter() - t0)

    # ------------------------------------------------------------------ layers
    def _draw_chart(self, p: QPainter, cx: float, cy: float, radius: float, px_per_m: float) -> None:
        ch = self.s.chart
        if ch is None or ch.image.isNull():
            return
        hm = ch.half_m
        ce = float(self.s.center_enu[0])
        cn = float(self.s.center_enu[1])
        p.save()
        p.translate(cx, cy)
        if abs(self.s.course_deg) > 1e-6:
            p.rotate(-self.s.course_deg)
        # Draw overview pixmap as base (covers full extent and any missing tiles seamlessly without per-frame upload)
        x0 = (-hm - ce) * px_per_m
        y0 = -(hm - cn) * px_per_m
        side = 2.0 * hm * px_per_m
        ov_pix = ch.overview_pixmap()
        if ov_pix is not None:
            p.drawPixmap(QRectF(x0, y0, side, side), ov_pix, QRectF(ov_pix.rect()))
        else:
            p.drawImage(QRectF(x0, y0, side, side), ch.image)

        # When zoomed in beyond the overview resolution, overlay crisp full-resolution tiles for the visible disk
        if ch.meshes_dir is not None and ch.n_tiles > 0 and px_per_m > ch.overview_px_per_m * 1.15:
            vis_m = radius / max(px_per_m, 1e-6)
            tm = ch.tile_m
            i_min = max(0, int(math.floor((ce - vis_m + hm) / tm)))
            i_max = min(ch.n_tiles - 1, int(math.floor((ce + vis_m + hm) / tm)))
            j_min = max(0, int(math.floor((cn - vis_m + hm) / tm)))
            j_max = min(ch.n_tiles - 1, int(math.floor((cn + vis_m + hm) / tm)))
            tile_side = tm * px_per_m
            for i in range(i_min, i_max + 1):
                e0 = -hm + i * tm
                tx = (e0 - ce) * px_per_m
                for j in range(j_min, j_max + 1):
                    n1 = -hm + (j + 1) * tm
                    ty = -(n1 - cn) * px_per_m
                    tile_pix = ch.get_tile_pixmap(i, j)
                    if tile_pix is not None:
                        p.drawPixmap(QRectF(tx, ty, tile_side, tile_side), tile_pix, QRectF(tile_pix.rect()))
        p.restore()

    def _draw_grid(self, p: QPainter, cx: float, cy: float, radius: float, px_per_m: float) -> None:
        # Pick clean ENU grid spacing (50, 100, 200, 500, 1000 m)
        raw = self.s.range_m / 4.0
        step = 100.0
        for cand in (50.0, 100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0):
            if cand >= raw:
                step = cand
                break
        pen = QPen(QColor("#182430"), 1.0)
        p.setPen(pen)
        r_m = self.s.range_m * 1.45
        e_min = math.floor((self.s.center_enu[0] - r_m) / step) * step
        e_max = math.ceil((self.s.center_enu[0] + r_m) / step) * step
        n_min = math.floor((self.s.center_enu[1] - r_m) / step) * step
        n_max = math.ceil((self.s.center_enu[1] + r_m) / step) * step
        e = e_min
        while e <= e_max + 1e-6:
            a = self.world_to_screen(e, n_min, cx, cy, px_per_m)
            b = self.world_to_screen(e, n_max, cx, cy, px_per_m)
            p.drawLine(a, b)
            e += step
        n = n_min
        while n <= n_max + 1e-6:
            a = self.world_to_screen(e_min, n, cx, cy, px_per_m)
            b = self.world_to_screen(e_max, n, cx, cy, px_per_m)
            p.drawLine(a, b)
            n += step

    def _draw_sweep(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        # QConicalGradient angle is CCW from +X (3 o'clock). Radar bearing 0 deg is +Y (12 o'clock), CW.
        qt_angle = (90.0 - self.s.sweep_deg) % 360.0
        grad = QConicalGradient(QPointF(cx, cy), qt_angle)
        grad.setColorAt(0.0, QColor(57, 229, 140, 88))
        grad.setColorAt(0.04, QColor(45, 212, 130, 52))
        grad.setColorAt(0.16, QColor(30, 160, 100, 14))
        grad.setColorAt(0.24, QColor(20, 120, 80, 0))
        grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QPointF(cx, cy), radius, radius)
        # Bright leading scan beam
        rad = math.radians(self.s.sweep_deg)
        ex = cx + radius * math.sin(rad)
        ey = cy - radius * math.cos(rad)
        p.setPen(QPen(QColor(80, 255, 165, 210), 1.5))
        p.drawLine(QPointF(cx, cy), QPointF(ex, ey))

    def _draw_rings_and_spokes(self, p: QPainter, cx: float, cy: float, radius: float, px_per_m: float) -> None:
        # Radial spokes every 30 degrees
        spoke_pen = QPen(QColor(theme.RADAR_SPOKE), 1.0)
        p.setPen(spoke_pen)
        for deg in range(0, 360, 30):
            ang = math.radians(deg - self.s.course_deg)
            p.drawLine(QPointF(cx, cy), QPointF(cx + radius * math.sin(ang), cy - radius * math.cos(ang)))
        # Subtle cardinal crosshairs
        cross_pen = QPen(QColor("#2c3846"), 1.0)
        p.setPen(cross_pen)
        p.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
        p.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))

        # 5 concentric range rings
        ring_pen = QPen(QColor(theme.RADAR_RING), 1.0)
        p.setPen(ring_pen)
        p.setBrush(Qt.NoBrush)
        f = QFont(theme.mono_font_family())
        f.setPointSizeF(7.5)
        p.setFont(f)
        n_rings = 5
        for i in range(1, n_rings):
            rr = radius * (i / n_rings)
            p.setPen(ring_pen)
            p.drawEllipse(QPointF(cx, cy), rr, rr)
            # Small range label along North spoke (slight right offset)
            rm = self.s.range_m * (i / n_rings)
            lbl = f"{rm:.0f}m"
            p.setPen(QColor("#5d6b7a"))
            p.drawText(QPointF(cx + 4.0, cy - rr + 10.0), lbl)

    def _draw_protected_zone(self, p: QPainter, cx: float, cy: float, px_per_m: float) -> None:
        base = np.asarray(self.s._snap.base_enu, float)[:2] if (self.s._snap and self.s._snap.base_enu is not None) else np.zeros(2)
        bp = self.world_to_screen(float(base[0]), float(base[1]), cx, cy, px_per_m)
        r_px = self.s.protected_radius_m * px_per_m
        if r_px < 3.0:
            return
        pen = QPen(QColor(theme.RADAR_PROTECTED), 1.5, Qt.CustomDashLine)
        pen.setDashPattern([6.0, 5.0])
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(bp, r_px, r_px)
        if r_px >= 28.0:
            f = QFont(theme.mono_font_family())
            f.setPointSizeF(7.5)
            p.setFont(f)
            p.setPen(QColor(229, 57, 53, 215))
            # Place label at 45 deg NE of the red ring so it never overlaps North-spoke range ring labels
            ang = math.radians(45.0)
            p.drawText(QPointF(bp.x() + (r_px + 4.0) * math.sin(ang), bp.y() - (r_px + 4.0) * math.cos(ang)),
                       f"{self.s.protected_radius_m:.0f}m")

    def _draw_azimuth_ring(self, p: QPainter, cx: float, cy: float, radius: float) -> None:
        p.setPen(QPen(QColor("#435060"), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        f = QFont(theme.mono_font_family())
        f.setPointSizeF(8.0)
        p.setFont(f)
        fm = p.fontMetrics()

        minor_pen = QPen(QColor("#384350"), 1.0)
        med_pen = QPen(QColor("#556476"), 1.1)
        major_pen = QPen(QColor("#7d8d9e"), 1.3)
        lbl_col = QColor(theme.RADAR_TEXT)

        for deg in range(360):
            ang = math.radians(deg - self.s.course_deg)
            sa, ca = math.sin(ang), math.cos(ang)
            if deg % 10 == 0:
                tick = 8.0
                p.setPen(major_pen)
            elif deg % 5 == 0:
                tick = 5.0
                p.setPen(med_pen)
            else:
                tick = 2.8
                p.setPen(minor_pen)
            p.drawLine(QPointF(cx + (radius - tick) * sa, cy - (radius - tick) * ca),
                       QPointF(cx + radius * sa, cy - radius * ca))
            if deg % 10 == 0:
                txt = str(deg)
                tw = fm.horizontalAdvance(txt)
                th = fm.ascent()
                lr = radius + 14.0
                lx = cx + lr * sa - 0.5 * tw
                ly = cy - lr * ca + 0.35 * th
                p.setPen(lbl_col)
                p.drawText(QPointF(lx, ly), txt)

    def _draw_base_symbol(self, p: QPainter, cx: float, cy: float, px_per_m: float) -> None:
        base = np.asarray(self.s._snap.base_enu, float)[:2] if (self.s._snap and self.s._snap.base_enu is not None) else np.zeros(2)
        bp = self.world_to_screen(float(base[0]), float(base[1]), cx, cy, px_per_m)
        r = 6.5
        p.setPen(QPen(QColor("#93c5fd"), 1.4))
        p.setBrush(QColor(15, 25, 40, 180))
        p.drawEllipse(bp, r, r)
        p.drawLine(QPointF(bp.x() - r - 2.5, bp.y()), QPointF(bp.x() + r + 2.5, bp.y()))
        p.drawLine(QPointF(bp.x(), bp.y() - r - 2.5), QPointF(bp.x(), bp.y() + r + 2.5))

    def _draw_trails(self, p: QPainter, cx: float, cy: float, px_per_m: float) -> None:
        for trk in self.s.tracks:
            arr = trk.trail_enu
            if arr is None or len(arr) < 2:
                continue
            col = self._track_color(trk)
            c = QColor(col)
            c.setAlpha(130)
            pen = QPen(c, 1.4, Qt.DotLine if trk.is_ksisr else Qt.SolidLine)
            p.setPen(pen)
            # Decimate long trails for speed
            step = max(len(arr) // 350, 1)
            pts = arr[::step]
            poly = QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in pts
                              if np.all(np.isfinite(q[:2]))])
            if len(poly) >= 2:
                p.drawPolyline(poly)

    def _draw_details(self, p: QPainter, snap: FrameSnapshot, cx: float, cy: float, px_per_m: float) -> None:
        """Engineering overlays (hidden by default; shown when 'SHOW DETAIL' is active)."""
        opts = self.s.opts
        # ---- Uncertainty band & ellipses
        if opts.show_unc and snap.pred is not None and snap.pred.cov_pv_en is not None and len(snap.pred) > 0:
            k = K_LEVEL.get(opts.unc_level, 1.0)
            t_rel = snap.pred.t_s - snap.pred.t_ref_s
            mask = t_rel <= opts.unc_horizon_s + 1e-9
            means = snap.pred.p_enu[mask, :2]
            covs = snap.pred.cov_pv_en[mask, :2, :2]
            # Soft orange translucent uncertainty envelope
            band_col = QColor("#ff9f1c")
            band_col.setAlpha(34)
            p.setPen(Qt.NoPen)
            p.setBrush(band_col)
            step = max(len(means) // 25, 1)
            for idx in range(0, len(means), step):
                ep = _ellipse_points(means[idx], covs[idx], k, n=28)
                if ep is not None:
                    poly = QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in ep])
                    p.drawPolygon(poly)
            # Crisp ellipses at key horizon seconds
            ell_pen = QPen(QColor(255, 159, 28, 200), 1.1)
            p.setBrush(Qt.NoBrush)
            f = QFont(theme.mono_font_family())
            f.setPointSizeF(7.5)
            p.setFont(f)
            horizons = sorted({h for h in ELLIPSE_SECONDS if h <= opts.unc_horizon_s + 1e-9} | {opts.unc_horizon_s})
            for h_s in horizons:
                j = int(np.argmin(np.abs(t_rel - h_s)))
                if abs(t_rel[j] - h_s) > 1.5:
                    continue
                ep = _ellipse_points(snap.pred.p_enu[j, :2], snap.pred.cov_pv_en[j, :2, :2], k, n=36)
                if ep is not None:
                    poly = QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in ep])
                    p.setPen(ell_pen)
                    p.drawPolygon(poly)
                    top_pt = min(poly, key=lambda pt: pt.y())
                    p.setPen(QColor("#ffb84d"))
                    p.drawText(QPointF(top_pt.x() + 3.0, top_pt.y() - 2.0), f"+{h_s:.0f}s")

        # ---- Accepted & gated ISAC measurements
        if opts.show_meas and snap.meas_xy.size:
            pts = snap.meas_xy[::max(len(snap.meas_xy) // 400, 1)]
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(148, 163, 184, 145))
            for q in pts:
                if np.all(np.isfinite(q[:2])):
                    pt = self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m)
                    p.drawEllipse(pt, 2.0, 2.0)
        if opts.show_gated and snap.gated_xy.size:
            p.setPen(QPen(QColor("#f43f5e"), 1.3))
            for q in snap.gated_xy[-200:]:
                if np.all(np.isfinite(q[:2])):
                    pt = self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m)
                    p.drawLine(QPointF(pt.x() - 3, pt.y() - 3), QPointF(pt.x() + 3, pt.y() + 3))
                    p.drawLine(QPointF(pt.x() - 3, pt.y() + 3), QPointF(pt.x() + 3, pt.y() - 3))

        # ---- Ground-truth future & error segments (compare mode)
        if opts.show_compare and snap.truth_future is not None and len(snap.truth_future) > 1:
            p.setPen(QPen(QColor(255, 59, 48, 120), 1.4))
            poly = QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in snap.truth_future])
            p.drawPolyline(poly)
        if opts.show_compare and snap.err_pairs is not None and len(snap.err_pairs):
            p.setPen(QPen(QColor(230, 237, 243, 180), 1.0, Qt.DotLine))
            for pair in snap.err_pairs:
                if np.all(np.isfinite(pair[:, :2])):
                    a = self.world_to_screen(float(pair[0, 0]), float(pair[0, 1]), cx, cy, px_per_m)
                    b = self.world_to_screen(float(pair[1, 0]), float(pair[1, 1]), cx, cy, px_per_m)
                    p.drawLine(a, b)

        # ---- 60s predicted trajectory
        if snap.pred is not None and len(snap.pred.p_enu) > 1:
            pen = QPen(QColor("#ff9f1c"), 1.8, Qt.DashLine)
            p.setPen(pen)
            pts_p = snap.pred.p_enu[:, :2]
            if snap.est_pos is not None:
                pts_p = np.vstack([snap.est_pos[:2], pts_p])
            poly = QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in pts_p])
            p.drawPolyline(poly)

        # ---- KSISR planned trajectory (approach / follow / extension)
        P_plan, ph = plan_visible(snap)
        if P_plan is not None and len(P_plan) > 1:
            app_pts = P_plan[ph == 0]
            fol_pts = P_plan[ph != 0]
            if len(app_pts) > 1:
                p.setPen(QPen(QColor("#38bdf8"), 2.2))
                p.drawPolyline(QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in app_pts]))
            if len(fol_pts) > 1:
                p.setPen(QPen(QColor("#2f81f7"), 1.8))
                p.drawPolyline(QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in fol_pts]))
        if snap.plan_ext is not None and len(snap.plan_ext) > 1:
            p.setPen(QPen(QColor("#60a5fa"), 1.4, Qt.DashLine))
            p.drawPolyline(QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in snap.plan_ext]))

        # ---- Drone flown path
        if opts.show_drone_hist and len(snap.drone_path) > 1:
            p.setPen(QPen(QColor(57, 229, 140, 150), 1.4))
            pts = snap.drone_path[::max(len(snap.drone_path) // 350, 1)]
            p.drawPolyline(QPolygonF([self.world_to_screen(float(q[0]), float(q[1]), cx, cy, px_per_m) for q in pts]))

        # ---- Line of sight (KSISR -> target)
        if opts.show_los and snap.drone_pos is not None:
            tgt = snap.est_pos if snap.est_pos is not None else snap.truth_now
            if tgt is not None and np.all(np.isfinite(tgt[:2])):
                p.setPen(QPen(QColor(148, 163, 184, 150), 1.0, Qt.DotLine))
                a = self.world_to_screen(float(snap.drone_pos[0]), float(snap.drone_pos[1]), cx, cy, px_per_m)
                b = self.world_to_screen(float(tgt[0]), float(tgt[1]), cx, cy, px_per_m)
                p.drawLine(a, b)

    def _track_color(self, trk: RadarTrack) -> QColor:
        if trk.is_ksisr:
            return QColor(theme.NTDS_KSISR)
        if trk.affiliation == "HOSTILE":
            return QColor(theme.NTDS_HOSTILE)
        if trk.affiliation == "FRIENDLY":
            return QColor(theme.NTDS_FRIENDLY)
        return QColor(theme.NTDS_UNKNOWN)

    def _draw_ntds_track(self, p: QPainter, trk: RadarTrack, pt: QPointF) -> None:
        """Draw NTDS-standard military tactical track symbol + velocity leader + selection box + label."""
        col = self._track_color(trk)
        pen = QPen(col, 1.8)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.MiterJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        x, y = pt.x(), pt.y()
        s = 8.0  # symbol half-size [px]

        # ---- Velocity / course leader vector
        if self.s.show_vectors and math.isfinite(trk.course_deg):
            sp_kmh = trk.speed_kmh if math.isfinite(trk.speed_kmh) else 0.0
            if sp_kmh > 1.0:
                vlen = float(np.clip(12.0 + 0.16 * sp_kmh, 14.0, 38.0))
                ang = math.radians(trk.course_deg - self.s.course_deg)
                vx = x + vlen * math.sin(ang)
                vy = y - vlen * math.cos(ang)
                p.setPen(QPen(col, 1.3))
                p.drawLine(QPointF(x, y), QPointF(vx, vy))

        # ---- NTDS frame geometry
        p.setPen(pen)
        if trk.category == "AIR":
            if trk.affiliation == "HOSTILE":
                # Hostile Air: inverted chevron / open-bottom diamond peak
                path = QPainterPath()
                path.moveTo(x - s, y + 0.35 * s)
                path.lineTo(x, y - s)
                path.lineTo(x + s, y + 0.35 * s)
                p.drawPath(path)
            elif trk.affiliation == "FRIENDLY":
                # Friendly Air (KSISR): open-bottom semicircle arch
                rect = QRectF(x - s, y - s, 2.0 * s, 2.0 * s)
                p.drawArc(rect, 0, 180 * 16)
                # Subtle side ticks
                p.drawLine(QPointF(x - s, y), QPointF(x - s, y + 3.0))
                p.drawLine(QPointF(x + s, y), QPointF(x + s, y + 3.0))
            else:
                # Unknown Air: open-bottom square bracket
                path = QPainterPath()
                path.moveTo(x - s, y + 0.35 * s)
                path.lineTo(x - s, y - 0.85 * s)
                path.lineTo(x + s, y - 0.85 * s)
                path.lineTo(x + s, y + 0.35 * s)
                p.drawPath(path)
        else:
            # Surface (SRF)
            if trk.affiliation == "HOSTILE":
                # Hostile Surface: diamond
                poly = QPolygonF([QPointF(x, y - s), QPointF(x + s, y), QPointF(x, y + s), QPointF(x - s, y)])
                p.drawPolygon(poly)
            elif trk.affiliation == "FRIENDLY":
                p.drawEllipse(pt, s, s)
            else:
                # Unknown Surface: square
                p.drawRect(QRectF(x - s, y - s, 2.0 * s, 2.0 * s))

        # Center tactical pip dot
        p.setPen(Qt.NoPen)
        p.setBrush(col)
        p.drawEllipse(pt, 1.8, 1.8)

        # ---- Selection reticle (white square around selected track)
        if self.s.selected_track_id == trk.track_id:
            bs = s + 5.5
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("#ffffff"), 1.6))
            p.drawRect(QRectF(x - bs, y - bs, 2.0 * bs, 2.0 * bs))

        # ---- Track label
        if self.s.show_labels:
            f = QFont(theme.mono_font_family())
            f.setPointSizeF(8.5)
            f.setBold(True)
            p.setFont(f)
            p.setPen(col)
            p.drawText(QPointF(x + s + 6.0, y + 4.0), trk.label)

    def _draw_mission_banner(self, p: QPainter, cx: float, cy: float, radius: float, snap: FrameSnapshot) -> None:
        """Draw tactical post-impact confirmation pill or prominent MISSION ACCOMPLISHED overlay on the PPI."""
        mono = theme.mono_font_family()
        if snap.mission_accomplished:
            box_w = min(max(radius * 1.15, 290.0), 420.0)
            box_h = 74.0
            box = QRectF(cx - 0.5 * box_w, cy - 0.5 * box_h, box_w, box_h)
            p.save()
            p.setBrush(QColor(6, 24, 15, 232))
            p.setPen(QPen(QColor("#39e58c"), 2.2))
            p.drawRoundedRect(box, 4.0, 4.0)
            inner = box.adjusted(4.0, 4.0, -4.0, -4.0)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(57, 229, 140, 95), 1.0))
            p.drawRoundedRect(inner, 2.0, 2.0)

            tf = QFont(mono)
            tf.setPointSizeF(15.0)
            tf.setBold(True)
            p.setFont(tf)
            p.setPen(QColor("#39e58c"))
            p.drawText(QRectF(box.left() + 8, box.top() + 10, box.width() - 16, 30),
                       Qt.AlignCenter, "MISSION ACCOMPLISHED")

            sf = QFont(mono)
            sf.setPointSizeF(9.0)
            sf.setBold(True)
            p.setFont(sf)
            p.setPen(QColor("#e6edf3"))
            p.drawText(QRectF(box.left() + 8, box.top() + 42, box.width() - 16, 22),
                       Qt.AlignCenter, "TARGET 0001 NEUTRALIZED — RADAR CLEAR")
            p.restore()
            return

        if snap.target_impacted:
            if math.isfinite(snap.t_target_lost_s):
                rem = max(0.0, MISSION_CONFIRM_DELAY_S - (snap.t_now_s - snap.t_target_lost_s))
                msg = f"TARGET LOST ON RADAR  ·  CONFIRMING  {rem:0.1f} s"
                accent = QColor("#39e58c")
            else:
                msg = "IMPACT CONFIRMED  ·  TRACKING FALLING TARGET"
                accent = QColor("#facc15")
            p.save()
            f = QFont(mono)
            f.setPointSizeF(9.5)
            f.setBold(True)
            p.setFont(f)
            tw = p.fontMetrics().horizontalAdvance(msg)
            box_w = tw + 26.0
            box_h = 26.0
            box = QRectF(cx - 0.5 * box_w, cy - radius * 0.72, box_w, box_h)
            p.setBrush(QColor(8, 14, 20, 220))
            p.setPen(QPen(accent, 1.4))
            p.drawRoundedRect(box, 3.0, 3.0)
            p.setPen(accent)
            p.drawText(box, Qt.AlignCenter, msg)
            p.restore()


def _make_viewport_class():
    base = QOpenGLWidget if _use_opengl_widget() else QWidget

    class _RadarViewport(base):
        trackClicked = Signal(str)
        rangeChangedByWheel = Signal(float)
        centerChangedByDrag = Signal(str)

        def __init__(self, state: RadarState, painter: RadarPainter, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self._state = state
            self._painter = painter
            self._dragging = False
            self._drag_start = QPointF()
            self._drag_center0 = np.zeros(2)
            self._drag_moved = False
            self.setMouseTracking(True)
            self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            if base is QOpenGLWidget:
                fmt = QSurfaceFormat()
                fmt.setSwapInterval(0)
                self.setFormat(fmt)

        def paintGL(self) -> None:  # called when base is QOpenGLWidget
            p = QPainter(self)
            self._painter.paint(p, self.width(), self.height())
            p.end()

        def paintEvent(self, ev) -> None:
            if base is QOpenGLWidget:
                super().paintEvent(ev)
                return
            p = QPainter(self)
            self._painter.paint(p, self.width(), self.height())
            p.end()

        def grab_image(self):
            if base is QOpenGLWidget:
                return self.grabFramebuffer()
            return self.grab().toImage()

        def wheelEvent(self, ev) -> None:
            dy = ev.angleDelta().y()
            if dy == 0:
                return
            factor = 0.85 if dy > 0 else 1.18
            pos = ev.position()
            wx, wy = self._painter.screen_to_world(pos.x(), pos.y(), self.width(), self.height())
            self._state.zoom_about(wx, wy, factor)
            self.rangeChangedByWheel.emit(self._state.range_m)
            self.update()
            ev.accept()

        def mousePressEvent(self, ev) -> None:
            if ev.button() == Qt.LeftButton:
                self._dragging = True
                self._drag_moved = False
                self._drag_start = ev.position()
                self._drag_center0 = self._state.center_enu.copy()
                ev.accept()
                return
            super().mousePressEvent(ev)

        def mouseMoveEvent(self, ev) -> None:
            if self._dragging:
                delta = ev.position() - self._drag_start
                if not self._drag_moved and math.hypot(delta.x(), delta.y()) > 4.0:
                    self._drag_moved = True
                    if self._state.center_mode != "FREE":
                        self._state.set_view_manual()
                        self.centerChangedByDrag.emit("FREE")
                if self._drag_moved:
                    _, radius = self._painter.geometry(self.width(), self.height())
                    px_per_m = radius / max(self._state.range_m, 1e-3)
                    dx_m = -delta.x() / px_per_m
                    dy_m = delta.y() / px_per_m
                    if abs(self._state.course_deg) > 1e-6:
                        rad = math.radians(-self._state.course_deg)
                        ca, sa = math.cos(rad), math.sin(rad)
                        dx_m, dy_m = dx_m * ca - dy_m * sa, dx_m * sa + dy_m * ca
                    self._state.center_enu = self._drag_center0 + np.array([dx_m, dy_m])
                    self.update()
                ev.accept()
                return
            super().mouseMoveEvent(ev)

        def mouseReleaseEvent(self, ev) -> None:
            if ev.button() == Qt.LeftButton and self._dragging:
                self._dragging = False
                if not self._drag_moved:
                    tid = self._painter.hit_test_track(ev.position())
                    if tid is not None:
                        self._state._user_selected_track = True
                        self._state.selected_track_id = tid
                        self.trackClicked.emit(tid)
                        self.update()
                ev.accept()
                return
            super().mouseReleaseEvent(ev)

        def mouseDoubleClickEvent(self, ev) -> None:
            if ev.button() == Qt.LeftButton:
                self._state.center_mode = "BASE"
                self._state.center_enu[:] = 0.0
                self.centerChangedByDrag.emit("BASE")
                self.update()
                ev.accept()
                return
            super().mouseDoubleClickEvent(ev)

    return _RadarViewport


_OVERLAY_BTN_QSS = (
    "QPushButton{background:rgba(10,15,22,215); color:#e6edf3; border:1px solid #526173; "
    "border-radius:1px; padding:2px 8px; font-family:'%s'; font-size:10px; font-weight:600}"
    "QPushButton:hover{border-color:#93c5fd; background:rgba(25,38,56,230)}"
    "QPushButton:checked{background:rgba(24,42,66,235); color:#ffffff; border:1.5px solid #e6edf3}"
)

_TOGGLE_BTN_QSS = (
    "QPushButton{background:#0b1017; color:#9aa6b2; border:1px solid #4c5a6a; border-radius:1px; "
    "padding:1px 6px; font-family:'%s'; font-size:10px; font-weight:600; min-width:38px}"
    "QPushButton:hover{border-color:#93c5fd; color:#ffffff}"
    "QPushButton:checked{background:#122436; color:#e6edf3; border-color:#7dd3fc}"
)


class RadarCanvas(QWidget):
    """Full tactical Radar PPI container with GPU viewport + overlaid HUD info, mode toggles, and zoom slider."""

    viewModeChanged = Signal(str)
    mode3DRequested = Signal()
    tablesToggled = Signal(bool)
    trackSelected = Signal(str)
    chartMissing = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 420)
        self.setStyleSheet("background:#000000;")

        self.renderer = RadarState()
        self._painter = RadarPainter(self.renderer)
        vp_cls = _make_viewport_class()
        self.viewport = vp_cls(self.renderer, self._painter, self)

        # Single-cell grid layout lets overlays float cleanly in all 4 corners on top of the GPU viewport
        root = QGridLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self.viewport, 0, 0)

        self._build_overlays(root)

        self.viewport.trackClicked.connect(self._on_track_clicked)
        self.viewport.rangeChangedByWheel.connect(self._on_wheel_range)
        self.viewport.centerChangedByDrag.connect(self._on_drag_center)

        # 30 Hz animation timer used ONLY while phosphor sweep is enabled
        self._sweep_timer = QTimer(self)
        self._sweep_timer.setInterval(33)
        self._sweep_timer.timeout.connect(self._advance_sweep)

        # 1 Hz UTC clock refresh
        self._utc_timer = QTimer(self)
        self._utc_timer.setInterval(1000)
        self._utc_timer.timeout.connect(self._update_top_left_info)
        self._utc_timer.start()
        self._update_top_left_info()

    # ------------------------------------------------------------------ overlays
    def _build_overlays(self, grid: QGridLayout) -> None:
        mono = theme.mono_font_family()
        btn_qss = _OVERLAY_BTN_QSS % mono
        tog_qss = _TOGGLE_BTN_QSS % mono

        # ---- Top-left: Position / UTC / Course + RADAR / SHOW DETAIL / 3D buttons
        tl = QWidget(self)
        tl.setAttribute(Qt.WA_TranslucentBackground)
        tl.setStyleSheet("background:transparent;")
        tlv = QVBoxLayout(tl)
        tlv.setContentsMargins(8, 6, 4, 4)
        tlv.setSpacing(2)

        self.lbl_info = QLabel()
        self.lbl_info.setStyleSheet(
            f"color:#e6edf3; font-family:'{mono}'; font-size:10.5px; background:rgba(0,0,0,150); padding:2px 4px;"
        )
        tlv.addWidget(self.lbl_info)
        tlv.addSpacing(4)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(4)
        self.btn_radar = QPushButton("RADAR")
        self.btn_radar.setCheckable(True)
        self.btn_radar.setChecked(True)
        self.btn_radar.setStyleSheet(btn_qss)
        self.btn_radar.setFixedHeight(22)
        self.btn_detail = QPushButton("SHOW DETAIL")
        self.btn_detail.setCheckable(True)
        self.btn_detail.setChecked(False)
        self.btn_detail.setStyleSheet(btn_qss)
        self.btn_detail.setFixedHeight(22)
        self.btn_detail.setToolTip("Show/hide engineering overlays (60 s prediction, uncertainty ellipses, planned path, BS measurements, LOS)")
        self.btn_detail.toggled.connect(self._toggle_detail)
        row1.addWidget(self.btn_radar)
        row1.addWidget(self.btn_detail)
        row1.addStretch(1)
        tlv.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(4)
        self.btn_3d = QPushButton("3D")
        self.btn_3d.setCheckable(True)
        self.btn_3d.setChecked(False)
        self.btn_3d.setStyleSheet(btn_qss)
        self.btn_3d.setFixedHeight(22)
        self.btn_3d.setMinimumWidth(52)
        self.btn_3d.clicked.connect(self._request_3d)
        row2.addWidget(self.btn_3d)
        row2.addStretch(1)
        tlv.addLayout(row2)
        grid.addWidget(tl, 0, 0, Qt.AlignTop | Qt.AlignLeft)

        # ---- Top-right: TABLES button
        tr = QWidget(self)
        tr.setAttribute(Qt.WA_TranslucentBackground)
        tr.setStyleSheet("background:transparent;")
        trh = QHBoxLayout(tr)
        trh.setContentsMargins(4, 6, 8, 4)
        trh.setSpacing(4)
        self.btn_tables = QPushButton("TABLES")
        self.btn_tables.setCheckable(True)
        self.btn_tables.setStyleSheet(btn_qss)
        self.btn_tables.setFixedHeight(26)
        self.btn_tables.setToolTip("Toggle between KSISR camera FOV and tables (Prediction 120 rows, Drone Plan, Measurement Log)")
        self.btn_tables.toggled.connect(self.tablesToggled.emit)
        trh.addWidget(self.btn_tables)
        grid.addWidget(tr, 0, 0, Qt.AlignTop | Qt.AlignRight)

        # ---- Bottom-left: Map zoom slider + range readout
        bl = QWidget(self)
        bl.setAttribute(Qt.WA_TranslucentBackground)
        bl.setStyleSheet("background:transparent;")
        blh = QHBoxLayout(bl)
        blh.setContentsMargins(10, 4, 4, 8)
        blh.setSpacing(6)
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(0, ZOOM_SLIDER_STEPS)
        self.zoom_slider.setValue(_range_to_slider(self.renderer.range_m))
        self.zoom_slider.setFixedWidth(185)
        self.zoom_slider.setToolTip("Adjust radar display range (100 m – 5000 m)")
        self.zoom_slider.setStyleSheet(
            "QSlider::groove:horizontal{height:5px; background:#d0d7de; border-radius:2px}"
            "QSlider::sub-page:horizontal{background:#39e58c; border-radius:2px}"
            "QSlider::handle:horizontal{background:#39e58c; border:2px solid #ffffff; width:12px; height:12px; margin:-5px 0; border-radius:7px}"
        )
        self.zoom_slider.valueChanged.connect(self._on_zoom_slider)
        self.lbl_range = QLabel(f"{self.renderer.range_m:.0f} m")
        self.lbl_range.setStyleSheet(
            f"color:#9aa6b2; font-family:'{mono}'; font-size:10px; background:rgba(0,0,0,170); padding:1px 4px;"
        )
        blh.addWidget(self.zoom_slider)
        blh.addWidget(self.lbl_range)
        grid.addWidget(bl, 0, 0, Qt.AlignBottom | Qt.AlignLeft)

        # ---- Bottom-right: Tactical toggle grid (Up, Center, Labels, Vectors, Trails, Grid, Chart, Sweep)
        br = QWidget(self)
        br.setAttribute(Qt.WA_TranslucentBackground)
        br.setStyleSheet("background:transparent;")
        brg = QGridLayout(br)
        brg.setContentsMargins(4, 4, 8, 8)
        brg.setHorizontalSpacing(6)
        brg.setVerticalSpacing(2)

        def _row(idx: int, name: str, text: str, checkable: bool = True, checked: bool = False) -> QPushButton:
            lb = QLabel(f"{name}:")
            lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            lb.setStyleSheet(f"color:#c9d1d9; font-family:'{mono}'; font-size:10px; background:rgba(0,0,0,160); padding:0 2px;")
            bt = QPushButton(text)
            bt.setCheckable(checkable)
            if checkable:
                bt.setChecked(checked)
            bt.setStyleSheet(tog_qss)
            bt.setFixedHeight(19)
            bt.setFixedWidth(48)
            brg.addWidget(lb, idx, 0)
            brg.addWidget(bt, idx, 1)
            return bt

        self.btn_up = _row(0, "Up", "N", checkable=False)
        self.btn_up.setToolTip("Map orientation: North-Up (000 deg)")
        self.btn_center = _row(1, "Center", "BASE", checkable=False)
        self.btn_center.setToolTip("Cycle radar center: BASE -> TRK (follow target) -> FREE (manual pan)")
        self.btn_center.clicked.connect(self._cycle_center)

        self.btn_labels = _row(2, "Labels", "On", True, True)
        self.btn_labels.toggled.connect(lambda on: self._set_toggle("show_labels", self.btn_labels, on))

        self.btn_vectors = _row(3, "Vectors", "On", True, True)
        self.btn_vectors.toggled.connect(lambda on: self._set_toggle("show_vectors", self.btn_vectors, on))

        self.btn_trails = _row(4, "Trails", "Off", True, False)
        self.btn_trails.toggled.connect(lambda on: self._set_toggle("show_trails", self.btn_trails, on))

        self.btn_grid = _row(5, "Grid", "Off", True, False)
        self.btn_grid.toggled.connect(lambda on: self._set_toggle("show_grid", self.btn_grid, on))

        self.btn_chart = _row(6, "Chart", "Off", True, False)
        self.btn_chart.setToolTip("Toggle satellite/terrain map underlay around BASE")
        self.btn_chart.toggled.connect(self._toggle_chart)

        self.btn_sweep = _row(7, "Sweep", "Off", True, False)
        self.btn_sweep.setToolTip("Toggle GPU phosphor radar sweep animation")
        self.btn_sweep.toggled.connect(self._toggle_sweep)

        grid.addWidget(br, 0, 0, Qt.AlignBottom | Qt.AlignRight)

    # ------------------------------------------------------------------ overlay handlers
    def _update_top_left_info(self) -> None:
        if self.renderer._geo is not None:
            pos_str = format_latlon_dm(self.renderer._geo[0], self.renderer._geo[1])
        else:
            pos_str = "---"
        utc_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        crs_str = f"{int(round(self.renderer.course_deg)) % 360:03d} \u00b0"
        self.lbl_info.setText(f"Position:  {pos_str}\nUTC:       {utc_str}\nCourse:    {crs_str}")

    def _toggle_detail(self, on: bool) -> None:
        self.renderer.show_detail = bool(on)
        self.viewport.update()

    def _request_3d(self) -> None:
        self.btn_3d.setChecked(False)
        self.btn_radar.setChecked(True)
        self.mode3DRequested.emit()

    def _set_toggle(self, attr: str, btn: QPushButton, on: bool) -> None:
        setattr(self.renderer, attr, bool(on))
        btn.setText("On" if on else "Off")
        self.viewport.update()

    def _origin_latlon(self) -> Optional[Tuple[float, float]]:
        if self.renderer._geo is None:
            return None
        return float(self.renderer._geo[0]), float(self.renderer._geo[1])

    def _chart_cache_key(self):
        o = self._origin_latlon()
        return (self.renderer.terrain_spec, (round(o[0], 5), round(o[1], 5)) if o is not None else None)

    def reload_chart(self, emit_missing: bool = False) -> bool:
        self.renderer.chart = load_radar_chart(self.renderer.terrain_spec, origin_latlon=self._origin_latlon())
        self.renderer._chart_loaded_for = self._chart_cache_key()
        self.viewport.update()
        if self.renderer.chart is None and emit_missing:
            self.chartMissing.emit(self.renderer.terrain_spec)
        return self.renderer.chart is not None

    def _toggle_chart(self, on: bool) -> None:
        self.renderer.show_chart = bool(on)
        self.btn_chart.setText("On" if on else "Off")
        if on and self.renderer._chart_loaded_for != self._chart_cache_key():
            self.reload_chart(emit_missing=True)
        else:
            self.viewport.update()

    def _toggle_sweep(self, on: bool) -> None:
        self.renderer.show_sweep = bool(on)
        self.btn_sweep.setText("On" if on else "Off")
        if on:
            self._sweep_timer.start()
        else:
            self._sweep_timer.stop()
        self.viewport.update()

    def _advance_sweep(self) -> None:
        self.renderer.sweep_deg = (self.renderer.sweep_deg + 3.0) % 360.0  # ~15 RPM at 30 Hz
        self.viewport.update()

    def _cycle_center(self) -> None:
        order = ("BASE", "TRK", "FREE")
        nxt = order[(order.index(self.renderer.center_mode) + 1) % len(order)]
        self.set_center_mode(nxt)

    def set_center_mode(self, mode: str) -> None:
        self.renderer.center_mode = mode
        self.btn_center.setText(mode)
        vmap = {"BASE": "fit", "TRK": "follow", "FREE": "manual"}
        vm = vmap.get(mode, "manual")
        self.renderer.opts.view_mode = vm
        if mode == "BASE":
            self.renderer.center_enu[:] = 0.0
        elif mode == "TRK" and self.renderer._snap is not None:
            self.renderer.update(self.renderer._snap)
        self.viewModeChanged.emit(vm)
        self.viewport.update()

    def _on_zoom_slider(self, val: int) -> None:
        self.renderer.range_m = _slider_to_range(val)
        self.renderer._auto_ranged = True
        self.lbl_range.setText(f"{self.renderer.range_m:.0f} m")
        self.viewport.update()

    def _on_wheel_range(self, range_m: float) -> None:
        self.renderer._auto_ranged = True
        self._sync_zoom_slider(range_m)

    def _sync_zoom_slider(self, range_m: float) -> None:
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(_range_to_slider(range_m))
        self.zoom_slider.blockSignals(False)
        self.lbl_range.setText(f"{range_m:.0f} m")

    def _on_drag_center(self, mode: str) -> None:
        self.btn_center.setText(mode)
        self.viewModeChanged.emit("manual" if mode == "FREE" else "fit")

    def _on_track_clicked(self, tid: str) -> None:
        self.trackSelected.emit(tid)

    # ------------------------------------------------------------------ public API (drop-in for MapCanvas)
    def show_snapshot(self, snap: FrameSnapshot) -> None:
        old_r = self.renderer.range_m
        self.renderer.update(snap)
        if abs(self.renderer.range_m - old_r) > 1.0:
            self._sync_zoom_slider(self.renderer.range_m)
        self.viewport.update()

    def set_options(self, opts: ViewOptions) -> None:
        self.renderer.set_options(opts)
        self.viewport.update()

    def set_view_mode(self, mode: str) -> None:
        cmap = {"fit": "BASE", "follow": "TRK", "manual": "FREE"}
        self.renderer.opts.view_mode = mode
        cm = cmap.get(mode, "BASE")
        self.renderer.center_mode = cm
        self.btn_center.setText(cm)
        if mode == "fit":
            self.renderer._auto_ranged = False
        self.viewModeChanged.emit(mode)
        if self.renderer._snap is not None:
            self.show_snapshot(self.renderer._snap)
        else:
            self.viewport.update()

    def set_geo_from_frame(self, frame) -> None:
        o = frame.origin
        lat1, lon1, _ = frame.enu_to_geodetic([1000.0, 0.0, 0.0])
        lat2, lon2, _ = frame.enu_to_geodetic([0.0, 1000.0, 0.0])
        self.renderer.set_geo(o.lat_deg, o.lon_deg, (float(lat2) - o.lat_deg) / 1000.0, (float(lon1) - o.lon_deg) / 1000.0)
        self._update_top_left_info()
        if self.renderer.show_chart and self.renderer._chart_loaded_for != self._chart_cache_key():
            self.reload_chart(emit_missing=False)

    def set_terrain_spec(self, spec: str, force: bool = False) -> None:
        self.renderer.terrain_spec = spec or ""
        if self.renderer.show_chart and (force or self.renderer._chart_loaded_for != self._chart_cache_key()):
            self.reload_chart(emit_missing=False)

    def select_track(self, track_id: Optional[str]) -> None:
        self.renderer._user_selected_track = track_id is not None
        self.renderer.selected_track_id = track_id
        if self.renderer.center_mode == "TRK" and self.renderer._snap is not None:
            self.renderer.update(self.renderer._snap)
        self.viewport.update()

    def set_tables_checked(self, on: bool) -> None:
        self.btn_tables.blockSignals(True)
        self.btn_tables.setChecked(bool(on))
        self.btn_tables.blockSignals(False)

    def save_png(self, path: str) -> None:
        self.grab().save(path, "PNG")
