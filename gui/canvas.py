"""gui/canvas.py — Qt wrapper around matplotlib canvases, navigation toolbar, HUD panel, and 3D view."""
from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT   # noqa: E402
from matplotlib.figure import Figure                                                    # noqa: E402
from PySide6.QtCore import Qt, Signal                                                   # noqa: E402
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget  # noqa: E402

from . import theme                                                                     # noqa: E402
from .radar_widget import RadarCanvas                                                   # noqa: E402
from .render import MapRenderer, ViewOptions                                            # noqa: E402
from .render3d import Map3DRenderer                                                     # noqa: E402
from .snapshot import FrameSnapshot                                                     # noqa: E402


class MapToolbar(NavigationToolbar2QT):
    """Matplotlib zoom/pan toolbar; user interactions switch view mode to manual, Home returns to auto-fit."""

    viewChangedByUser = Signal()
    homePressed = Signal()

    def release_zoom(self, event):
        super().release_zoom(event)
        self.viewChangedByUser.emit()

    def release_pan(self, event):
        super().release_pan(event)
        self.viewChangedByUser.emit()

    def home(self, *args):
        self.homePressed.emit()


class HudPanel(QFrame):
    """Fixed-height monospace HUD strip below the 2D/3D canvas (up to ROWS lines per column, COLS columns)."""

    ROWS, COLS = 5, 3

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("MapHud")
        self.setStyleSheet(f"#MapHud{{background:{theme.SURFACE}; border-top:1px solid {theme.BORDER}}}"
                           f"#MapHud QLabel{{color:{theme.TEXT}; font-family:'{theme.mono_font_family()}'; font-size:11px}}")
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 4, 8, 4)
        h.setSpacing(24)
        self.cols = [QLabel("") for _ in range(self.COLS)]
        for lb in self.cols:
            lb.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lb.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            h.addWidget(lb, 1)
        self.left, self.right = self.cols[0], self.cols[1]
        line_h = self.left.fontMetrics().lineSpacing()
        self.setFixedHeight(self.ROWS * line_h + 10)
        self._text = ""

    def set_lines(self, lines) -> None:
        text = "\n".join(lines)
        if text == self._text:
            return
        self._text = text
        n = len(lines)
        per = max(-(-n // 2), 1) if n <= 2 * self.ROWS else self.ROWS          # 2 balanced columns; overflow into 3rd column
        for i, lb in enumerate(self.cols):
            chunk = lines[i * per:(i + 1) * per]
            lb.setText("\n".join(chunk))
            lb.setVisible(bool(chunk) or i < 2)

    def text(self) -> str:
        return self._text


class LegacyMapCanvas(QWidget):
    viewModeChanged = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.fig = Figure(figsize=(7, 6), dpi=100, facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.renderer = MapRenderer(self.fig)
        self.toolbar = MapToolbar(self.canvas, self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self._build_hud())
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.toolbar.viewChangedByUser.connect(lambda: self._to_manual())
        self.toolbar.homePressed.connect(lambda: self.set_view_mode("fit"))

    def _build_hud(self) -> QWidget:
        self.hud = HudPanel()
        self.hud_left, self.hud_right = self.hud.left, self.hud.right
        return self.hud

    def _update_hud(self) -> None:
        self.hud.set_lines(self.renderer.hud_lines)

    # ---- MainWindow API
    def show_snapshot(self, snap: FrameSnapshot) -> None:
        self.renderer.update(snap)
        self._update_hud()

    def set_options(self, opts: ViewOptions) -> None:
        self.renderer.set_options(opts)

    def set_view_mode(self, mode: str) -> None:
        o = self.renderer.opts
        o.view_mode = mode
        self.renderer.request_full()
        self.viewModeChanged.emit(mode)
        if self.renderer._snap is not None:
            self.renderer.update(self.renderer._snap)

    def set_geo_from_frame(self, frame) -> None:
        """Compute local deg/m scales (kx, ky) from core.geo via 1 km East/North offsets."""
        o = frame.origin
        lat1, lon1, _ = frame.enu_to_geodetic([1000.0, 0.0, 0.0])
        lat2, lon2, _ = frame.enu_to_geodetic([0.0, 1000.0, 0.0])
        self.renderer.set_geo(o.lat_deg, o.lon_deg, (float(lat2) - o.lat_deg) / 1000.0, (float(lon1) - o.lon_deg) / 1000.0)

    def save_png(self, path: str) -> None:
        self.fig.savefig(path, dpi=160)

    # ---- events
    def _to_manual(self) -> None:
        self.renderer.set_view_manual()
        self.viewModeChanged.emit("manual")

    def _on_scroll(self, ev) -> None:
        if ev.inaxes is not self.renderer.ax or ev.xdata is None:
            return
        self._to_manual()
        self.renderer.zoom_about(ev.xdata, ev.ydata, 0.8 if ev.button == "up" else 1.25)
        self.canvas.draw_idle()


MapCanvas = RadarCanvas


class View3DCanvas(QWidget):
    """3D view tab: mplot3d + camera angle presets + button to return to 2D RADAR view."""

    MIN_INTERVAL_S = 1.0 / 12.0
    modeRadarRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.fig = Figure(figsize=(7, 6), dpi=100, facecolor=theme.BG)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.renderer = Map3DRenderer(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 3, 6, 3)
        bar.setSpacing(6)
        b_rad = QPushButton("RADAR")
        b_rad.setFixedHeight(22)
        b_rad.setToolTip("Return to 2D tactical RADAR display")
        b_rad.clicked.connect(self.modeRadarRequested.emit)
        bar.addWidget(b_rad)
        b_3d = QPushButton("3D")
        b_3d.setCheckable(True)
        b_3d.setChecked(True)
        b_3d.setFixedHeight(22)
        bar.addWidget(b_3d)
        for text, elev, azim in (("Iso", 24, -58), ("Top", 90, -90), ("Side (E–U)", 0, -90), ("Side (N–U)", 0, 0)):
            b = QPushButton(text)
            b.setFixedHeight(22)
            b.clicked.connect(lambda _=False, e=elev, a=azim: self.renderer.set_camera(e, a))
            bar.addWidget(b)
        b = QPushButton("Re-fit")
        b.setFixedHeight(22)
        b.setToolTip("Re-fit the box to the current scene")
        b.clicked.connect(self.refit)
        bar.addWidget(b)
        bar.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(bar)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        self.hud = HudPanel()
        lay.addWidget(self.hud)
        self._last_t = 0.0

    def show_snapshot(self, snap: FrameSnapshot, force: bool = False) -> None:
        import time
        now = time.perf_counter()
        if not force and now - self._last_t < self.MIN_INTERVAL_S:
            return
        self._last_t = now
        self.renderer.update(snap)
        self.hud.set_lines(self.renderer.hud_lines)

    def set_options(self, opts: ViewOptions) -> None:
        self.renderer.set_options(opts)

    def refit(self) -> None:
        if self.renderer._snap is not None:
            self.renderer.update(self.renderer._snap, force_view=True)
            self.hud.set_lines(self.renderer.hud_lines)

    def set_geo_from_frame(self, frame) -> None:
        o = frame.origin
        lat1, lon1, _ = frame.enu_to_geodetic([1000.0, 0.0, 0.0])
        lat2, lon2, _ = frame.enu_to_geodetic([0.0, 1000.0, 0.0])
        self.renderer.set_geo(o.lat_deg, o.lon_deg, (float(lat2) - o.lat_deg) / 1000.0,
                              (float(lon1) - o.lon_deg) / 1000.0, o.alt_m)

    def save_png(self, path: str) -> None:
        self.fig.savefig(path, dpi=160)
