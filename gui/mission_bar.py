"""gui/mission_bar.py — mission status chip (TRACKING / FLYING / ARRIVED / HOVER) + phase timeline over the run.

The timeline spans the whole simulation [t0, t1] (or [t0, now] for live sources); each past phase is a coloured segment,
the future is light grey, a dark cursor marks t_now and the phase boundaries are labelled with their time. Colours come
from gui/theme.STATES. Data: `snapshot.mission_state` / `snapshot.phase_segments` only (no computation here).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QWidget

from . import theme
from .snapshot import FrameSnapshot, mission_state, phase_segments


class StatusChip(QLabel):
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumWidth(150)
        self.setFixedHeight(26)
        self.state = ""
        self.set_state("tracking")

    def set_state(self, key: str, detail: str = "") -> None:
        st = theme.STATES[key]
        self.state = key
        self.setText(st.label + (f"  ·  {detail}" if detail else ""))
        self.setStyleSheet(f"QLabel{{background:{st.color}; color:{st.text}; border-radius:13px; padding:0 14px;"
                           f" font-weight:700; letter-spacing:1px}}")


class PhaseTimeline(QWidget):
    BAR_H = 10

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(30)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.t0, self.t1, self.now = 0.0, 1.0, 0.0
        self.segments: List[Tuple[float, float, str]] = []

    def set_data(self, t0: float, t1: Optional[float], now: float, segments: List[Tuple[float, float, str]]) -> None:
        self.t0, self.now = float(t0), float(now)
        self.t1 = float(t1) if t1 is not None and math.isfinite(t1) and t1 > t0 else max(now, t0 + 1.0)
        self.segments = list(segments)
        self.update()

    def x_of(self, t: float, x0: float, w: float) -> float:
        return x0 + w * min(max((t - self.t0) / max(self.t1 - self.t0, 1e-9), 0.0), 1.0)

    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        x0, w = 6.0, max(self.width() - 12.0, 10.0)
        y = 4.0
        r = self.BAR_H / 2
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1e2633"))
        p.drawRoundedRect(QRectF(x0, y, w, self.BAR_H), r, r)                      # future
        for a, b, k in self.segments:
            xa, xb = self.x_of(a, x0, w), self.x_of(b, x0, w)
            if xb - xa < 0.5:
                continue
            p.setBrush(QColor(theme.STATES[k].color))
            p.drawRoundedRect(QRectF(xa, y, xb - xa, self.BAR_H), r if xa <= x0 + 0.5 else 2, 2)
        xn = self.x_of(self.now, x0, w)                                             # cursor
        p.setPen(QPen(QColor(theme.TEXT), 2))
        p.drawLine(int(xn), int(y - 3), int(xn), int(y + self.BAR_H + 3))
        f = QFont(self.font())
        f.setPointSizeF(max(f.pointSizeF() - 1.5, 7.0))
        p.setFont(f)
        p.setPen(QColor(theme.MUTED))
        fm = p.fontMetrics()
        last_right = -1e9
        for a, _b, k in self.segments[1:]:                                          # boundary labels: "FLYING 8.0 s"
            xa = self.x_of(a, x0, w)
            txt = f"{theme.STATES[k].label.title()} {a - self.t0:.1f} s"
            tw = fm.horizontalAdvance(txt)
            left = min(max(xa - tw / 2, x0), x0 + w - tw)
            if left > last_right + 6:
                p.drawText(QRectF(left, y + self.BAR_H + 2, tw + 2, fm.height()), Qt.AlignLeft, txt)
                last_right = left + tw
        p.end()


class MissionBar(QFrame):
    """[chip]  [timeline ............................]  t = 22.0 s"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("MissionBar")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setStyleSheet(f"#MissionBar{{background:transparent; border:none}}")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 1, 6, 1)
        lay.setSpacing(10)
        self.chip = StatusChip()
        self.timeline = PhaseTimeline()
        self.clock = QLabel("")
        self.clock.setMinimumWidth(120)
        self.clock.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.clock.setStyleSheet(f"color:{theme.MUTED}; font-family:'{theme.mono_font_family()}'")
        lay.addWidget(self.chip)
        lay.addWidget(self.timeline, 1)
        lay.addWidget(self.clock)

    def update_from(self, s: FrameSnapshot) -> None:
        key = mission_state(s)
        if key == "accomplished":
            detail = ""
        elif key == "arrived":
            detail = "stopped" if s.arrived else "following"
        elif key == "flying":
            detail = f"+{s.t_now_s - s.t_go_s:.1f} s"
        elif key == "tracking":
            detail = "ready" if s.tracking else "waiting for data"
        else:
            detail = "prediction ended"
        self.chip.set_state(key, detail)
        self.timeline.set_data(s.t0_s, s.t1_s, s.t_now_s, phase_segments(s))
        end = "—" if s.t1_s is None else f"{s.t1_s - s.t0_s:.0f}"
        self.clock.setText(f"t = {s.t_now_s - s.t0_s:6.1f} / {end} s")
