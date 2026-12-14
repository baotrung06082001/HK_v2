from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from . import theme

RED, BLUE, MUTED = theme.DANGER, theme.ACCENT, theme.MUTED


class _Box(QFrame):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet(f"_Box, QFrame{{background:{theme.SURFACE}; border:1px solid {theme.BORDER}; border-radius:6px}}")
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 2, 8, 2)
        v.setSpacing(0)
        self.title = QLabel(title)
        self.title.setStyleSheet(f"border:none; color:{MUTED}; font-size:10px; font-weight:600")
        self.value = QLabel("—")
        self.value.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.sub = QLabel("")
        self.sub.setStyleSheet(f"border:none; color:{MUTED}; font-size:10px")
        v.addWidget(self.title)
        v.addWidget(self.value)
        v.addWidget(self.sub)
        self.set("—", RED, "")

    def set(self, text: str, color: str, sub: str) -> None:
        self.value.setStyleSheet(f"border:none; color:{color}; font-size:19px; font-weight:700;"
                                 f" font-family:'{theme.mono_font_family()}'")
        self.value.setText(text)
        self.sub.setText(sub)


class MissionDashboard(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(4, 1, 4, 1)
        h.setSpacing(4)
        self.box_time = _Box("FLIGHT TIME")
        self.box_dist = _Box("TARGET TO BASE (2D)")
        self.box_speed = _Box("TARGET SPEED")
        self.box_arrive = _Box("TIME TO FOLLOW")
        for b in (self.box_time, self.box_arrive, self.box_dist, self.box_speed):
            h.addWidget(b, 1)

    @staticmethod
    def fmt_time(t: float) -> str:
        if not math.isfinite(t):
            return "--:--.-"
        m, sec = divmod(max(t, 0.0), 60.0)
        return f"{int(m):02d}:{sec:04.1f}"

    def update_values(self, d: dict) -> None:
        self.box_time.set(self.fmt_time(d["flight_s"]), RED, "waiting for Let's go" if not d["flying"] else "drone airborne")
        self._set_arrival(d)
        color = BLUE if d["flying"] else RED
        src = ("TRUE position (drone no longer receives BS data)" if d["source"] == "truth"
               else "latest BS measurement")
        if d["flying"] and not math.isfinite(d["dist_m"]):
            src = "no ground truth for this source"
        dist = d["dist_m"]
        self.box_dist.set("—" if not math.isfinite(dist) else (f"{dist:,.1f} m" if dist < 10_000 else f"{dist / 1000:,.2f} km"),
                          color, src + f" · Base = {d.get('base_name', 'ENU origin')}")
        sp = d["speed_mps"]
        self.box_speed.set("—" if not math.isfinite(sp) else f"{sp:5.1f} m/s", color,
                           ("" if not math.isfinite(sp) else f"{3.6 * sp:.0f} km/h · ") + src)

    def _set_arrival(self, d: dict) -> None:
        """Primary value: time/distance to predicted target follow point; subtitle: true target status."""
        if not d["flying"]:
            self.box_arrive.set("--:--.-", RED, "starts at Let's go")
            return
        ta, tt = d.get("t_arrive_pred", math.nan), d.get("t_arrive_true", math.nan)
        dp, dt_ = d.get("d_follow_pred", math.nan), d.get("d_follow_true", math.nan)
        if math.isfinite(ta):
            big = self.fmt_time(ta)
        else:
            big = "…" if not math.isfinite(dp) else f"{dp:,.0f} m"
        if math.isfinite(tt):
            sub = f"true target: reached at {self.fmt_time(tt)}"
        elif math.isfinite(dt_):
            sub = f"true target: not reached ({dt_:,.0f} m away)"
        else:
            sub = "true target: no ground truth"
        pre = "predicted target: reached · " if math.isfinite(ta) else "predicted target: distance to go · "
        self.box_arrive.set(big, RED, pre + sub)
