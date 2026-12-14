from __future__ import annotations

import platform
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QSplashScreen, QVBoxLayout, QWidget

APP_NAME = "Drone Chase"
APP_TAGLINE = ""                           # optional one-line description; empty = not shown anywhere
APP_VERSION = "0.9"                        # bumped by hand; the git commit is appended automatically
LAB_NAME = "IIP&Net Lab, Chungbuk National University"
AUTHOR = "baotrung"
ACCENT = "#2a78d6"

ASSETS = Path(__file__).resolve().parent / "assets"
ROOT = Path(__file__).resolve().parents[1]


def asset(name: str) -> Path:
    return ASSETS / name


def icon(name: str, white: bool = False) -> QIcon:
    """SVG icon from gui/assets/icons (dark grey for toolbars, white for coloured buttons). Empty icon if missing."""
    p = ASSETS / "icons" / f"{name}{'_white' if white else ''}.svg"
    return QIcon(str(p)) if p.exists() else QIcon()


def app_icon() -> QIcon:
    p = asset("ion_mark.png")
    return QIcon(str(p)) if p.exists() else QIcon()


def logo(name: str, height: int) -> QPixmap:
    """Logo scaled to `height` px (smooth). Null pixmap if the file is missing — callers then just show nothing."""
    pm = QPixmap(str(asset(name)))
    return pm.scaledToHeight(height, Qt.SmoothTransformation) if not pm.isNull() else pm


@lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def version_string() -> str:
    return f"v{APP_VERSION} ({git_commit()})"


# ===================================================================================================== header bar
class HeaderBar(QFrame):
    """Thin banner above the dashboard: ion logo | name + tagline + version | lab logo. Always light (logos are made for it)."""

    HEIGHT = 58

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("HeaderBar")
        self.setFixedHeight(self.HEIGHT)
        self.setStyleSheet("#HeaderBar{background:#ffffff; border-bottom:2px solid %s}"
                           "#HeaderBar QLabel{background:transparent; color:#263238}" % ACCENT)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(14)
        self.left_logo = QLabel()
        self.left_logo.setPixmap(logo("ion_logo.png", self.HEIGHT - 12))
        lay.addWidget(self.left_logo)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.title = QLabel(APP_NAME)
        f = QFont()
        f.setPointSize(15)
        f.setBold(True)
        self.title.setFont(f)
        self.title.setStyleSheet(f"color:{ACCENT}")
        self.subtitle = QLabel(APP_TAGLINE)              # version shown only in Help > About
        self.subtitle.setVisible(bool(APP_TAGLINE))
        self.subtitle.setStyleSheet("color:#546e7a")
        text.addWidget(self.title)
        text.addWidget(self.subtitle)
        lay.addLayout(text, 1)
        self.right_logo = QLabel()
        self.right_logo.setPixmap(logo("lab_logo.png", self.HEIGHT - 10))
        self.right_logo.setToolTip(LAB_NAME)
        lay.addWidget(self.right_logo)


# ===================================================================================================== splash
def make_splash() -> QSplashScreen:
    """Splash with both logos, the name and a status line (`splash.showMessage(...)` while loading)."""
    w, h = 620, 300
    pm = QPixmap(w, h)
    pm.fill(QColor("#ffffff"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.SmoothPixmapTransform)
    p.setRenderHint(QPainter.Antialiasing)
    p.fillRect(0, 0, w, 6, QColor(ACCENT))
    ion = logo("ion_logo.png", 96)
    lab = logo("lab_logo.png", 80)
    if not ion.isNull():
        p.drawPixmap(36, 40, ion)
    if not lab.isNull():
        p.drawPixmap(w - 36 - lab.width(), 48, lab)
    p.setPen(QColor(ACCENT))
    f = QFont()
    f.setPointSize(24)
    f.setBold(True)
    p.setFont(f)
    p.drawText(0, 160, w, 44, Qt.AlignHCenter | Qt.AlignVCenter, APP_NAME)
    p.setPen(QColor("#546e7a"))
    f2 = QFont()
    f2.setPointSize(10)
    p.setFont(f2)
    lines = [t for t in (APP_TAGLINE, LAB_NAME) if t]
    for i, t in enumerate(lines):
        p.drawText(0, 210 + 22 * i, w, 22, Qt.AlignHCenter, t)
    p.end()
    sp = QSplashScreen(pm)
    sp.setWindowIcon(app_icon())
    return sp


def splash_message(sp: Optional[QSplashScreen], msg: str) -> None:
    if sp is not None:
        sp.showMessage(msg, Qt.AlignBottom | Qt.AlignHCenter, QColor("#37474f"))


# ===================================================================================================== About
def about_text(solver: str = "") -> str:
    import numpy
    import PySide6
    try:
        import cvxpy
        cvx = cvxpy.__version__
    except ImportError:                                  # pragma: no cover
        cvx = "not installed (stub planner)"
    rows = [("Version", version_string()), ("Author", AUTHOR), ("Lab", LAB_NAME),
            ("Planner solver", solver or "—"), ("Python", platform.python_version()), ("Qt / PySide6", PySide6.__version__),
            ("NumPy", numpy.__version__), ("CVXPY", cvx), ("Platform", f"{platform.system()} {platform.machine()}")]
    table = "".join(f"<tr><td style='color:#546e7a; padding-right:14px'>{k}</td><td>{v}</td></tr>" for k, v in rows)
    tag = f"<p style='margin-top:0'>{APP_TAGLINE}</p>" if APP_TAGLINE else ""
    return (f"<h2 style='color:{ACCENT}; margin-bottom:2px'>{APP_NAME}</h2>{tag}"
            f"<table>{table}</table>"
            "<p style='color:#546e7a'>Pipeline: base-station (BS) measurements → EKF (CV / CA / CTRV) → 60 s prediction with uncertainty → "
            "SOCP minimum-time approach + follow planner → ArduPilot GUIDED setpoints.</p>")


class AboutDialog(QDialog):
    def __init__(self, parent: Optional[QWidget] = None, solver: str = "") -> None:
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME}")
        self.setWindowIcon(app_icon())
        lay = QVBoxLayout(self)
        logos = QHBoxLayout()
        for name, hgt in (("ion_logo.png", 80), ("lab_logo.png", 66)):
            lb = QLabel()
            lb.setPixmap(logo(name, hgt))
            logos.addWidget(lb, 0, Qt.AlignVCenter)
        logos.insertStretch(1, 1)
        box = QFrame()
        box.setStyleSheet("QFrame{background:#ffffff; border-radius:6px}")
        box.setLayout(logos)
        lay.addWidget(box)
        self.text = QLabel(about_text(solver))
        self.text.setTextFormat(Qt.RichText)
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.text)
        bb = QDialogButtonBox(QDialogButtonBox.Ok)
        bb.accepted.connect(self.accept)
        lay.addWidget(bb)
        self.setMinimumWidth(560)
