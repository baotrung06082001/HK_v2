"""gui/theme.py -- unified dark tactical theme for the Drone Chase C2 console.

Only Qt + matplotlib (no extra packages). Every widget takes its colours from here; change a token once to restyle the app.
Fonts: the first installed family of FONT_FAMILIES (Noto Sans -> Noto Sans CJK KR -> Ubuntu -> DejaVu Sans).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

# ===================================================================================================== tokens
ACCENT = "#2f81f7"            # primary action (Let's go, links, active accent)
ACCENT_DARK = "#1f6feb"
SUCCESS = "#2ea043"
WARNING = "#d29922"
DANGER = "#e53935"
BG = "#080b10"                # deep obsidian window background
SURFACE = "#0e131a"           # dark panels, toolbars, tables
SURFACE_ALT = "#141b24"       # alternating rows, raised strips
BORDER = "#2a3544"            # crisp dark steel border
TEXT = "#e6edf3"              # high-contrast light text
MUTED = "#8b98a8"             # secondary labels
DISABLED_TEXT = "#536070"
SELECTION_BG = "#1f3a5f"

# Tactical radar / NTDS palette
RADAR_BG = "#000000"
RADAR_RING = "#323d4a"
RADAR_SPOKE = "#232c36"
RADAR_TEXT = "#9aa6b2"
RADAR_PROTECTED = "#e53935"
NTDS_HOSTILE = "#ff3b30"
NTDS_UNKNOWN = "#facc15"
NTDS_FRIENDLY = "#38bdf8"
NTDS_KSISR = "#39e58c"
NTDS_NEUTRAL = "#4ade80"
NTDS_OWNSHIP = "#e6edf3"

FONT_FAMILIES = ["Noto Sans", "Noto Sans CJK KR", "Ubuntu", "DejaVu Sans", "Liberation Sans", "Sans Serif"]
MONO_FAMILIES = ["Noto Sans Mono", "DejaVu Sans Mono", "Liberation Mono", "Monospace"]
FONT_PT = 9.0
# Spin boxes / combo boxes are NOT in the stylesheet on purpose: any QSS on them switches Qt to styled drawing and the
# Fusion up/down arrows break. They follow the dark Fusion palette instead.


@dataclass(frozen=True)
class MissionState:
    key: str
    label: str
    color: str            # chip / timeline segment
    text: str = "#ffffff"


# Mission states shown by the status chip and the phase timeline (gui/mission_bar.py).
STATES: Dict[str, MissionState] = {
    "tracking": MissionState("tracking", "TRACKING", "#3c4756"),
    "flying": MissionState("flying", "FLYING", ACCENT),
    "arrived": MissionState("arrived", "ARRIVED", SUCCESS),
    "hover": MissionState("hover", "HOVER", WARNING, "#0b0f14"),
    "accomplished": MissionState("accomplished", "MISSION ACCOMPLISHED", "#1f883d", "#ffffff"),
}


# ===================================================================================================== fonts
def _first_installed(families: List[str]) -> Optional[str]:
    from PySide6.QtGui import QFontDatabase
    have = set(QFontDatabase.families())
    return next((f for f in families if f in have), None)


def ui_font_family() -> str:
    return _first_installed(FONT_FAMILIES) or "Sans Serif"


def mono_font_family() -> str:
    return _first_installed(MONO_FAMILIES) or "Monospace"


# ===================================================================================================== stylesheet
def stylesheet() -> str:
    mono = mono_font_family()
    return f"""
QMainWindow, QDialog {{ background: {BG}; color: {TEXT}; }}
QWidget {{ color: {TEXT}; }}
QToolTip {{ background: #161e29; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}

QMenuBar {{ background: {SURFACE}; color: {TEXT}; border-bottom: 1px solid {BORDER}; }}
QMenuBar::item {{ padding: 4px 8px; background: transparent; }}
QMenuBar::item:selected {{ background: {SELECTION_BG}; color: #ffffff; }}
QMenu {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER}; }}
QMenu::item:selected {{ background: {SELECTION_BG}; color: #ffffff; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 3px 6px; }}

QToolBar {{ background: {SURFACE}; border: none; border-bottom: 1px solid {BORDER}; spacing: 4px; padding: 2px 6px; }}
QToolBar::separator {{ width: 1px; background: {BORDER}; margin: 4px 4px; }}
QToolBar QToolButton {{ color: {TEXT}; background: transparent; border: 1px solid transparent; border-radius: 4px; padding: 3px 7px; }}
QToolBar QToolButton:hover {{ background: {SURFACE_ALT}; border-color: {BORDER}; }}
QToolBar QToolButton:checked {{ background: {SELECTION_BG}; border-color: {ACCENT}; color: #ffffff; }}
QToolBar QToolButton:disabled {{ color: {DISABLED_TEXT}; }}

QDockWidget {{ titlebar-close-icon: none; background: {SURFACE}; color: {TEXT}; }}
QDockWidget::title {{ background: {SURFACE_ALT}; color: {TEXT}; padding: 5px 8px; border-bottom: 1px solid {BORDER}; font-weight: 600; }}

QTabWidget::pane {{ border: 1px solid {BORDER}; border-radius: 4px; background: {SURFACE}; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 4px 9px; border: 1px solid transparent;
               border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }}
QTabBar::tab:selected {{ background: {SURFACE}; color: {ACCENT}; border-color: {BORDER}; border-bottom-color: {SURFACE};
                        font-weight: 600; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; background: {SURFACE_ALT}; }}

QGroupBox {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 5px; margin-top: 14px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; font-weight: 600; }}

QPushButton {{ background: {SURFACE_ALT}; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 4px; padding: 4px 10px; }}
QPushButton:hover {{ border-color: {ACCENT}; background: #1a2535; }}
QPushButton:pressed {{ background: {SELECTION_BG}; }}
QPushButton:checked {{ background: {SELECTION_BG}; border-color: {ACCENT}; color: #ffffff; }}
QPushButton:disabled {{ color: {DISABLED_TEXT}; background: {SURFACE}; border-color: #1c2430; }}

QLineEdit, QPlainTextEdit, QTextEdit {{ background: #0a0f16; color: {TEXT}; border: 1px solid {BORDER}; border-radius: 4px;
    padding: 2px 5px; selection-background-color: {SELECTION_BG}; selection-color: #ffffff; }}
QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {SURFACE}; color: {TEXT}; selection-background-color: {SELECTION_BG};
    selection-color: #ffffff; border: 1px solid {BORDER}; }}

QTableView, QTableWidget {{ background: #000000; color: {TEXT}; alternate-background-color: #090d13; gridline-color: #1c2430;
    border: 1px solid {BORDER}; selection-background-color: #e6edf3; selection-color: #000000; }}
QTableView, QTableWidget, QHeaderView {{ font-family: "{mono}"; }}
QHeaderView::section {{ background: #0b1017; color: {MUTED}; border: none; border-right: 1px solid #1c2430;
    border-bottom: 1px solid {BORDER}; padding: 3px 4px; font-weight: 600; }}

QSlider::groove:horizontal {{ height: 4px; background: #263140; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {NTDS_KSISR}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: #e6edf3; border: 2px solid {NTDS_KSISR}; width: 12px; height: 12px; margin: -6px 0;
    border-radius: 8px; }}
QSlider::handle:horizontal:disabled {{ background: #4c5664; border-color: #3a4452; }}

QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; color: {MUTED}; }}
QStatusBar QLabel {{ color: {MUTED}; }}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}
QScrollBar:vertical {{ background: #080b10; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #303c4d; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #475870; }}
QScrollBar:horizontal {{ background: #080b10; height: 8px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: #303c4d; border-radius: 4px; min-width: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
"""


def button_style(bg: str, disabled_bg: str, size_px: int = 14) -> str:
    """Filled call-to-action button (Let's go / Resume)."""
    return (f"QPushButton{{font-weight:700; font-size:{size_px}px; color:white; background:{bg}; border:none; border-radius:5px}}"
            f"QPushButton:hover{{background:{bg}; border:1px solid rgba(255,255,255,0.35)}}"
            f"QPushButton:disabled{{background:{disabled_bg}; color:#8b98a8}}")


# ===================================================================================================== apply
def apply(app) -> None:
    """Theme the QApplication once (idempotent): Fusion style, dark palette, font, stylesheet, matplotlib rc."""
    if app is None or app.property("drone_chase_theme"):
        return
    from PySide6.QtGui import QColor, QFont, QPalette
    app.setStyle("Fusion")
    pal = QPalette()
    for role, col in ((QPalette.Window, BG), (QPalette.Base, "#0a0f16"), (QPalette.AlternateBase, SURFACE_ALT),
                      (QPalette.Text, TEXT), (QPalette.WindowText, TEXT), (QPalette.Button, SURFACE_ALT),
                      (QPalette.ButtonText, TEXT), (QPalette.Highlight, SELECTION_BG), (QPalette.HighlightedText, "#ffffff"),
                      (QPalette.ToolTipBase, "#161e29"), (QPalette.ToolTipText, TEXT), (QPalette.Link, ACCENT),
                      (QPalette.Mid, BORDER), (QPalette.Dark, "#05070a"), (QPalette.Light, "#243040")):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(DISABLED_TEXT))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(DISABLED_TEXT))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(DISABLED_TEXT))
    app.setPalette(pal)
    f = QFont(ui_font_family())
    f.setPointSizeF(FONT_PT)
    app.setFont(f)
    app.setStyleSheet(stylesheet())
    apply_matplotlib()
    app.setProperty("drone_chase_theme", True)


def apply_matplotlib() -> None:
    """Dark tactical palette for matplotlib plots (3D view)."""
    import matplotlib as mpl
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in FONT_FAMILIES if f in names] + ["DejaVu Sans"]
    mono = [f for f in MONO_FAMILIES if f in names] + ["DejaVu Sans Mono"]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fam, "font.monospace": mono, "font.size": 9,
        "text.color": TEXT, "axes.edgecolor": BORDER, "axes.labelcolor": MUTED, "xtick.color": MUTED,
        "ytick.color": MUTED, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "grid.color": "#263140", "legend.edgecolor": BORDER, "legend.facecolor": SURFACE,
        "figure.facecolor": BG, "axes.facecolor": "#05080d"})
