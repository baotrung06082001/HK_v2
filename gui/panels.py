"""gui/panels.py — control panels (emit signals only; no simulation logic). MainWindow connects them to Session."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QGuiApplication, QIcon, QPixmap
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QFrame, QGroupBox, QHBoxLayout,
                               QButtonGroup, QLabel, QLineEdit, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSpinBox,
                               QToolButton, QVBoxLayout, QWidget)

from core.geo import GeoFrame
from core.io_schema import Measurement

from .params import APPROACH_MODES, G_APPROACH, MODEL_LABELS, PLANNER_SPECS, TRACKER_SPECS, ParamSpec
from .render import ViewOptions


def make_spin(spec: ParamSpec) -> QDoubleSpinBox:
    """Create a spin box in display units (= spec.scale * stored value); spec lo/hi are in display units."""
    sb = QDoubleSpinBox()
    sb.setDecimals(spec.dec)
    sb.setRange(spec.lo, spec.hi)
    sb.setSingleStep(spec.step)
    sb.setKeyboardTracking(False)                 # Emit only on Enter / focus-out, not every keystroke
    if spec.lo >= 0 and spec.hi / max(spec.step, 1e-9) > 200 and spec.dec >= 2:
        sb.setStepType(QAbstractSpinBox.AdaptiveDecimalStepType)
    if spec.tip:
        sb.setToolTip(spec.tip)
    return sb


def _scroll(w: QWidget) -> QScrollArea:
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setWidget(w)
    sa.setFrameShape(QScrollArea.NoFrame)
    return sa


class CollapsibleBox(QWidget):
    """Lightweight collapsible section with clickable arrow header to keep rarely used settings out of the way."""

    def __init__(self, title: str, expanded: bool = False, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.toggle = QToolButton()
        self.toggle.setText(title.replace("&", "&&"))
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle.setStyleSheet("QToolButton{border:none; font-weight:600; padding:2px 0px; text-align:left;}")
        lay.addWidget(self.toggle)
        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(8, 2, 0, 2)
        self.content_layout.setSpacing(4)
        self.content.setVisible(expanded)
        lay.addWidget(self.content)
        self.toggle.toggled.connect(self._on_toggled)

    def _on_toggled(self, checked: bool) -> None:
        self.toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.content.setVisible(checked)

    def add_widget(self, w: QWidget) -> None:
        self.content_layout.addWidget(w)

    def add_layout(self, layout) -> None:
        self.content_layout.addLayout(layout)


TARGET_PREVIEW_DIR = Path(__file__).resolve().parent / "assets" / "targets"
SCENARIO_PREVIEW_DIR = Path(__file__).resolve().parent / "assets" / "scenarios"


class TargetPreviewPopup(QFrame):
    """Non-activating floating preview card shown beside a dropdown on hover."""

    def __init__(self, parent=None, preview_dir: Path = TARGET_PREVIEW_DIR) -> None:
        super().__init__(parent, Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setStyleSheet("QFrame{background:#0b111b; border:1px solid #4e80b8; border-radius:4px;}")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        self.img_lbl = QLabel()
        self.img_lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.img_lbl)
        self._preview_dir = preview_dir
        self._cache: Dict[str, QPixmap] = {}
        self.current_key: Optional[str] = None

    def _pixmap(self, key: str) -> Optional[QPixmap]:
        if key not in self._cache:
            p = self._preview_dir / f"{key}.png"
            pm = QPixmap(str(p)) if p.exists() else QPixmap()
            self._cache[key] = pm
        pm = self._cache[key]
        return pm if not pm.isNull() else None

    def show_for(self, key: str, anchor: QRect) -> bool:
        pm = self._pixmap(key)
        if pm is None:
            self.hide()
            return False
        self.current_key = key
        self.img_lbl.setPixmap(pm)
        self.adjustSize()
        w, h = self.width(), self.height()
        scr = QGuiApplication.screenAt(anchor.center()) or QGuiApplication.primaryScreen()
        geo = scr.availableGeometry() if scr is not None else QRect(0, 0, 1920, 1080)
        x = anchor.right() + 8
        if x + w > geo.right():
            x = max(geo.left(), anchor.left() - w - 8)
        y = max(geo.top(), min(anchor.top(), geo.bottom() - h))
        self.move(QPoint(x, y))
        self.show()
        return True


class TargetPreviewCombo(QComboBox):
    """QComboBox showing high-contrast preview cards instantly on hover (dropdown items & closed box)."""

    def __init__(self, parent=None, preview_dir: Path = TARGET_PREVIEW_DIR) -> None:
        super().__init__(parent)
        self.setIconSize(QSize(28, 19))
        self._preview_dir = preview_dir
        self.preview_popup = TargetPreviewPopup(self, preview_dir=preview_dir)
        self._popup_open = False
        self.view().setMouseTracking(True)
        self.view().viewport().setMouseTracking(True)
        self.highlighted.connect(self._on_highlighted)
        self.view().entered.connect(self._on_index_entered)
        self.activated.connect(lambda _i: self.preview_popup.hide())

    def add_preview_item(self, key: str, label: Optional[str] = None) -> None:
        p = self._preview_dir / f"{key}.png"
        icon = QIcon(str(p)) if p.exists() else QIcon()
        self.addItem(icon, key if label is None else label, key)

    def add_target(self, key: str, label: str) -> None:
        self.add_preview_item(key, label)

    def _show_key(self, key: Optional[str], anchor: QRect) -> None:
        if not key:
            self.preview_popup.hide()
            return
        self.preview_popup.show_for(key, anchor)

    def _dropdown_anchor(self, row: int) -> QRect:
        v = self.view()
        popup = v.window()
        if popup is not None and popup.isVisible():
            g = popup.frameGeometry()
            idx = self.model().index(row, 0)
            row_rect = v.visualRect(idx)
            top_y = v.viewport().mapToGlobal(row_rect.topLeft()).y() if row_rect.isValid() else g.top()
            return QRect(g.left(), top_y, g.width(), max(row_rect.height(), 24))
        tl = self.mapToGlobal(QPoint(0, 0))
        return QRect(tl, self.size())

    def _on_highlighted(self, index: int) -> None:
        if not self._popup_open:
            return
        if index < 0:
            self.preview_popup.hide()
            return
        self._show_key(self.itemData(index) or self.itemText(index), self._dropdown_anchor(index))

    def _on_index_entered(self, model_index) -> None:
        if model_index.isValid():
            self._on_highlighted(model_index.row())

    def showPopup(self) -> None:
        self._popup_open = True
        super().showPopup()
        if self.currentIndex() >= 0:
            self._on_highlighted(self.currentIndex())

    def hidePopup(self) -> None:
        self._popup_open = False
        self.preview_popup.hide()
        super().hidePopup()

    def enterEvent(self, event) -> None:
        super().enterEvent(event)
        if not self._popup_open and self.isEnabled() and self.isVisible():
            tl = self.mapToGlobal(QPoint(0, 0))
            self._show_key(self.currentData() or self.currentText(), QRect(tl, self.size()))

    def leaveEvent(self, event) -> None:
        super().leaveEvent(event)
        if not self._popup_open:
            self.preview_popup.hide()

    def hideEvent(self, event) -> None:
        self.preview_popup.hide()
        super().hideEvent(event)


# ============================================================================ data sources
class SourcePanel(QWidget):
    scenarioRequested = Signal(str, int)          # scenario name, seed
    openMeas = Signal()
    openTruth = Signal()
    openDataset = Signal()
    manualRequested = Signal()
    udpRequested = Signal(str, int)
    pickLinkYaml = Signal()

    def __init__(self, scenarios: List[str], parent=None) -> None:
        super().__init__(parent)
        self.cmb = TargetPreviewCombo(preview_dir=SCENARIO_PREVIEW_DIR)
        for name in scenarios:
            self.cmb.add_preview_item(name, name)
        self.cmb.setToolTip("Target trajectory scenario (hover to preview path and altitude profile).")
        self.seed = QSpinBox()
        self.seed.setRange(0, 10_000_000)
        self.seed.setValue(7)
        self.btn_load = QPushButton("Load")
        self.btn_load.setToolTip("Generate and load the selected scenario with current link seed")
        self.btn_load.clicked.connect(lambda: self.scenarioRequested.emit(self.cmb.currentText(), self.seed.value()))

        from sim.gazebo_targets import DEFAULT_TARGET, TARGETS
        self.cmb_target = TargetPreviewCombo()
        for key, (_, label) in TARGETS.items():
            self.cmb_target.add_target(key, label)
        self.cmb_target.setCurrentIndex(self.cmb_target.findData(DEFAULT_TARGET))
        self.cmb_target.setToolTip("Shape of the target in Gazebo (hover to preview model).\n"
                                   "Applied when the Gazebo simulation starts.")

        # Compact scenario selector embedded in the Mission tab
        self.quick_box = QGroupBox("Scenario")
        qh = QHBoxLayout(self.quick_box)
        qh.setContentsMargins(8, 6, 8, 6)
        qh.setSpacing(6)
        qh.addWidget(self.cmb, 1)
        qh.addWidget(self.btn_load)

        # Advanced / external I/O panel (embedded inside Advanced -> Manual)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        self.lbl = QLabel("Source: —")
        self.lbl.setWordWrap(True)
        self.lbl.setStyleSheet("font-weight:600")
        lay.addWidget(self.lbl)

        g = QGroupBox("Simulation link")
        f = QFormLayout(g)
        bl = QPushButton("Choose link config (YAML)…")
        bl.clicked.connect(self.pickLinkYaml)
        b_regen = QPushButton("Generate && load scenario")
        b_regen.clicked.connect(lambda: self.scenarioRequested.emit(self.cmb.currentText(), self.seed.value()))
        f.addRow("Seed link", self.seed)
        f.addRow(bl)
        f.addRow(b_regen)
        lay.addWidget(g)

        g = QGroupBox("Files (CSV from MATLAB / dataset)")
        v = QVBoxLayout(g)
        for text, sig in (("Load BS measurement CSV (_meas)…", self.openMeas), ("Load ground-truth CSV (_truth)…", self.openTruth),
                          ("Load dataset (_meta.json)…", self.openDataset)):
            bt = QPushButton(text)
            bt.clicked.connect(sig)
            v.addWidget(bt)
        lay.addWidget(g)

        g = QGroupBox("Manual / live")
        f = QFormLayout(g)
        bm = QPushButton("Switch to manual source")
        bm.clicked.connect(self.manualRequested)
        self.host = QLineEdit("0.0.0.0")
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(9870)
        bu = QPushButton("Listen UDP-JSON")
        bu.setToolTip("Each datagram = one JSON object whose keys match the Measurement fields (see gui/sources.py)")
        bu.clicked.connect(lambda: self.udpRequested.emit(self.host.text(), self.port.value()))
        f.addRow(bm)
        f.addRow("Host", self.host)
        f.addRow("Port", self.port)
        f.addRow(bu)
        lay.addWidget(g)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(body)

    def target_model(self) -> str:
        return self.cmb_target.currentData()

    def set_target_model(self, key: str) -> None:
        i = self.cmb_target.findData(key)
        if i < 0:
            raise ValueError(f"unknown Gazebo target: {key}")
        self.cmb_target.setCurrentIndex(i)

    def set_source_name(self, name: str, extra: str = "") -> None:
        self.lbl.setText(f"Source: {name}" + (f"\n{extra}" if extra else ""))

    def set_scenario(self, name: str, seed: Optional[int]) -> None:
        """Synchronize the combo box and seed with the active scenario (e.g., loaded via CLI)."""
        i = self.cmb.findText(name)
        if i >= 0:
            self.cmb.blockSignals(True)
            self.cmb.setCurrentIndex(i)
            self.cmb.blockSignals(False)
        if seed is not None:
            self.seed.blockSignals(True)
            self.seed.setValue(int(seed))
            self.seed.blockSignals(False)


# ============================================================================ Origin / target / drone setup
def _dspin(lo: float, hi: float, dec: int, step: float, suffix: str = "") -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(dec)
    sb.setSingleStep(step)
    sb.setKeyboardTracking(False)
    if suffix:
        sb.setSuffix(suffix)
    return sb


def _geo_rows(form: QFormLayout):
    lat, lon = _dspin(-90, 90, 7, 1e-5, " °"), _dspin(-180, 180, 7, 1e-5, " °")
    alt = _dspin(-500, 9000, 2, 1.0, " m")
    form.addRow("Latitude (WGS84)", lat)
    form.addRow("Longitude (WGS84)", lon)
    form.addRow("Altitude AMSL", alt)
    return lat, lon, alt


class SetupPanel(QWidget):
    """Shared Origin and target initial pose/speed cap (AMSL altitude). Drone start position is in DronePanel."""

    originApply = Signal(float, float, float)
    originSave = Signal()
    targetApply = Signal(object)                 # dict for Session.set_target

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        g = QGroupBox("Target")
        f = QFormLayout(g)
        f.setContentsMargins(8, 6, 8, 6)
        f.setSpacing(4)
        self._target_form = f
        self.t_override = QCheckBox("Override start position")
        f.addRow(self.t_override)
        rb = QHBoxLayout()
        self.t_gps, self.t_enu = QRadioButton("GPS"), QRadioButton("ENU (m)")
        self.t_gps.setChecked(True)
        self.t_frame_grp = QButtonGroup(self)
        self.t_frame_grp.addButton(self.t_gps)
        self.t_frame_grp.addButton(self.t_enu)
        rb.addWidget(self.t_enu)
        rb.addWidget(self.t_gps)
        rb.addStretch(1)
        f.addRow("Frame", rb)
        self.t_lat, self.t_lon, self.t_alt = _geo_rows(f)
        self.t_e, self.t_n = _dspin(-1e5, 1e5, 2, 5.0, " m"), _dspin(-1e5, 1e5, 2, 5.0, " m")
        self.t_u = _dspin(-1e4, 1e4, 2, 1.0, " m")
        f.addRow("E (East)", self.t_e)
        f.addRow("N (North)", self.t_n)
        f.addRow("U (Up)", self.t_u)
        self.t_psi = _dspin(-180, 180, 1, 5.0, " °")
        self.t_psi.setToolTip("ψ ENU: 0° = East, 90° = North (counter-clockwise), docs/CONVENTIONS.md §4")
        f.addRow("Heading ψ", self.t_psi)
        self.t_vmax = _dspin(0.5, 400, 1, 1.0, " m/s")
        self.t_vmax.setToolTip("Speed CAP for this simulation run: actual speed = min(scenario design speed, cap); also caps the "
                               "prediction σ (reach v_max·h).")
        self.t_kmh = QLabel()
        self.t_vmax.valueChanged.connect(lambda v: self.t_kmh.setText(f"= {3.6 * v:.0f} km/h"))
        sp_row = QHBoxLayout()
        sp_row.addWidget(self.t_vmax, 1)
        sp_row.addWidget(self.t_kmh)
        f.addRow("Max speed", sp_row)
        bt = QPushButton("Apply && regenerate")
        bt.clicked.connect(self._emit_target)
        f.addRow(bt)
        self.t_override.toggled.connect(lambda _on: self._toggle())
        self.t_gps.toggled.connect(lambda _on: self._toggle())
        for w in (self.t_lat, self.t_lon, self.t_alt):          # Keep GPS and ENU fields synchronized to the same point
            w.valueChanged.connect(lambda _v: self._sync("gps"))
        for w in (self.t_e, self.t_n, self.t_u):
            w.valueChanged.connect(lambda _v: self._sync("enu"))
        self._frame = None
        lay.addWidget(g)

        self.origin_box = CollapsibleBox("Origin (WGS84 / BASE)", expanded=False)
        og = QGroupBox("Origin (shared ENU frame)")
        of = QFormLayout(og)
        of.setContentsMargins(8, 6, 8, 6)
        of.setSpacing(4)
        self.o_lat, self.o_lon, self.o_alt = _geo_rows(of)
        hb = QHBoxLayout()
        b1, b2 = QPushButton("Apply origin"), QPushButton("Save as default")
        b1.setToolTip("Rebuild the ENU frame; simulated / CSV sources are reloaded. The drone start keeps its GPS position.")
        b2.setToolTip("Write the current Origin to configs/origin.json")
        b1.clicked.connect(lambda: self.originApply.emit(self.o_lat.value(), self.o_lon.value(), self.o_alt.value()))
        b2.clicked.connect(self.originSave)
        hb.addWidget(b1)
        hb.addWidget(b2)
        of.addRow(hb)
        self.origin_box.add_widget(og)
        # Exposed as origin_box for MainWindow (placed below "Approach to the follow point" in Mission tab)
        self._toggle()

    def _set_row_visible(self, field: QWidget, visible: bool) -> None:
        field.setVisible(visible)
        lab = self._target_form.labelForField(field)
        if lab is not None:
            lab.setVisible(visible)

    def _toggle(self) -> None:
        on, gps = self.t_override.isChecked(), self.t_gps.isChecked()
        for w in (self.t_lat, self.t_lon, self.t_alt):
            w.setEnabled(on and gps)
            self._set_row_visible(w, gps)
        for w in (self.t_e, self.t_n, self.t_u):
            w.setEnabled(on and not gps)
            self._set_row_visible(w, not gps)
        for w in (self.t_gps, self.t_enu, self.t_psi):
            w.setEnabled(on)

    @staticmethod
    def _put(sb, v) -> None:
        sb.blockSignals(True)
        sb.setValue(float(v))
        sb.blockSignals(False)

    def _sync(self, src: str) -> None:
        """Convert GPS <-> ENU via the active GeoFrame so both field sets represent the same point."""
        fr = self._frame
        if fr is None:
            return
        if src == "gps":
            e, n, u = fr.geodetic_to_enu(self.t_lat.value(), self.t_lon.value(), self.t_alt.value())
            for sb, v in ((self.t_e, e), (self.t_n, n), (self.t_u, u)):
                self._put(sb, v)
        else:
            lat, lon, alt = fr.enu_to_geodetic([self.t_e.value(), self.t_n.value(), self.t_u.value()])
            for sb, v in ((self.t_lat, lat), (self.t_lon, lon), (self.t_alt, alt)):
                self._put(sb, v)

    def target_dict(self) -> dict:
        """Return currently entered target values (possibly unapplied) as a dict for Session.set_target."""
        return dict(override_start=self.t_override.isChecked(),
                    start_frame="gps" if self.t_gps.isChecked() else "enu",
                    lat_deg=self.t_lat.value(), lon_deg=self.t_lon.value(), alt_amsl_m=self.t_alt.value(),
                    e_m=self.t_e.value(), n_m=self.t_n.value(), u_m=self.t_u.value(),
                    psi_deg=self.t_psi.value(), v_max_mps=self.t_vmax.value())

    def _emit_target(self) -> None:
        self.targetApply.emit(self.target_dict())

    def load(self, frame, target) -> None:
        """Load Origin/frame (core.geo.GeoFrame) and target (params.TargetStart; NaN falls back to Origin)."""
        self._frame = frame
        origin = frame.origin
        put = self._put
        put(self.o_lat, origin.lat_deg); put(self.o_lon, origin.lon_deg); put(self.o_alt, origin.alt_m)
        if target.start_frame == "enu":
            for sb, v in ((self.t_e, target.e_m), (self.t_n, target.n_m), (self.t_u, target.u_m)):
                put(sb, 0.0 if math.isnan(v) else v)
            self._sync("enu")
        else:
            put(self.t_lat, origin.lat_deg if math.isnan(target.lat_deg) else target.lat_deg)
            put(self.t_lon, origin.lon_deg if math.isnan(target.lon_deg) else target.lon_deg)
            put(self.t_alt, origin.alt_m if math.isnan(target.alt_amsl_m) else target.alt_amsl_m)
            self._sync("gps")
        put(self.t_psi, target.psi_deg)
        self.t_vmax.setValue(float(target.v_max_mps))
        for w, val in ((self.t_override, bool(target.override_start)), (self.t_enu, target.start_frame == "enu"),
                       (self.t_gps, target.start_frame != "enu")):
            w.blockSignals(True)
            w.setChecked(val)
            w.blockSignals(False)
        self._toggle()
        self._applied = self.target_dict()

    def pending_changes(self) -> list:
        """Return field names modified since the last load/Apply (not yet applied via Apply & regenerate)."""
        ref = getattr(self, "_applied", None)
        if ref is None:
            return []
        cur = self.target_dict()
        out = []
        for k, v in cur.items():
            r = ref[k]
            if isinstance(v, float):
                if abs(v - r) > 1e-9 * max(1.0, abs(v)):
                    out.append(k)
            elif v != r:
                out.append(k)
        return out


# ============================================================================ motion model, Q, R
class ParamPanel(QWidget):
    paramChanged = Signal(str, float)
    resetRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        g = QGroupBox("Motion model: automatic (chosen from the data)")
        v = QVBoxLayout(g)
        self.lbl_active = QLabel("active: —")
        self.lbl_active.setStyleSheet("font-weight:600")
        v.addWidget(self.lbl_active)
        self._bars: Dict[str, QProgressBar] = {}
        for key, label in MODEL_LABELS.items():
            row = QHBoxLayout()
            lab = QLabel(label)
            lab.setMinimumWidth(170)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setFormat("μ = %v‰")
            bar.setTextVisible(True)
            row.addWidget(lab)
            row.addWidget(bar, 1)
            v.addLayout(row)
            self._bars[key] = bar
        hint = QLabel("One EKF per model runs in parallel; the model probability μ follows how well each one predicts the "
                      "next BS measurement. The 60 s prediction uses the active (most probable) model.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#52514e")
        v.addWidget(hint)
        outer.addWidget(g)

        body = QWidget()
        vb = QVBoxLayout(body)
        self._rows: List[tuple] = []                   # (spec, spinbox)
        groups: Dict[str, QFormLayout] = {}
        for spec in TRACKER_SPECS:
            if spec.group not in groups:
                gb = QGroupBox(spec.group)
                groups[spec.group] = QFormLayout(gb)
                vb.addWidget(gb)
            sb = make_spin(spec)
            sb.valueChanged.connect(lambda v, sp=spec: self.paramChanged.emit(sp.path, float(v) / sp.scale))
            groups[spec.group].addRow(spec.label, sb)
            self._rows.append((spec, sb))
        vb.addStretch(1)
        outer.addWidget(_scroll(body), 1)
        b = QPushButton("Reload defaults from tracker_default.yaml")
        b.clicked.connect(self.resetRequested)
        outer.addWidget(b)

    def set_modes(self, active: str, probs: Dict[str, float], frozen: bool = False) -> None:
        txt = MODEL_LABELS.get(active, active or "—").split()[0] if active else "—"
        self.lbl_active.setText(f"active: {txt}" + ("   (frozen after Let's go)" if frozen else ""))
        for k, bar in self._bars.items():
            bar.setVisible(k in probs)
            bar.setValue(int(round(1000 * probs.get(k, 0.0))))

    def load(self, get) -> None:
        """Populate spin boxes from `get(path)` without emitting change signals."""
        for spec, sb in self._rows:
            sb.blockSignals(True)
            sb.setValue(spec.scale * float(get(spec.path)))
            sb.blockSignals(False)


# ============================================================================ drone & offset
class DronePanel(QWidget):
    paramChanged = Signal(str, float)
    presetRequested = Signal(str)                 # "iris" | "ksisr" (measured SITL dynamics)
    autoCamChanged = Signal(bool)                 # Automatically compute camera pitch from target speed
    gimbalChanged = Signal(bool)                  # 1-axis self-leveling pitch gimbal (planner.cam_gimbal)
    approachChanged = Signal(str)                 # approach algorithm key: "direct" | "behind" | "direct_intcptv_1" | "dnb" | "uti" | "dnbr" | "utr"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        g = QGroupBox("Drone dynamics preset (measured in Gazebo SITL)")
        v = QVBoxLayout(g)
        hb = QHBoxLayout()
        for key, text, tip in (("iris", "Preset: iris (SITL)", "ArduPilot iris 1.7 kg: v_max 20 m/s, tilt 25°, a 4 m/s² "
                                                               "(same dynamics Gazebo uses for iris)"),
                               ("ksisr", "Preset: KSISR (SITL)", "KSISR FPV 3.5 kg, TWR 5.5, CdA 0.10: ≈ 46 m/s, tilt 78°, measured "
                                                                 "drag (same dynamics Gazebo uses for KSISR)")):
            b = QPushButton(text)
            b.setToolTip(tip + "\nOnly v/a/jerk/tilt/drag/thrust change; offsets, camera, horizon stay.")
            b.clicked.connect(lambda _c=False, k=key: self.presetRequested.emit(k))
            hb.addWidget(b)
        v.addLayout(hb)
        outer.addWidget(g)

        # Camera / Drone-start groups are exposed as quick_box for the Mission tab;
        # Algorithms is exposed as approach_box (placed right below Target in Mission);
        # Follow offset is hidden (no longer exposed in Mission);
        # Dynamics / Airframe / Delay stay inside DronePanel (Advanced -> Drone Specs).
        quick_groups = {
            "Camera",
            "Drone start position (ENU; moves the drone until Let's go)",
        }
        hidden_groups = {
            "Follow offset (target FLU frame)",
        }
        self.quick_box = CollapsibleBox("Camera & drone start", expanded=False)
        self.approach_box: Optional[QGroupBox] = None
        self.follow_offset_box: Optional[QGroupBox] = None
        body = QWidget()
        vb = QVBoxLayout(body)
        self._rows: List[tuple] = []
        groups: Dict[str, QFormLayout] = {}
        for spec in PLANNER_SPECS:
            if spec.group not in groups:
                gb = QGroupBox(spec.group)
                groups[spec.group] = QFormLayout(gb)
                groups[spec.group].setContentsMargins(8, 6, 8, 6)
                groups[spec.group].setSpacing(4)
                if spec.group == G_APPROACH:
                    self.approach_box = gb
                elif spec.group in quick_groups:
                    self.quick_box.add_widget(gb)
                elif spec.group in hidden_groups:
                    self.follow_offset_box = gb
                    gb.setParent(self)
                    gb.setVisible(False)
                else:
                    vb.addWidget(gb)
            sb = make_spin(spec)
            sb.valueChanged.connect(lambda v, sp=spec: self.paramChanged.emit(sp.path, float(v) / sp.scale))
            if spec.path == "planner.cam_tilt_deg":
                self.cb_gimbal = QCheckBox("1-axis pitch gimbal (self-levelling)")
                self.cb_gimbal.setChecked(True)
                self.cb_gimbal.setToolTip(
                    "On (default): the camera sits on a pitch gimbal that cancels the drone's nose-up/down, so the optical\n"
                    "axis keeps the pitch below relative to the HORIZON (0° = level: the + in the camera view stays on the\n"
                    "horizon). Roll is not compensated (1 axis), yaw follows the drone. Gazebo: plugin GimbalLevel.\n"
                    "Off: camera fixed to the body (pitch relative to the body x axis).")
                self.cb_gimbal.toggled.connect(self.gimbalChanged.emit)
                groups[spec.group].addRow("", self.cb_gimbal)
                self.cb_auto_cam = QCheckBox("auto from target speed")
                self.cb_auto_cam.setToolTip(
                    "Camera pitch that keeps the target centred while following it at the target max speed (Setup):\n"
                    "gimbal on: pitch = atan(h / horizontal offset) (the gimbal cancels the body pitch);\n"
                    "fixed camera: pitch = atan(h / horizontal offset) − drone nose-down angle θ, tan θ = c_d·v² / g.\n"
                    "Recomputed only when you change the target speed, follow offset or drone drag/preset — never in flight.\n"
                    "Gazebo recomputes it at Start with the drag of the selected Gazebo drone.\n"
                    "Typing a pitch value turns this off.")
                self.cb_auto_cam.toggled.connect(self.autoCamChanged.emit)
                groups[spec.group].addRow("", self.cb_auto_cam)
                self.cam_spin = sb
            if spec.path == "planner.behind_window_s":
                self.cmb_approach = QComboBox()
                for key, text in APPROACH_MODES:
                    self.cmb_approach.addItem(text, key)
                self.cmb_approach.setToolTip(
                    "DI_v1 (Direct Intercept v1): minimizes total time-to-collision by flying a direct min-time collision course\n"
                    "(no braking/U-turn prior to the target), engaging closed-loop 3D Proportional Navigation once the\n"
                    "target is detected and confirmed (~200 m @ 35 mm eq.), with automatic Miss Recovery Arc & re-engage.\n"
                    "DnB (Direct and Break): Direct min-time to the follow point behind the target without velocity-matching\n"
                    "braking, handing off seamlessly into tail-chase LAST_PHASE (no axial brake) to minimize collision time.\n"
                    "UtI (U-turn & Intercept): From behind U-turn to the follow point without velocity-matching braking,\n"
                    "handing off seamlessly into tail-chase LAST_PHASE (no axial brake) to minimize collision time.\n"
                    "DnBR (Direct & Break Recon): Direct min-time to the follow point, then seamless Follow & film recon (no pause).\n"
                    "UtR (U-turn & Recon): From behind U-turn to the follow point, then seamless Follow & film recon (no pause).")
                self.cmb_approach.currentIndexChanged.connect(
                    lambda _i: self.approachChanged.emit(str(self.cmb_approach.currentData())))
                groups[spec.group].addRow("control algorithm", self.cmb_approach)
                self.behind_spin = sb
            elif spec.path == "planner.direct_miss_lost_s":
                self.direct_miss_spin = sb
            elif spec.path == "planner.direct_n_pn":
                self.direct_npn_spin = sb
            if spec.path in ("planner.fov_h_deg", "planner.fov_v_deg"):     # Derived from full-frame focal length
                sb.setReadOnly(True)
                sb.setButtonSymbols(QAbstractSpinBox.NoButtons)
            groups[spec.group].addRow(spec.label, sb)
            if spec.path == "planner.cam_tilt_deg":
                self.lbl_auto_cam = QLabel("")
                self.lbl_auto_cam.setWordWrap(True)
                self.lbl_auto_cam.setStyleSheet("color:#555")
                groups[spec.group].addRow("", self.lbl_auto_cam)
            self._rows.append((spec, sb))
        self.lbl_solver = QLabel("SOCP solver: —")
        self.lbl_solver.setWordWrap(True)
        self.lbl_solver.setStyleSheet("font-weight:600")
        vb.addWidget(self.lbl_solver)
        note = QLabel("Planner: min-time SOCP (core/planner.py; falls back to the straight-line stub if cvxpy is missing). "
                      "Solver: MOSEK when installed and licensed (~/mosek/mosek.lic), otherwise Clarabel; override with the "
                      "environment variable DRONE_CHASE_SOLVER=MOSEK|CLARABEL. The simulated drone is ideal, so τ defaults to 0.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#8a5a00")
        vb.addWidget(note)
        vb.addStretch(1)
        outer.addWidget(_scroll(body))

    def load(self, get) -> None:
        for spec, sb in self._rows:
            sb.blockSignals(True)
            sb.setValue(spec.scale * float(get(spec.path)))
            sb.blockSignals(False)

    def set_approach(self, mode) -> None:
        key = ("behind" if mode else "direct") if isinstance(mode, bool) else str(mode)
        self.cmb_approach.blockSignals(True)
        idx = self.cmb_approach.findData(key)
        self.cmb_approach.setCurrentIndex(idx if idx >= 0 else 0)
        self.cmb_approach.blockSignals(False)
        self.behind_spin.setEnabled(key in ("behind", "uti", "utr"))
        if hasattr(self, "direct_miss_spin"):
            self.direct_miss_spin.setEnabled(key == "direct_intcptv_1")
        if hasattr(self, "direct_npn_spin"):
            self.direct_npn_spin.setEnabled(key == "direct_intcptv_1")

    def set_gimbal(self, on: bool) -> None:
        self.cb_gimbal.blockSignals(True)
        self.cb_gimbal.setChecked(on)
        self.cb_gimbal.blockSignals(False)

    def set_auto_cam(self, on: bool, info: str) -> None:
        """Update 'auto' checkbox and pitch explanation; pitch spin box is read-only while auto is enabled."""
        self.cb_auto_cam.blockSignals(True)
        self.cb_auto_cam.setChecked(on)
        self.cb_auto_cam.blockSignals(False)
        self.cam_spin.setReadOnly(on)
        self.cam_spin.setButtonSymbols(QAbstractSpinBox.NoButtons if on else QAbstractSpinBox.UpDownArrows)
        self.lbl_auto_cam.setText(info)

    def set_solver(self, text: str) -> None:
        self.lbl_solver.setText(f"SOCP solver: {text}")


# ============================================================================ display options
class DisplayPanel(QWidget):
    optionsChanged = Signal(object)
    viewModeRequested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(6)
        self.opts = ViewOptions()
        self.chk: Dict[str, QCheckBox] = {}

        primary = (
            ("show_meas", "BS measurements"),
            ("show_unc", "Prediction uncertainty (band + ellipses)"),
            ("show_compare", "Compare with ground truth"),
            ("show_drone_hist", "Drone flown path"),
            ("show_los", "Drone → target line of sight"),
            ("latlon", "Lat/lon axes (instead of E/N metres)"),
        )
        secondary = (
            ("show_gated", "Rejected measurements (gating)"),
            ("show_shadow", "3D: floor shadows of the paths"),
            ("show_drop", "3D: vertical drop lines to the floor"),
        )

        vf = QFormLayout()
        self.view = QComboBox()
        self.view.addItem("Overview (auto-fit)", "fit")
        self.view.addItem("Follow target", "follow")
        self.view.addItem("Manual (zoom/pan)", "manual")
        self.view.currentIndexChanged.connect(lambda _: self.viewModeRequested.emit(self.view.currentData()))
        vf.addRow("View mode", self.view)
        lay.addLayout(vf)

        for key, text in primary:
            c = QCheckBox(text)
            c.setChecked(getattr(self.opts, key))
            c.toggled.connect(self._changed)
            lay.addWidget(c)
            self.chk[key] = c

        details = CollapsibleBox("Map & 3D details", expanded=False)
        for key, text in secondary:
            c = QCheckBox(text)
            c.setChecked(getattr(self.opts, key))
            c.toggled.connect(self._changed)
            details.add_widget(c)
            self.chk[key] = c
        f = QFormLayout()
        self.span = QDoubleSpinBox()
        self.span.setRange(20, 5000)
        self.span.setValue(self.opts.follow_span_m)
        self.span.setSuffix(" m")
        self.span.setKeyboardTracking(False)
        self.span.valueChanged.connect(self._changed)
        self.lead = QDoubleSpinBox()
        self.lead.setRange(0.5, 10)
        self.lead.setValue(self.opts.arrow_lead_s)
        self.lead.setSuffix(" s")
        self.lead.setKeyboardTracking(False)
        self.lead.valueChanged.connect(self._changed)
        self.unc_level = QComboBox()
        for k in ("1σ", "2σ", "95%"):
            self.unc_level.addItem(k)
        self.unc_level.setCurrentText(self.opts.unc_level)
        self.unc_level.currentIndexChanged.connect(self._changed)
        self.unc_h = QDoubleSpinBox()
        self.unc_h.setRange(1, 60)
        self.unc_h.setValue(self.opts.unc_horizon_s)
        self.unc_h.setSuffix(" s")
        self.unc_h.setKeyboardTracking(False)
        self.unc_h.setToolTip("σ at ≥ 30 s reaches km-scale; uncertainty is drawn only up to this horizon")
        self.unc_h.valueChanged.connect(self._changed)
        self.zex = QDoubleSpinBox()
        self.zex.setRange(0.0, 100.0)
        self.zex.setDecimals(1)
        self.zex.setSpecialValueText("auto")
        self.zex.setValue(self.opts.z_exag)
        self.zex.setPrefix("×")
        self.zex.setKeyboardTracking(False)
        self.zex.setToolTip("3D vertical exaggeration (auto keeps the box height ≥ 35 % of its width; the factor is printed in the 3D info box)")
        self.zex.valueChanged.connect(self._changed)
        f.addRow("Uncertainty level", self.unc_level)
        f.addRow("Draw uncertainty up to", self.unc_h)
        f.addRow("Half-window when following", self.span)
        f.addRow("Velocity arrow = v ×", self.lead)
        f.addRow("3D vertical exaggeration", self.zex)
        details.add_layout(f)
        lay.addWidget(details)
        hint = QLabel("2D: wheel = zoom, Home = Overview. 3D: left-drag = rotate, right-drag = zoom.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#666; font-size:11px")
        lay.addWidget(hint)
        lay.addStretch(1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(_scroll(body))

    def _changed(self) -> None:
        o = self.opts
        for k, c in self.chk.items():
            setattr(o, k, c.isChecked())
        o.follow_span_m, o.arrow_lead_s = self.span.value(), self.lead.value()
        o.unc_level, o.unc_horizon_s = self.unc_level.currentText(), self.unc_h.value()
        o.z_exag = self.zex.value()
        self.optionsChanged.emit(replace(o))            # Emit a copy so renderers do not share state with the panel

    def set_view_mode(self, mode: str) -> None:
        self.view.blockSignals(True)
        self.view.setCurrentIndex(max(self.view.findData(mode), 0))
        self.view.blockSignals(False)
        self.opts.view_mode = mode

    def set_truth_available(self, ok: bool) -> None:
        self.chk["show_compare"].setEnabled(ok)
        if not ok:
            self.chk["show_compare"].setChecked(False)


# ============================================================================ manual input
class ManualPanel(QWidget):
    submitRequested = Signal()
    fillRequested = Signal()
    clearRequested = Signal()

    def __init__(self, parent=None, source_panel: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        body = QWidget()
        vb = QVBoxLayout(body)
        self.io_box: Optional[CollapsibleBox] = None
        if source_panel is not None:
            self.io_box = CollapsibleBox("Sources & I/O (Link, CSV, UDP)", expanded=False)
            self.io_box.add_widget(source_panel)
            vb.addWidget(self.io_box)

        def dsp(lo, hi, val, dec=3, step=1.0, suffix=""):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSingleStep(step)
            s.setValue(val)
            s.setKeyboardTracking(False)
            if suffix:
                s.setSuffix(suffix)
            return s

        g = QGroupBox("Time")
        f = QFormLayout(g)
        self.clock = QComboBox()
        self.clock.addItems(["SIM", "GPST"])
        self.t_meas = dsp(-1e12, 1e12, 0.0, 3, 0.5, " s")
        self.has_delay = QCheckBox("has transmission delay")
        self.delay = dsp(0, 60, 0.1, 3, 0.05, " s")
        self.auto_dt = dsp(0, 100, 1.0, 2, 0.5, " s")
        f.addRow("Clock (when creating the source)", self.clock)
        f.addRow("t_meas", self.t_meas)
        f.addRow(self.has_delay, self.delay)
        f.addRow("Auto-increment t_meas after adding", self.auto_dt)
        vb.addWidget(g)

        g = QGroupBox("Position")
        f = QFormLayout(g)
        self.mode = QComboBox()
        self.mode.addItem("GPS: lat, lon, alt AMSL", "gps")
        self.mode.addItem("ENU: E, N, U relative to Origin", "enu")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.a = dsp(-1e6, 1e6, 36.721893, 8, 1e-5)     # lat | E
        self.b = dsp(-1e6, 1e6, 127.495898, 8, 1e-5)    # lon | N
        self.c = dsp(-1e4, 1e4, 60.0, 2, 1.0, " m")     # alt | U
        self.la, self.lb, self.lc = QLabel("lat [°]"), QLabel("lon [°]"), QLabel("alt AMSL")
        f.addRow("Input frame", self.mode)
        f.addRow(self.la, self.a)
        f.addRow(self.lb, self.b)
        self.has_alt = QCheckBox("has altitude")
        self.has_alt.setChecked(True)
        f.addRow(self.has_alt, self.c)
        vb.addWidget(g)

        g = QGroupBox("Ground velocity")
        f = QFormLayout(g)
        self.has_vel = QCheckBox("has velocity")
        self.has_vel.setChecked(True)
        self.v1 = dsp(-200, 200, 0.0, 3, 0.5, " m/s")
        self.v2 = dsp(-200, 200, 10.0, 3, 0.5, " m/s")
        self.v3 = dsp(-200, 200, 0.0, 3, 0.5, " m/s")
        self.l1, self.l2, self.l3 = QLabel("vN (NED)"), QLabel("vE (NED)"), QLabel("vD (↓)")
        f.addRow(self.has_vel)
        f.addRow(self.l1, self.v1)
        f.addRow(self.l2, self.v2)
        self.has_vv = QCheckBox("has vertical velocity")
        f.addRow(self.has_vv, self.v3)
        vb.addWidget(g)

        g = QGroupBox("Reported uncertainty (1σ)")
        f = QFormLayout(g)
        self.sN = dsp(0.01, 1e4, 2.0, 2, 0.5, " m")
        self.sE = dsp(0.01, 1e4, 2.0, 2, 0.5, " m")
        self.sD = dsp(0.01, 1e4, 3.0, 2, 0.5, " m")
        self.rho = dsp(-0.99, 0.99, 0.0, 2, 0.1)
        self.svN = dsp(0.01, 1e3, 0.5, 2, 0.1, " m/s")
        self.svE = dsp(0.01, 1e3, 0.5, 2, 0.1, " m/s")
        self.svD = dsp(0.01, 1e3, 0.5, 2, 0.1, " m/s")
        for lab, w in (("σN", self.sN), ("σE", self.sE), ("σD", self.sD), ("ρ_NE", self.rho), ("σvN", self.svN),
                       ("σvE", self.svE), ("σvD", self.svD)):
            f.addRow(lab, w)
        vb.addWidget(g)

        row = QHBoxLayout()
        b1 = QPushButton("Add measurement")
        b1.setDefault(True)
        b1.clicked.connect(self.submitRequested)
        b2 = QPushButton("Fill from estimate")
        b2.setToolTip("Take E, N, U, vE, vN, t from the current EKF estimate (ENU)")
        b2.clicked.connect(self.fillRequested)
        b3 = QPushButton("Clear all")
        b3.clicked.connect(self.clearRequested)
        for b in (b1, b2, b3):
            row.addWidget(b)
        vb.addLayout(row)
        vb.addStretch(1)
        outer.addWidget(_scroll(body))
        self._mode_changed()

    def _mode_changed(self) -> None:
        enu = self.mode.currentData() == "enu"
        self.la.setText("E [m]" if enu else "lat [°]")
        self.lb.setText("N [m]" if enu else "lon [°]")
        for w, dec, step in ((self.a, 3 if enu else 8, 1.0 if enu else 1e-5), (self.b, 3 if enu else 8, 1.0 if enu else 1e-5)):
            w.setDecimals(dec)
            w.setSingleStep(step)
        self.l1.setText("vE (ENU)" if enu else "vN (NED)")
        self.l2.setText("vN (ENU)" if enu else "vE (NED)")
        self.l3.setText("vU (ENU)" if enu else "vD (NED, ↓)")
        self.has_vv.setText("has vertical velocity")

    def fill_enu(self, t: float, e: float, n: float, u: float, ve: float, vn: float, vu: float) -> None:
        i = self.mode.findData("enu")
        self.mode.setCurrentIndex(i)
        self.t_meas.setValue(t)
        self.a.setValue(e); self.b.setValue(n); self.c.setValue(u)
        self.v1.setValue(ve); self.v2.setValue(vn); self.v3.setValue(vu)

    def build_measurement(self, frame: GeoFrame) -> Measurement:
        """Build a Measurement (GPS/NED) from the form; ENU inputs are converted via core.geo (including meridian convergence)."""
        enu = self.mode.currentData() == "enu"
        if enu:
            lat, lon, alt = (float(x) for x in frame.enu_to_geodetic(np.array([self.a.value(), self.b.value(), self.c.value()])))
            if not self.has_alt.isChecked():
                alt = None
        else:
            lat, lon = self.a.value(), self.b.value()
            alt = self.c.value() if self.has_alt.isChecked() else None
        vN = vE = vD = None
        if self.has_vel.isChecked():
            if enu:
                vn_ned = frame.vel_enu_to_ned(np.array([self.v1.value(), self.v2.value(), self.v3.value()]), lat, lon)
                vN, vE = float(vn_ned[0]), float(vn_ned[1])
                vD = float(vn_ned[2]) if self.has_vv.isChecked() else None
            else:
                vN, vE = self.v1.value(), self.v2.value()
                vD = self.v3.value() if self.has_vv.isChecked() else None
        elif self.has_vv.isChecked():
            vD = -self.v3.value() if enu else self.v3.value()
        t = self.t_meas.value()
        return Measurement(
            t_meas_s=t, t_rx_s=t + self.delay.value() if self.has_delay.isChecked() else None,
            lat_deg=lat, lon_deg=lon, alt_amsl_m=alt, vN_mps=vN, vE_mps=vE, vD_mps=vD,
            sigN_m=self.sN.value(), sigE_m=self.sE.value(), sigD_m=self.sD.value() if alt is not None else None,
            rho_NE=self.rho.value(),
            sigvN_mps=self.svN.value() if vN is not None else None, sigvE_mps=self.svE.value() if vE is not None else None,
            sigvD_mps=self.svD.value() if vD is not None else None, source="manual", clock=self.clock.currentText())

    def advance_time(self) -> None:
        self.t_meas.setValue(self.t_meas.value() + self.auto_dt.value())
