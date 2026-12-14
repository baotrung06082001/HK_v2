"""gui/tactical_panels.py -- right-top C2 tactical panels: TRACKS, TARGET QUEUE, COMMS, and Target/KSISR callout.

Matches the tactical C2 console layout:
  * TRACKS: N       (TRK | CAT | BRG | RNG[m] | CRS | SPD[km/h] | CPA[m] | TCPA)
  * TARGET QUEUE    (TRK | WPN | QTY | ETA | STS) -- clicking selects target, updates Callout & KSISR Camera FOV
  * COMMS           (timestamped real-time tactical event feed)
  * Target/KSISR    (popup callout beside TARGET QUEUE showing Target SPD/RNG in white, then KSISR index + FLT/SPD/RNG
                     in distinct KSISR accent colour)
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import List, Optional

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPolygonF
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QPlainTextEdit, QSizePolicy, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from . import theme
from .radar_tracks import RadarTrack, TargetQueueEntry, format_mmss
from .snapshot import FrameSnapshot, MISSION_CONFIRM_DELAY_S, mission_state

_BOX_QSS = "QFrame#TacBox{background:#000000; border:1px solid #8a95a5; border-radius:0px;}"
_HDR_QSS = (
    "QLabel{background:#000000; color:#e6edf3; font-family:'%s'; font-size:10.5px; "
    "font-weight:700; padding:2px 4px; border-bottom:1px solid #3c4756;}"
)
_TBL_QSS = (
    "QTableWidget{background:#000000; color:#e6edf3; gridline-color:#121820; border:none; "
    "font-family:'%s'; font-size:9.5px; selection-background-color:#ffffff; selection-color:#000000;}"
    "QTableWidget::item{padding:0px 2px; border:none;}"
    "QTableWidget::item:selected{background:#ffffff; color:#000000;}"
    "QHeaderView::section{background:#000000; color:#c9d1d9; border:none; border-bottom:1px solid #445060; "
    "padding:1px 2px; font-family:'%s'; font-size:9px; font-weight:700;}"
)


def _fmt_m(v: float) -> str:
    if not math.isfinite(v):
        return "---"
    return f"{v:.0f}" if v >= 100.0 else f"{v:.1f}"


def _fmt_kmh(v: float) -> str:
    if not math.isfinite(v):
        return "---"
    return f"{v:.1f}"


def _fmt_deg(v: float) -> str:
    if not math.isfinite(v):
        return "---"
    return f"{int(round(v)) % 360:03d}"


def _track_qcolor(trk: RadarTrack) -> QColor:
    if trk.is_ksisr:
        return QColor(theme.NTDS_KSISR)
    if trk.affiliation == "HOSTILE":
        return QColor(theme.NTDS_HOSTILE)
    if trk.affiliation == "FRIENDLY":
        return QColor(theme.NTDS_FRIENDLY)
    return QColor(theme.NTDS_UNKNOWN)


class TargetCalloutBox(QFrame):
    """Popup card to the right of TARGET QUEUE showing Target (white) and assigned KSISR (green/cyan) metrics."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("TargetCallout")
        self.setFixedWidth(134)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setStyleSheet(
            "#TargetCallout{background:#2d333b; border:1px solid #8a95a5; border-radius:2px; margin-left:7px;}"
        )
        mono = theme.mono_font_family()
        grid = QGridLayout(self)
        grid.setContentsMargins(13, 6, 8, 6)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(3)

        def _pair(row: int, key: str, color: str, bold: bool = False, tip: str = "") -> QLabel:
            lk = QLabel(key)
            lv = QLabel("---")
            weight = "700" if bold else "600"
            st = f"color:{color}; font-family:'{mono}'; font-size:10.5px; font-weight:{weight}; background:transparent;"
            lk.setStyleSheet(st)
            lv.setStyleSheet(st)
            lv.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            if tip:
                lk.setToolTip(tip)
                lv.setToolTip(tip)
            grid.addWidget(lk, row, 0)
            grid.addWidget(lv, row, 1)
            return lv

        # Target section (crisp white)
        self.val_tgt_spd = _pair(0, "SPD", "#f0f6fc", tip="Target speed [km/h]")
        self.val_tgt_rng = _pair(1, "RNG", "#f0f6fc", tip="Radar/Base to Target horizontal range [m]")

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("background:#5a6573; max-height:1px; border:none; margin:2px 0;")
        grid.addWidget(sep, 2, 0, 1, 2)

        # Assigned KSISR section (distinct colour matching KSISR index label)
        kcol = theme.NTDS_KSISR
        self.val_ksisr_idx = _pair(3, "KSISR", kcol, bold=True, tip="Assigned KSISR interceptor index")
        self.val_ksisr_flt = _pair(4, "FLT", kcol, tip="KSISR flight time since launch [MM:SS]")
        self.val_ksisr_spd = _pair(5, "SPD", kcol, tip="KSISR speed [km/h]")
        self.val_ksisr_rng = _pair(6, "RNG", kcol, tip="KSISR to Target horizontal range [m]")

        self._has_entry = False

    def paintEvent(self, ev) -> None:
        super().paintEvent(ev)
        # Draw crisp white left-pointing pointer triangle toward selected TARGET QUEUE row
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#e6edf3"))
        cy = 34.0
        tri = QPolygonF([QPointF(0.0, cy), QPointF(8.0, cy - 6.0), QPointF(8.0, cy + 6.0)])
        p.drawPolygon(tri)
        p.end()

    def set_entry(self, entry: Optional[TargetQueueEntry]) -> None:
        self._has_entry = entry is not None
        if entry is None:
            for lb in (self.val_tgt_spd, self.val_tgt_rng, self.val_ksisr_idx,
                       self.val_ksisr_flt, self.val_ksisr_spd, self.val_ksisr_rng):
                lb.setText("---")
            return
        self.val_tgt_spd.setText(_fmt_kmh(entry.target_speed_kmh))
        self.val_tgt_rng.setText(_fmt_m(entry.target_range_m))
        self.val_ksisr_idx.setText(str(entry.ksisr_index))
        self.val_ksisr_flt.setText(format_mmss(entry.ksisr_flight_s))
        self.val_ksisr_spd.setText(_fmt_kmh(entry.ksisr_speed_kmh))
        self.val_ksisr_rng.setText(_fmt_m(entry.ksisr_range_m))


class TacticalTopPanel(QWidget):
    """Right-top tactical strip: TRACKS table | (TARGET QUEUE + COMMS) | Target/KSISR Callout."""

    trackSelected = Signal(str)
    queueTargetSelected = Signal(str, int)      # (track_id, ksisr_index)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background:#000000;")
        mono = theme.mono_font_family()
        hdr_qss = _HDR_QSS % mono
        tbl_qss = _TBL_QSS % (mono, mono)

        self._tracks: List[RadarTrack] = []
        self._queue: List[TargetQueueEntry] = []
        self._selected_track_id: Optional[str] = "0001"
        self._selected_queue_id: Optional[str] = "0001"
        self._callout_open: bool = True

        # COMMS event deduplication state
        self._logged_track_ids: set = set()
        self._logged_lost_ids: set = set()
        self._last_ekf_tracking: bool = False
        self._last_impacted: bool = False
        self._last_accomplished: bool = False
        self._last_phase: str = ""
        self._last_arrived: bool = False
        self._last_det_state: str = ""
        self._last_source: str = ""

        root = QHBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(3)

        # ---- Column 1: TRACKS
        trk_box = QFrame()
        trk_box.setObjectName("TacBox")
        trk_box.setStyleSheet(_BOX_QSS)
        tv = QVBoxLayout(trk_box)
        tv.setContentsMargins(1, 1, 1, 1)
        tv.setSpacing(0)
        self.lbl_tracks = QLabel("TRACKS: 0")
        self.lbl_tracks.setAlignment(Qt.AlignCenter)
        self.lbl_tracks.setStyleSheet(hdr_qss)
        tv.addWidget(self.lbl_tracks)

        self.tbl_tracks = QTableWidget(0, 8)
        self.tbl_tracks.setHorizontalHeaderLabels(["TRK", "CAT", "BRG", "RNG", "CRS", "SPD", "CPA", "TCPA"])
        self.tbl_tracks.setStyleSheet(tbl_qss)
        self._configure_table(self.tbl_tracks, [50, 30, 30, 40, 30, 40, 40, 40])
        self.tbl_tracks.horizontalHeaderItem(3).setToolTip("Horizontal range from Radar/Base [m]")
        self.tbl_tracks.horizontalHeaderItem(5).setToolTip("Speed [km/h]")
        self.tbl_tracks.horizontalHeaderItem(6).setToolTip("Closest Point of Approach to Base [m]")
        self.tbl_tracks.cellClicked.connect(self._on_track_row_clicked)
        tv.addWidget(self.tbl_tracks, 1)
        root.addWidget(trk_box, 5)

        # ---- Column 2: TARGET QUEUE (top) + COMMS (bottom)
        mid = QWidget()
        mv = QVBoxLayout(mid)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(3)

        q_box = QFrame()
        q_box.setObjectName("TacBox")
        q_box.setStyleSheet(_BOX_QSS)
        qv = QVBoxLayout(q_box)
        qv.setContentsMargins(1, 1, 1, 1)
        qv.setSpacing(0)
        lbl_q = QLabel("TARGET QUEUE")
        lbl_q.setAlignment(Qt.AlignCenter)
        lbl_q.setStyleSheet(hdr_qss)
        qv.addWidget(lbl_q)

        self.tbl_queue = QTableWidget(0, 5)
        self.tbl_queue.setHorizontalHeaderLabels(["TRK", "WPN", "QTY", "ETA", "STS"])
        self.tbl_queue.setStyleSheet(tbl_qss)
        self._configure_table(self.tbl_queue, [38, 54, 28, 42, 34])
        self.tbl_queue.cellClicked.connect(self._on_queue_row_clicked)
        qv.addWidget(self.tbl_queue, 1)
        q_box.setMaximumHeight(110)
        mv.addWidget(q_box, 1)

        c_box = QFrame()
        c_box.setObjectName("TacBox")
        c_box.setStyleSheet(_BOX_QSS)
        cv = QVBoxLayout(c_box)
        cv.setContentsMargins(1, 1, 1, 1)
        cv.setSpacing(0)
        lbl_c = QLabel("COMMS")
        lbl_c.setAlignment(Qt.AlignCenter)
        lbl_c.setStyleSheet(hdr_qss)
        cv.addWidget(lbl_c)

        self.comms = QPlainTextEdit()
        self.comms.setReadOnly(True)
        self.comms.setMaximumBlockCount(300)
        self.comms.setStyleSheet(
            f"QPlainTextEdit{{background:#000000; color:#d0d7de; border:none; "
            f"font-family:'{mono}'; font-size:9.5px; padding:3px;}}"
        )
        cv.addWidget(self.comms, 1)
        mv.addWidget(c_box, 2)
        root.addWidget(mid, 4)

        # ---- Column 3: Target + KSISR Callout Box (aligned to TARGET QUEUE)
        right_col = QWidget()
        rv = QVBoxLayout(right_col)
        rv.setContentsMargins(0, 0, 0, 0)
        rv.setSpacing(0)
        self.callout = TargetCalloutBox()
        rv.addWidget(self.callout, 0, Qt.AlignTop)
        rv.addStretch(1)
        root.addWidget(right_col, 0)

    def _configure_table(self, tbl: QTableWidget, widths: List[int]) -> None:
        tbl.verticalHeader().setVisible(False)
        tbl.verticalHeader().setDefaultSectionSize(18)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SingleSelection)
        tbl.setShowGrid(False)
        tbl.setFocusPolicy(Qt.NoFocus)
        tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        hdr = tbl.horizontalHeader()
        hdr.setHighlightSections(False)
        hdr.setMinimumSectionSize(24)
        hdr.setStretchLastSection(True)
        for i, w in enumerate(widths):
            hdr.setSectionResizeMode(i, QHeaderView.Stretch if i == 0 else QHeaderView.Interactive)
            tbl.setColumnWidth(i, w)

    # ------------------------------------------------------------------ public API
    def update_state(self, tracks: List[RadarTrack], queue: List[TargetQueueEntry],
                     snap: Optional[FrameSnapshot] = None, det: Optional[dict] = None) -> None:
        self._tracks = list(tracks)
        self._queue = list(queue)
        self._refresh_tracks_table()
        self._refresh_queue_table()
        self._refresh_callout()
        if snap is not None:
            self._update_comms(snap, tracks, det)

    def select_track(self, track_id: Optional[str]) -> None:
        self._selected_track_id = track_id
        if any(q.track_id == track_id for q in self._queue):
            self._selected_queue_id = track_id
            self._callout_open = True
        self._refresh_tracks_table()
        self._refresh_queue_table()
        self._refresh_callout()

    def clear_comms(self) -> None:
        self.comms.clear()
        self._logged_track_ids.clear()
        self._logged_lost_ids.clear()
        self._last_ekf_tracking = False
        self._last_impacted = False
        self._last_accomplished = False
        self._last_phase = ""
        self._last_arrived = False
        self._last_det_state = ""

    def log_comms(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.comms.appendPlainText(f"{ts} {msg}")

    # ------------------------------------------------------------------ internals
    def _refresh_tracks_table(self) -> None:
        self.lbl_tracks.setText(f"TRACKS: {len(self._tracks)}")
        t = self.tbl_tracks
        t.blockSignals(True)
        t.setRowCount(len(self._tracks))
        sel_row = -1
        for r, trk in enumerate(self._tracks):
            if trk.track_id == self._selected_track_id:
                sel_row = r
            vals = [
                trk.track_id, trk.category, _fmt_deg(trk.bearing_deg), _fmt_m(trk.range_m),
                _fmt_deg(trk.course_deg), _fmt_kmh(trk.speed_kmh), _fmt_m(trk.cpa_m), format_mmss(trk.tcpa_s),
            ]
            col = _track_qcolor(trk)
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                it.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter if c <= 1 else Qt.AlignRight | Qt.AlignVCenter)
                it.setForeground(QBrush(col if c == 0 else QColor("#e6edf3")))
                t.setItem(r, c, it)
        if sel_row >= 0:
            t.selectRow(sel_row)
        else:
            t.clearSelection()
        t.blockSignals(False)

    def _refresh_queue_table(self) -> None:
        t = self.tbl_queue
        t.blockSignals(True)
        t.setRowCount(len(self._queue))
        if self._queue and not any(q.track_id == self._selected_queue_id for q in self._queue):
            self._selected_queue_id = self._queue[0].track_id
        sel_row = -1
        for r, q in enumerate(self._queue):
            if q.track_id == self._selected_queue_id:
                sel_row = r
            vals = [q.track_id, q.wpn, str(q.qty), format_mmss(q.eta_s), q.status]
            for c, val in enumerate(vals):
                it = QTableWidgetItem(val)
                it.setTextAlignment(Qt.AlignCenter if c >= 2 else (Qt.AlignLeft | Qt.AlignVCenter))
                fg = QColor(theme.NTDS_KSISR) if c == 1 else QColor("#e6edf3")
                it.setForeground(QBrush(fg))
                t.setItem(r, c, it)
        if sel_row >= 0:
            t.selectRow(sel_row)
        else:
            t.clearSelection()
        t.blockSignals(False)

    def _refresh_callout(self) -> None:
        entry = next((q for q in self._queue if q.track_id == self._selected_queue_id), None)
        if entry is None and self._queue:
            entry = self._queue[0]
        self.callout.setVisible(self._callout_open)
        self.callout.set_entry(entry)

    def _on_track_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._tracks):
            tid = self._tracks[row].track_id
            self._selected_track_id = tid
            if any(q.track_id == tid for q in self._queue):
                self._selected_queue_id = tid
                self._callout_open = True
            self._refresh_tracks_table()
            self._refresh_queue_table()
            self._refresh_callout()
            self.trackSelected.emit(tid)

    def _on_queue_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._queue):
            entry = self._queue[row]
            self._selected_queue_id = entry.track_id
            self._selected_track_id = entry.track_id
            self._callout_open = True
            self._refresh_tracks_table()
            self._refresh_queue_table()
            self._refresh_callout()
            self.queueTargetSelected.emit(entry.track_id, entry.ksisr_index)
            self.trackSelected.emit(entry.track_id)

    def _update_comms(self, snap: FrameSnapshot, tracks: List[RadarTrack], det: Optional[dict]) -> None:
        if snap.source_name and snap.source_name != self._last_source:
            self._last_source = snap.source_name
            self.log_comms(f"Source loaded: {snap.source_name}")
        active_tids = set()
        for trk in tracks:
            if trk.is_target:
                active_tids.add(trk.track_id)
                self._logged_lost_ids.discard(trk.track_id)
                if trk.track_id not in self._logged_track_ids:
                    self._logged_track_ids.add(trk.track_id)
                    self.log_comms(
                        f"New track {trk.track_id}, {trk.category}, bearing {_fmt_deg(trk.bearing_deg)}\u00b0, "
                        f"range {_fmt_m(trk.range_m)} m"
                    )
        if snap.target_impacted and not self._last_impacted:
            self.log_comms("IMPACT confirmed — KSISR 1 link lost, tracking falling target 0001")
        self._last_impacted = bool(snap.target_impacted)
        for tid in sorted(self._logged_track_ids - active_tids):
            if tid not in self._logged_lost_ids:
                self._logged_lost_ids.add(tid)
                if snap.target_impacted and not snap.mission_accomplished:
                    self.log_comms(f"Track {tid} lost on radar — confirming neutralization ({MISSION_CONFIRM_DELAY_S:.0f} s)")
                else:
                    self.log_comms(f"Track {tid} lost on radar")
        if snap.mission_accomplished and not self._last_accomplished:
            self.log_comms("MISSION ACCOMPLISHED — Target 0001 neutralized")
        self._last_accomplished = bool(snap.mission_accomplished)
        if snap.tracking and not self._last_ekf_tracking:
            self.log_comms("EKF locked on track 0001 — KSISR 1 ready")
        self._last_ekf_tracking = bool(snap.tracking)

        mstate = mission_state(snap)
        if mstate != self._last_phase:
            if mstate == "flying":
                self.log_comms("KSISR 1 launched -> intercepting track 0001")
            elif mstate == "arrived":
                self.log_comms("KSISR 1 arrived at follow point for track 0001")
            elif mstate == "hover":
                self.log_comms("KSISR 1 entered hover")
            self._last_phase = mstate

        if det is not None:
            st = str(det.get("state") or "")
            if st and st != self._last_det_state:
                self.log_comms(f"KSISR 1 optical detector: {st}")
                self._last_det_state = st
