"""gui/main_window.py — main application window connecting Session state to MapCanvas, 3D view, camera, and panels.

Loop: QTimer ~30 Hz -> Session.advance(wall_dt) -> Session.snapshot() -> MapCanvas.show_snapshot.
Tables and status labels refresh at ~4 Hz and only when data versions change to limit Qt view overhead.

Right column defaults to the live Gazebo camera feed; the "Tables" toggle switches to prediction, drone plan,
and measurement log tables. In Gazebo mode, MainWindow launches Gazebo + SITL + ROS 2 with the active scenario
and settings, rendering live ROS telemetry (gui/ros_live.py) while locking parameter panels.
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from dataclasses import replace
from typing import Optional

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QDoubleValidator, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QDockWidget, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSlider, QSplitter, QStackedWidget, QTableView, QTabWidget, QToolBar,
                               QVBoxLayout, QWidget)

from core.behavior import BEHAVIORS
from core.planner_api import APPROACH_SEAMLESS_MODES, auto_cam_tilt_deg, auto_behavior_for_approach, steady_follow_pitch_deg

from . import branding, theme
from .camera_view import CameraHudData, CameraView
from .gazebo_launch import VEHICLES, GazeboOptions, build_launch, gazebo_planner_params
from .gazebo_panel import GazeboPanel
from .mission_bar import MissionBar
from .canvas import MapCanvas, View3DCanvas
from .params import gui_tracker_config
from .panels import DisplayPanel, DronePanel, ManualPanel, ParamPanel, SetupPanel, SourcePanel
from .radar_chart import TerrainAutoLoader
from .radar_tracks import extract_tactical_state
from .session import Session
from .dashboard import MissionDashboard
from .snapshot import FrameSnapshot, dashboard_values
from .tables import LogTableModel, PlanTableModel, PredictionTableModel
from .tactical_panels import TacticalTopPanel

TICK_MS = 33
CAMERA_POLL_MS = 5        # Gazebo camera runs at 60.3 Hz (16.6 ms/frame); poll on a dedicated timer
UI_REFRESH_S = 0.25
APPLY_DEBOUNCE_MS = 250
# Scenarios listed in the GUI Scenario dropdown (additional YAML scenarios remain available via --scenario/tests).
GUI_SCENARIOS = ("straight_long",
                 # Airborne targets (configs/scenarios_air/)
                 "air_approach_glide", "air_intercept_final", "air_weave_in", "air_flyover_orbit",
                 "air_flyover_uturn", "air_glide_weave_goaround", "air_glide_speed_change",
                 # agile 3D maneuvering targets (3D tracking, FOV & ground-clutter stress tests)
                 "air_spiral_dive", "air_popup_dive", "air_slalom_3d")


def _table_view(model, widths=None) -> QTableView:
    """Create a QTableView with fixed interactive column widths (avoids ResizeToContents data() overhead)."""
    v = QTableView()
    v.setModel(model)
    v.setAlternatingRowColors(True)
    v.verticalHeader().setDefaultSectionSize(20)
    v.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
    v.horizontalHeader().setDefaultSectionSize(76)
    for i, wpx in enumerate(widths or []):
        v.setColumnWidth(i, wpx)
    v.setEditTriggers(QTableView.NoEditTriggers)
    return v


class _SelectAllLineEdit(QLineEdit):
    """Select all text on focus/click so typing immediately replaces the previous numeric value."""

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        QTimer.singleShot(0, self.selectAll)

    def mousePressEvent(self, e) -> None:
        had = self.hasFocus()
        super().mousePressEvent(e)
        if not had:
            QTimer.singleShot(0, self.selectAll)


class MainWindow(QMainWindow):
    def __init__(self, session: Session) -> None:
        super().__init__()
        theme.apply(QApplication.instance())             # Apply unified palette, fonts, and stylesheet before creating figures
        self.s = session
        self.setWindowTitle(" — ".join(t for t in (branding.APP_NAME, branding.APP_TAGLINE) if t))
        self.setWindowIcon(branding.app_icon())
        self.resize(1500, 900)
        self.running = False
        self._last_wall = time.perf_counter()
        self._last_ui = 0.0
        self._last_snap: Optional[FrameSnapshot] = None
        self._versions = (-1, -1, -1)
        self.gz_proc = self.gz_link = self.gz_state = None   # Gazebo mode handles (gui/ros_live.py)
        self._gz_stopping: Optional[threading.Thread] = None
        self._gz_last_panel = 0.0
        self._gz_last_cam_log, self._gz_last_n_images = 0.0, 0
        self._gz_draw_ms: list = []
        self.gz_warnings: list = []
        self._gz_go_after = -1.0          # CLI automation (gz_auto): < 0 = manual Let's go
        self._gz_stop_after = 0.0
        self._gz_quit_on_stop = False
        self._gz_ready_t = self._gz_go_t = None
        self._gz_resume_after = -1.0      # Auto-resume delay after arrival pause (wall s); < 0 = manual
        self._mission_accomplished_snap: Optional[FrameSnapshot] = None
        self._gz_accomplished_stop_sent: bool = False
        self._gz_reset_hold()

        # ---- center layout: Left = RADAR / 3D stack | Right = Top (TRACKS, TARGET QUEUE, COMMS, Callout) + Bottom (Camera FOV / Tables)
        self.map = MapCanvas()
        self.map3d = View3DCanvas()
        self.view_tabs = QStackedWidget()
        self.view_tabs.addWidget(self.map)
        self.view_tabs.addWidget(self.map3d)

        self.pred_model, self.plan_model, self.log_model = PredictionTableModel(), PlanTableModel(), LogTableModel()
        tabs = QTabWidget()
        tabs.addTab(self._with_export(_table_view(self.pred_model, [66, 104, 104, 78, 70, 70, 70, 64, 64, 64, 70, 70, 70]), "Export prediction CSV (120 rows)…", self.export_prediction),
                    "Prediction (120 rows)")
        tabs.addTab(self._with_export(_table_view(self.plan_model, [56, 70, 70, 60, 58, 58, 58, 58, 58, 58, 74, 84, 70]), "Export drone plan CSV…", self.export_plan),
                    "Drone plan")
        tabs.addTab(_table_view(self.log_model, [68, 68, 56, 66, 66, 84, 60, 56]), "Measurement log")
        self.tables_tabs = tabs

        self.tactical_top = TacticalTopPanel()
        self.camera = CameraView()
        self.btn_tables = self.map.btn_tables
        self.right_title = QLabel("<b>Drone camera</b>")
        self.right_title.setVisible(False)

        cam_page = QWidget()
        cam_page.setStyleSheet("background:#000000;")
        cpv = QVBoxLayout(cam_page)
        cpv.setContentsMargins(0, 0, 0, 0)
        cpv.setSpacing(0)
        cpv.addWidget(self.camera, 1)
        self.zoom_bar = QWidget()
        self.zoom_bar.setStyleSheet("background:#0a0e14; border-top:1px solid #222b36;")
        self.zoom_bar.setLayout(self._build_zoom())
        cpv.addWidget(self.zoom_bar)

        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(cam_page)
        self.right_stack.addWidget(tabs)

        right_split = QSplitter(Qt.Vertical)
        right_split.addWidget(self.tactical_top)
        right_split.addWidget(self.right_stack)
        right_split.setStretchFactor(0, 4)
        right_split.setStretchFactor(1, 7)
        right_split.setSizes([290, 520])

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.view_tabs)
        split.addWidget(right_split)
        split.setStretchFactor(0, 54)
        split.setStretchFactor(1, 46)
        split.setSizes([810, 690])

        self.dashboard = MissionDashboard()
        self.dashboard.setVisible(False)                  # replaced by tactical top panels + KSISR camera HUD
        central = QWidget()
        cv = QVBoxLayout(central)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        self.header = branding.HeaderBar()
        self.header.setVisible(False)                     # hidden by default to maximize radar & camera height (View -> Header)
        self.mission_bar = MissionBar()
        cv.addWidget(self.header)
        cv.addWidget(split, 1)
        self.setCentralWidget(central)

        # ---- control dock (3 tabs: Mission | Display | Advanced; auto-hides while running to maximize view)
        self.src_panel = SourcePanel([n for n in GUI_SCENARIOS if n in self.s.list_scenarios()])
        self.param_panel, self.drone_panel = ParamPanel(), DronePanel()
        self.disp_panel = DisplayPanel()
        self.manual_panel = ManualPanel(source_panel=self.src_panel)
        self.setup_panel = SetupPanel()
        self.gz_panel = GazeboPanel(target_combo=self.src_panel.cmb_target)

        # Auto Launch & UI options live inside the Mission tab (instead of being pinned at the bottom of the dock)
        self.launch_opts_box = QGroupBox("Launch options")
        lo_lay = QVBoxLayout(self.launch_opts_box)
        lo_lay.setContentsMargins(8, 6, 8, 6)
        lo_lay.setSpacing(4)
        row = QHBoxLayout()
        row.addWidget(QLabel("Auto Launch ≤"))
        self.ed_go_dist = _SelectAllLineEdit("900")
        self.ed_go_dist.setPlaceholderText("off")
        self.ed_go_dist.setValidator(QDoubleValidator(0.0, 1.0e6, 1))
        self.ed_go_dist.setMaximumWidth(70)
        self.ed_go_dist.setToolTip("Horizontal distance from the target (EKF estimate) to Base. KSISR launches automatically when "
                                   "the target comes within it (or right away if it already is, once the EKF tracks the target).\n"
                                   "Empty = KSISR launches only when you press “Launch”.")
        row.addWidget(self.ed_go_dist)
        row.addWidget(QLabel("m of Base"))
        row.addStretch(1)
        lo_lay.addLayout(row)
        self._auto_go_done = False
        self._auto_go_went = False
        opt_row = QHBoxLayout()
        self.chk_autopause = QCheckBox("Auto-pause")
        self.chk_autopause.setChecked(False)
        self.chk_autopause.setToolTip("Pause the simulation (and Gazebo) at the breakpoint; “Resume” then continues.\n"
                                      "Off (default): no pause. Pause / Resume work as usual.")
        self.chk_autohide = QCheckBox("Auto-hide settings")
        self.chk_autohide.setChecked(True)
        self.chk_autohide.setToolTip("Automatically collapse this Settings panel when simulation/Gazebo starts to maximize map & camera.\n"
                                     "Click ‘Settings’ (F2) on the toolbar to reopen at any time.")
        opt_row.addWidget(self.chk_autopause)
        opt_row.addWidget(self.chk_autohide)
        opt_row.addStretch(1)
        lo_lay.addLayout(opt_row)

        mission_body = QWidget()
        mv = QVBoxLayout(mission_body)
        mv.setContentsMargins(4, 4, 4, 4)
        mv.setSpacing(6)
        mv.addWidget(self.gz_panel)
        mv.addWidget(self.src_panel.quick_box)
        mv.addWidget(self.setup_panel)
        if self.drone_panel.approach_box is not None:
            mv.addWidget(self.drone_panel.approach_box)
        mv.addWidget(self.launch_opts_box)
        mv.addWidget(self.setup_panel.origin_box)
        mv.addWidget(self.drone_panel.quick_box)
        mv.addStretch(1)
        self.mission_tab = QScrollArea()
        self.mission_tab.setWidgetResizable(True)
        self.mission_tab.setWidget(mission_body)
        self.mission_tab.setFrameShape(QScrollArea.NoFrame)

        from .algorithms_panel import AlgorithmsPanel
        from .terrain_panel import TerrainPanel
        self.algo_panel = AlgorithmsPanel()
        self.terrain_panel = TerrainPanel(root=self.s.root)
        self._terrain_loader = TerrainAutoLoader(self.s.root, parent=self)
        self.adv_tabs = QTabWidget()
        for w, name in ((self.drone_panel, "Drone Specs"), (self.terrain_panel, "Ground"),
                        (self.algo_panel, "AI Detection"), (self.param_panel, "EKF Tracker"),
                        (self.manual_panel, "Manual")):
            self.adv_tabs.addTab(w, name)

        self.ctrl_tabs = QTabWidget()
        for w, name in ((self.mission_tab, "Mission"), (self.disp_panel, "Display"), (self.adv_tabs, "Advanced")):
            self.ctrl_tabs.addTab(w, name)
        dock_body = QWidget()
        dv = QVBoxLayout(dock_body)
        dv.setContentsMargins(2, 2, 2, 2)
        dv.setSpacing(4)
        dv.addWidget(self.ctrl_tabs, 1)
        self.btn_go = QPushButton("Launch")
        self.btn_go.setIcon(branding.icon("drone", white=True))
        self.btn_go.setIconSize(QSize(20, 20))
        self.btn_go.setToolTip("Launch KSISR interceptor to approach and engage/follow the tracked target")
        self.btn_go.setMinimumHeight(34)
        self.btn_go.setStyleSheet(theme.button_style(theme.ACCENT, "#1d2c40", 13))
        dv.addWidget(self.btn_go)
        self.btn_resume = QPushButton("Resume following")
        self.btn_resume.setIcon(branding.icon("resume", white=True))
        self.btn_resume.setIconSize(QSize(20, 20))
        self.btn_resume.setToolTip("The simulation stopped when the drone reached the follow point; keep following the predicted target")
        self.btn_resume.setMinimumHeight(32)
        self.btn_resume.setStyleSheet(theme.button_style(theme.SUCCESS, "#1c3326", 13))
        self.btn_resume.setEnabled(False)
        self.btn_resume.setVisible(False)
        dv.addWidget(self.btn_resume)
        dock = QDockWidget("Settings", self)
        dock.setWidget(dock_body)
        dock.setMinimumWidth(320)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)
        self.dock = dock
        self._dock_auto_hidden = False
        self._last_flash = ""

        self._build_transport()
        self._build_menu()
        self._connect()

        self.tick_timer = QTimer(self)
        self.tick_timer.setTimerType(Qt.PreciseTimer)
        self.tick_timer.timeout.connect(self._tick)
        self.tick_timer.start(TICK_MS)
        self.cam_timer = QTimer(self)                     # Poll new Gazebo camera frames into CameraView
        self.cam_timer.setTimerType(Qt.PreciseTimer)
        self.cam_timer.timeout.connect(self._cam_tick)
        self.cam_timer.start(CAMERA_POLL_MS)
        self.apply_timer = QTimer(self)
        self.apply_timer.setSingleShot(True)
        self.apply_timer.timeout.connect(self._apply_pending)
        self._refresh_all_panels()
        from .ros_live import ros_available
        self._ros_missing = ros_available()
        if self._ros_missing:
            self.gz_panel.set_unavailable(self._ros_missing)

    # ================================================================== UI setup
    def show_tables(self, on: bool) -> None:
        self.right_stack.setCurrentIndex(1 if on else 0)
        self.right_title.setText("<b>Tables</b>" if on else "<b>Drone camera</b>")
        self.map.set_tables_checked(on)
        self._sync_zoom_visibility()
        if on and self._last_snap is not None:
            self._versions = (-1, -1, -1)
            self._refresh_ui(self._last_snap)

    def show_gazebo_tab(self) -> None:
        """Select the Mission tab (which contains Gazebo launch controls)."""
        self.ctrl_tabs.setCurrentWidget(self.mission_tab)

    def _effective_after_approach(self) -> str:
        auto_beh = auto_behavior_for_approach(self.s.settings.planner.effective_approach_mode)
        return auto_beh if auto_beh is not None else self.s.settings.after_approach

    def _zoom_disabled_for_mode(self) -> bool:
        """Zoom bar is unused by DI_v1 and LAST_PHASE intercept modes (DnB / UtI)."""
        return (
            self.s.settings.planner.effective_approach_mode == "direct_intcptv_1"
            or self._effective_after_approach() == "last_phase"
        )

    def _sync_zoom_visibility(self) -> None:
        """Show the camera Zoom bar only when camera is visible and a Follow-and-film recon mode is active."""
        show = (not self.btn_tables.isChecked()) and (not self._zoom_disabled_for_mode())
        self.zoom_bar.setVisible(show)

    def _toggle_settings_dock(self, checked: bool) -> None:
        self._dock_auto_hidden = False
        self.dock.setVisible(checked)

    def _auto_hide_settings_if_enabled(self) -> None:
        if self.chk_autohide.isChecked() and self.dock.isVisible():
            self._dock_auto_hidden = True
            self.dock.hide()

    def _restore_auto_hidden_settings(self) -> None:
        if self._dock_auto_hidden:
            self._dock_auto_hidden = False
            self.dock.show()

    def _with_export(self, view: QTableView, text: str, slot) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(view, 1)
        b = QPushButton(text)
        b.clicked.connect(slot)
        lay.addWidget(b)
        return w

    def _build_transport(self) -> None:
        tb = QToolBar("Transport")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setIconSize(QSize(16, 16))
        self.addToolBar(Qt.TopToolBarArea, tb)
        self.act_settings = QAction(branding.icon("settings", white=True), "Settings", self)
        self.act_settings.setCheckable(True)
        self.act_settings.setChecked(True)
        self.act_settings.setShortcut(QKeySequence("F2"))
        self.act_settings.setToolTip("Show or hide the Settings side panel (F2)")
        self.act_settings.triggered.connect(self._toggle_settings_dock)
        self.dock.visibilityChanged.connect(self.act_settings.setChecked)
        tb.addAction(self.act_settings)
        tb.addSeparator()

        self.act_start = QAction(branding.icon("play", white=True), "Start", self)
        self.act_start.setShortcut(QKeySequence("Space"))
        self.act_start.setToolTip("Start Gazebo simulation (or resume if Gazebo is paused)")
        self.act_pause = QAction(branding.icon("pause", white=True), "Pause", self)
        self.act_reset = QAction(branding.icon("reset", white=True), "Reset", self)
        self.act_start.triggered.connect(self._on_start_clicked)
        self.act_pause.triggered.connect(self.pause)
        self.act_reset.triggered.connect(self.reset)
        for a in (self.act_start, self.act_pause, self.act_reset):
            tb.addAction(a)
        tb.addSeparator()
        self.act_go = QAction(branding.icon("drone", white=True), "Launch", self)
        self.act_go.setToolTip("Launch KSISR interceptor to approach and engage/follow the tracked target")
        self.act_go.triggered.connect(self.lets_go)
        tb.addAction(self.act_go)
        w = tb.widgetForAction(self.act_go)
        if w is not None:
            w.setStyleSheet(f"QToolButton{{font-weight:700; color:white; background:{theme.ACCENT}; border-radius:4px; padding:3px 10px}}"
                            "QToolButton:disabled{background:#1d2c40; color:#6d7b8c}")
        self.act_resume = QAction(branding.icon("resume", white=True), "Resume", self)
        self.act_resume.setToolTip("Keep following after the stop at the follow point")
        self.act_resume.setEnabled(False)
        self.act_resume.triggered.connect(self.resume_following)
        tb.addAction(self.act_resume)
        self.act_stop_gz = QAction(branding.icon("stop", white=True), "Stop Gazebo", self)
        self.act_stop_gz.setToolTip("Stop the running Gazebo + SITL + ROS 2 simulation")
        self.act_stop_gz.setVisible(False)
        self.act_stop_gz.triggered.connect(self.stop_gazebo)
        tb.addAction(self.act_stop_gz)
        w_stop = tb.widgetForAction(self.act_stop_gz)
        if w_stop is not None:
            w_stop.setStyleSheet(f"QToolButton{{font-weight:700; color:white; background:{theme.DANGER}; border-radius:4px; padding:3px 10px}}"
                                 "QToolButton:disabled{background:#472226; color:#8b98a8}")
        tb.addSeparator()
        tb.addWidget(self.mission_bar)
        self._sim_only_actions = [self.act_reset]

    def _build_menu(self) -> None:
        m = self.menuBar().addMenu("&File")
        for text, slot, key in (("Load measurement CSV…", self.open_meas, None), ("Load truth CSV…", self.open_truth, None),
                                ("Load dataset (_meta.json)…", self.open_dataset, None),
                                ("Export prediction CSV…", self.export_prediction, QKeySequence("Ctrl+E")),
                                ("Export plan CSV…", self.export_plan, None), ("Save current view as PNG…", self.save_png, None),
                                ("Quit", self.close, QKeySequence("Ctrl+Q"))):
            a = QAction(text, self)
            if key:
                a.setShortcut(key)
            a.triggered.connect(slot)
            m.addAction(a)
        v = self.menuBar().addMenu("&View")
        v.addAction(self.dock.toggleViewAction())
        self.act_header = QAction("Header (logos)", self)
        self.act_header.setCheckable(True)
        self.act_header.setChecked(False)
        self.act_header.toggled.connect(self.header.setVisible)
        v.addAction(self.act_header)
        h = self.menuBar().addMenu("&Help")
        self.act_about = QAction(branding.icon("info", white=True), f"About {branding.APP_NAME}…", self)
        self.act_about.triggered.connect(self.show_about)
        h.addAction(self.act_about)

    def about_dialog(self) -> "branding.AboutDialog":
        st = getattr(self.s.planner, "solver_status", None)
        return branding.AboutDialog(self, st() if st else type(self.s.planner).__name__)

    def show_about(self) -> None:
        self.about_dialog().exec()

    def flash(self, msg: str, ms: int = 5000) -> None:
        self._last_flash = msg

    def _connect(self) -> None:
        sp = self.src_panel
        sp.scenarioRequested.connect(self.load_scenario)
        sp.openMeas.connect(self.open_meas)
        sp.openTruth.connect(self.open_truth)
        sp.openDataset.connect(self.open_dataset)
        sp.manualRequested.connect(self.use_manual)
        sp.udpRequested.connect(self.use_udp)
        sp.pickLinkYaml.connect(self.pick_link_yaml)
        self.param_panel.paramChanged.connect(self._param)
        self.param_panel.resetRequested.connect(self.reload_tracker_yaml)
        self.drone_panel.paramChanged.connect(self._param)
        self.drone_panel.presetRequested.connect(self.apply_preset)
        self.drone_panel.autoCamChanged.connect(lambda on: self._param("auto_cam_tilt", bool(on)))
        self.drone_panel.gimbalChanged.connect(lambda on: self._param("planner.cam_gimbal", bool(on)))
        self.drone_panel.approachChanged.connect(lambda mode: self._param("planner.approach_mode", str(mode)))
        self.chk_autopause.toggled.connect(lambda on: self._param("stop_at_arrival", bool(on)))
        su = self.setup_panel
        su.originApply.connect(self.apply_origin)
        su.originSave.connect(self.save_origin)
        su.targetApply.connect(self.apply_target)
        self.btn_go.clicked.connect(self.lets_go)
        self.btn_resume.clicked.connect(self.resume_following)
        self.disp_panel.optionsChanged.connect(self._display_options)
        self.disp_panel.optionsChanged.connect(self.map.set_options)
        self.disp_panel.optionsChanged.connect(self.map3d.set_options)
        self.view_tabs.currentChanged.connect(lambda _i: self._push_3d(force=True))
        self.map.mode3DRequested.connect(lambda: self.view_tabs.setCurrentWidget(self.map3d))
        self.map3d.modeRadarRequested.connect(lambda: self.view_tabs.setCurrentWidget(self.map))
        self.map.tablesToggled.connect(self.show_tables)
        self.map.trackSelected.connect(self.tactical_top.select_track)
        self.tactical_top.trackSelected.connect(self.map.select_track)
        self.tactical_top.queueTargetSelected.connect(self._on_queue_target_selected)
        self.terrain_panel.terrainChanged.connect(self._on_terrain_changed)
        self.map.chartMissing.connect(self._on_chart_missing)
        self._terrain_loader.downloadStarted.connect(self._on_terrain_download_started)
        self._terrain_loader.downloadFinished.connect(self._on_terrain_download_finished)
        self.disp_panel.viewModeRequested.connect(self.map.set_view_mode)
        self.map.viewModeChanged.connect(self.disp_panel.set_view_mode)
        self.gz_panel.startRequested.connect(self.start_gazebo)
        self.gz_panel.stopRequested.connect(self.stop_gazebo)
        mp = self.manual_panel
        mp.submitRequested.connect(self.submit_manual)
        mp.fillRequested.connect(self.fill_manual)
        mp.clearRequested.connect(lambda: self.use_manual(ask=False))

    # ================================================================== playback control
    @property
    def gz_mode(self) -> bool:
        return self.gz_state is not None

    def _on_start_clicked(self) -> None:
        """Toolbar Start button: launches Gazebo (same as Start Gazebo), or resumes if Gazebo is already paused."""
        if self.gz_mode:
            self.start()
            return
        self.start_gazebo(self.gz_panel.options())

    def start(self) -> None:
        if self.gz_mode:                                  # Gazebo: Start resumes from user/finished pause
            if self._gz_hold in ("user", "finished"):
                self.resume_following()
            return
        if self.s.finished:
            self.reset()
        self._mission_accomplished_snap = None
        self.camera.set_signal_lost(False)
        self.running = True
        self._last_wall = time.perf_counter()
        self._auto_hide_settings_if_enabled()

    def pause(self) -> None:
        if self.gz_mode:                                  # Gazebo: pause world -> lockstep SITL and ROS /clock pause together
            if self._gz_hold is None:
                self._gz_hold = "user"
                self._gz_world_pause(True)
                self.flash("Gazebo paused — press Resume (or Start) to continue", 8000)
                print("[gui] pause (user)", flush=True)
            return
        self.running = False

    def lets_go(self) -> None:
        if self.gz_mode:
            st_phase = self.gz_state.status.get("phase") if self.gz_state is not None else None
            if st_phase in ("go", "hover"):
                self._auto_go_done = True
                return
            self._auto_go_done = True
            self._auto_go_went = False
            if self._gz_go_t is None:                     # reference timestamp for --gz-stop-after
                self._gz_go_t = time.perf_counter()
            try:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                msg = self.gz_link.go()
            except RuntimeError as e:
                if "already" in str(e).lower():
                    return
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Error", f"{type(e).__name__}: {e}")
                return
            except Exception as e:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, "Error", f"{type(e).__name__}: {e}")
                return
            finally:
                if QApplication.overrideCursor() is not None:
                    QApplication.restoreOverrideCursor()
            if msg:
                self.flash(f"Gazebo: {msg}", 8000)
            return
        if self.s.phase != "tracking":
            self._auto_go_done = True
            return
        self._auto_go_done = True
        self._auto_go_went = False
        msg = self._guard(self.s.lets_go)
        if msg:
            self.flash(msg, 8000)
            if not self.running and not self.s.finished:
                self.start()
            self._draw(force_ui=True)

    def resume_following(self) -> None:
        """Resume simulation after an arrival pause, user pause, or GZ_RESUME_EXTRA_S timeout."""
        if self.gz_mode:
            if self._gz_hold == "arrival":
                self._gz_hold, self._gz_released = None, True
                self._gz_resume_sim_t = self.gz_state.t_now
                self._gz_begin_behavior()
                self._gz_world_pause(False)
                lim = self.GZ_RESUME_EXTRA_S
                self.flash(f"Resumed: following for {lim:.0f} s more, then the simulation stops" if lim > 0
                           else "Resumed: following the predicted target (no automatic stop; Pause / Stop by hand)", 8000)
                print("[gui] resume following", flush=True)
            elif self._gz_hold in ("user", "finished"):
                if self._gz_hold == "finished":           # After extra follow window: resume without auto-stopping again
                    self._gz_resume_sim_t = math.inf
                self._gz_hold = None
                self._gz_world_pause(False)
                self.flash("Gazebo resumed", 5000)
                print("[gui] resume (user)", flush=True)
            return
        if not self.s.arrived:                            # Internal sim: Resume after Pause acts like Start
            if not self.running and not self.s.finished:
                self.start()
                self._draw(force_ui=True)
            return
        msg = self._guard(self.s.resume_after_arrival)
        if msg:
            self.flash(msg, 6000)
            if not self.s.finished:
                self.start()
            self._draw(force_ui=True)

    def reset(self) -> None:
        if self.gz_mode:
            return
        self.running = False
        self._auto_go_done = False
        self._auto_go_went = False
        self._mission_accomplished_snap = None
        self._gz_accomplished_stop_sent = False
        self.camera.set_signal_lost(False)
        self.s.reset()
        self.tactical_top.clear_comms()
        self.map.renderer.reset_view()
        self.map3d.renderer.reset_view()
        self.disp_panel.set_view_mode("fit")
        self._draw(force_ui=True)

    # ================================================================== tick
    def _tick(self) -> None:
        if self.gz_mode or self._gz_stopping is not None:
            self._gz_tick()
            return
        now = time.perf_counter()
        wall_dt = min(now - self._last_wall, 0.1)
        self._last_wall = now
        if self.running:
            self.s.advance(wall_dt)
            if self.s.finished:
                self.running = False
            self._draw()
            self._auto_go_step(self._last_snap)
        elif self._last_snap is None:
            self._draw(force_ui=True)

    def _draw(self, force_ui: bool = False) -> None:
        if self.gz_mode:
            snap = self.gz_state.snapshot()
            snap.arrived = self._gz_hold == "arrival"
            snap.finished = self._gz_hold == "finished" or snap.mission_accomplished
        elif self._mission_accomplished_snap is not None:
            snap = self._mission_accomplished_snap
        else:
            snap = self.s.snapshot()
        self._last_snap = snap
        if snap.mission_accomplished:
            self.camera.set_signal_lost(True, reason="TARGET 0001 NEUTRALIZED", accomplished=True)
        elif snap.target_impacted:
            self.camera.set_signal_lost(
                True, reason=f"KSISR {self.camera.ksisr_index} FOV DISCONNECTED", accomplished=False
            )
        self.dashboard.update_values(dashboard_values(snap))
        self.mission_bar.update_from(snap)
        self.map.show_snapshot(snap)
        self._update_camera_hud(snap)
        self._push_3d()
        now = time.perf_counter()
        if force_ui or now - self._last_ui >= UI_REFRESH_S:
            self._last_ui = now
            self._refresh_ui(snap)

    def _on_queue_target_selected(self, track_id: str, ksisr_index: int) -> None:
        self.map.select_track(track_id)
        self.camera.set_ksisr_index(ksisr_index)

    def _update_camera_hud(self, snap: FrameSnapshot) -> None:
        alt_m = vel_kmh = acc_g = acc_fwd_g = acc_right_g = lat_deg = lon_deg = math.nan
        if snap.drone_pos is not None and np.all(np.isfinite(snap.drone_pos[:3])):
            alt_m = float(snap.drone_pos[2])
            try:
                lat_deg, lon_deg, _ = self.s.frame.enu_to_geodetic(snap.drone_pos)
                lat_deg, lon_deg = float(lat_deg), float(lon_deg)
            except Exception:
                pass
        if snap.drone_vel is not None and np.all(np.isfinite(snap.drone_vel[:3])):
            vel_kmh = 3.6 * float(np.linalg.norm(snap.drone_vel))
        if snap.drone_acc is not None and np.all(np.isfinite(snap.drone_acc[:3])):
            g0 = 9.80665
            a = np.asarray(snap.drone_acc[:3], dtype=float)
            acc_g = float(np.linalg.norm(a)) / g0
            if math.isfinite(snap.drone_yaw):
                cy, sy = math.cos(snap.drone_yaw), math.sin(snap.drone_yaw)
                acc_fwd_g = float(a[0] * cy + a[1] * sy) / g0
                acc_right_g = float(a[0] * sy - a[1] * cy) / g0
            else:
                acc_fwd_g = acc_right_g = 0.0
        self.camera.set_hud(CameraHudData(
            ksisr_index=self.camera.ksisr_index,
            alt_agl_m=alt_m,
            vel_kmh=vel_kmh,
            acc_g=acc_g,
            acc_fwd_g=acc_fwd_g,
            acc_right_g=acc_right_g,
            throttle_pct=snap.drone_throttle_pct,
            roll_deg=math.degrees(snap.drone_roll_rad),
            pitch_deg=math.degrees(snap.drone_pitch_rad),
            lat_deg=lat_deg,
            lon_deg=lon_deg,
        ))

    def _push_3d(self, force: bool = False) -> None:
        """Render the 3D view only when its tab is active (throttled ~12 Hz; forced immediately on tab switch)."""
        if self.view_tabs.currentWidget() is self.map3d and self._last_snap is not None:
            self.map3d.show_snapshot(self._last_snap, force=force)

    def _refresh_ui(self, s: FrameSnapshot) -> None:
        v = (s.pred_version, s.plan_version, s.log_version)
        if v[0] != self._versions[0]:
            self.pred_model.set_table(s.table)
        if v[1] != self._versions[1]:
            self.plan_model.set_plan(s.plan)
        if v[2] != self._versions[2]:
            self.log_model.set_events(s.recent_events)
        self._versions = v
        tracks, queue = extract_tactical_state(s)
        det = self.gz_state.latest_detection() if self.gz_state is not None else None
        self.tactical_top.update_state(tracks, queue, s, det)
        can_go = s.phase == "tracking" and s.tracking
        label = {"tracking": "Launch", "go": "Flying…", "hover": "Hovering"}.get(s.phase, "Launch")
        self.act_go.setEnabled(can_go)
        self.act_go.setText(label)
        self.btn_go.setEnabled(can_go)
        self.btn_go.setText(label)
        if self.gz_mode:                                  # Resume is enabled whenever Gazebo is paused for any reason
            paused = getattr(self, "_gz_hold", None) is not None
        else:
            paused = s.arrived or (not self.running and not s.finished and s.t_now_s > s.t0_s + 1e-9)
        at_bp = s.arrived or (self.gz_mode and getattr(self, "_gz_hold", None) == "arrival")
        nxt = "LAST_PHASE" if self._effective_after_approach() == "last_phase" else "following"
        rlabel = f"Resume → {nxt}" if at_bp else "Resume"
        for wdg in (self.act_resume, self.btn_resume):
            wdg.setEnabled(paused)
            wdg.setText(rlabel)
        self.btn_resume.setVisible(paused)
        self.param_panel.set_modes(s.active_model, s.model_probs, frozen=s.phase != "tracking")
        self._update_solver_label()

    # ================================================================== parameters
    def _param(self, path: str, value) -> None:
        try:
            self.s.set_param(path, value)
        except Exception as e:                              # Rejected by dataclass validation
            QMessageBox.warning(self, "Invalid parameter", f"{path} = {value}\n{e}")
            self._refresh_all_panels()
            return
        if path in ("after_approach", "planner.approach_mode"):
            self._sync_breakpoint_controls()
            if self.gz_link is not None:
                if self._zoom_disabled_for_mode():
                    self.gz_link.set_zoom(-1.0)
                else:
                    self._send_zoom()
        if path == "cam_focal_ff_mm":                     # Refresh derived read-only FOV fields
            self.drone_panel.load(self.s.get_param)
        if path.startswith("planner.") or path in ("auto_cam_tilt", "cam_focal_ff_mm"):
            self._sync_auto_cam()
        self.apply_timer.start(APPLY_DEBOUNCE_MS)

    def _sync_auto_cam(self) -> None:
        """Sync camera pitch widget and info label after target speed or drone parameter changes."""
        st = self.s.settings
        for spec, sb in self.drone_panel._rows:
            if spec.path == "planner.cam_tilt_deg":
                sb.blockSignals(True)
                sb.setValue(spec.scale * st.planner.cam_tilt_deg)
                sb.blockSignals(False)
        self.drone_panel.set_gimbal(st.planner.cam_gimbal)
        self.drone_panel.set_approach(st.planner.effective_approach_mode)
        v = st.target.v_max_mps
        ref = "horizon (gimbal)" if st.planner.cam_gimbal else "body x axis (fixed camera)"
        if not st.auto_cam_tilt:
            self.drone_panel.set_auto_cam(False, f"manual pitch vs. {ref} (tick ‘auto’ to compute it from the target speed)")
            return
        th = steady_follow_pitch_deg(v, st.planner)
        if st.planner.cam_gimbal:
            self.drone_panel.set_auto_cam(True, f"gimbal: camera {-st.planner.cam_tilt_deg:+.1f}° vs. horizon = line of sight "
                                                f"to the target (follow offset); drone nose-down θ ≈ {th:.1f}° at {v:g} m/s "
                                                "is cancelled by the gimbal")
            return
        gz = []
        for veh in VEHICLES:
            try:
                p = gazebo_planner_params(st.planner, True, veh, self.s.target_start_enu()[2])
                gz.append(f"{veh} {-auto_cam_tilt_deg(v, p):+.1f}°")
            except Exception:                                    # noqa: BLE001 — informational display only
                pass
        self.drone_panel.set_auto_cam(True, f"target {v:g} m/s: drone nose-down θ ≈ {th:.1f}° -> camera "
                                            f"{-st.planner.cam_tilt_deg:+.1f}°. Gazebo (at Start): " + ", ".join(gz))

    def _apply_pending(self) -> None:
        if self.s.apply_pending():
            self._draw(force_ui=True)

    def reload_tracker_yaml(self) -> None:
        self.s.set_tracker_config(gui_tracker_config(self.s.root))
        self._refresh_all_panels()
        self.apply_timer.start(APPLY_DEBOUNCE_MS)

    def _sync_breakpoint_controls(self) -> None:
        st = self.s.settings
        auto_beh = auto_behavior_for_approach(st.planner.effective_approach_mode)
        managed = auto_beh is not None
        self.chk_autopause.blockSignals(True)
        self.chk_autopause.setChecked(False if managed else bool(st.stop_at_arrival))
        self.chk_autopause.setEnabled(not managed)
        self.chk_autopause.blockSignals(False)
        self._sync_zoom_visibility()

    def _refresh_all_panels(self) -> None:
        self._sync_breakpoint_controls()
        self.param_panel.load(self.s.get_param)
        self.drone_panel.load(self.s.get_param)
        self._sync_auto_cam()
        self._update_solver_label()
        self.setup_panel.load(self.s.frame, self.s.settings.target)
        if self.s._scenario is not None:
            self.src_panel.set_scenario(self.s._scenario[0].stem, self.s._scenario[1])
        self.map.set_geo_from_frame(self.s.frame)
        self.map3d.set_geo_from_frame(self.s.frame)
        self.disp_panel.set_truth_available(self.s.truth is not None)
        self.src_panel.set_source_name(self.s.source.name if self.s.source else "—")
        self._draw(force_ui=True)

    # ================================================================== source loading
    def _loaded(self, msg: str) -> None:
        self.running = False
        self._auto_go_done = False
        self._auto_go_went = False
        self._mission_accomplished_snap = None
        self._gz_accomplished_stop_sent = False
        self.camera.set_signal_lost(False)
        self.tactical_top.clear_comms()
        self.map.set_terrain_spec(self.terrain_panel.terrain_spec())
        self.map.renderer.reset_view()
        self.map3d.renderer.reset_view()
        self.disp_panel.set_view_mode("fit")
        self._refresh_all_panels()
        self.src_panel.set_source_name(self.s.source.name, msg)
        self.flash(msg, 8000)

    def _guard(self, fn, *a):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return fn(*a)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Error", f"{type(e).__name__}: {e}")
            return None
        finally:
            while QApplication.overrideCursor() is not None:
                QApplication.restoreOverrideCursor()

    # ================================================================== Origin / terrain auto-load / target / drone
    def _maybe_auto_load_map(self, spec: str, lat: float, lon: float) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        self._terrain_loader.ensure_map(spec, lat, lon, "google")

    def _on_terrain_changed(self, spec: str) -> None:
        self.map.set_terrain_spec(spec)
        if spec.startswith("sat:"):
            lat, lon = self.terrain_panel.selected_latlon()
            self._maybe_auto_load_map(spec, lat, lon)

    def _on_chart_missing(self, spec: str) -> None:
        if spec.startswith("proc:"):
            return
        if spec.startswith("sat:"):
            lat, lon = self.terrain_panel.selected_latlon()
        else:
            o = self.s.frame.origin
            lat, lon = o.lat_deg, o.lon_deg
        self._maybe_auto_load_map(spec or "sat:google", lat, lon)

    def _on_terrain_download_started(self, _spec: str, lat: float, lon: float) -> None:
        self.terrain_panel.set_map_status(
            f"<small>Downloading 5 km Google Satellite map for ({lat:.5f}, {lon:.5f})…</small>"
        )
        self.flash(f"Downloading 5 km Google Satellite map for ({lat:.5f}, {lon:.5f}) in background…", 10000)

    def _on_terrain_download_finished(self, _spec: str, ok: bool, msg: str) -> None:
        self.terrain_panel.set_map_status(f"<small>{msg}</small>")
        self.flash(msg, 10000)
        if ok:
            self.map.set_terrain_spec(self.terrain_panel.terrain_spec(), force=True)

    def apply_origin(self, lat: float, lon: float, alt: float) -> None:
        msg = self._guard(self.s.set_origin, lat, lon, alt)
        if msg:
            self.terrain_panel.set_base_gps(lat, lon)
            self._loaded(msg)
            self._maybe_auto_load_map(self.terrain_panel.terrain_spec() or "sat:google", lat, lon)

    def save_origin(self) -> None:
        p = self._guard(self.s.save_origin)
        if p:
            self.flash(f"Origin saved to {p}")

    def apply_target(self, kw: dict) -> None:
        msg = self._guard(lambda: self.s.set_target(**kw))
        if msg:
            self._sync_auto_cam()
            self._loaded(msg)
            self.apply_timer.start(APPLY_DEBOUNCE_MS)

    def _update_solver_label(self) -> None:
        st = getattr(self.s.planner, "solver_status", None)
        self.drone_panel.set_solver(st() if st else type(self.s.planner).__name__)

    def apply_preset(self, name: str) -> None:
        if self._guard(lambda: self.s.apply_planner_preset(name) or True):
            self._refresh_all_panels()
            self.apply_timer.start(APPLY_DEBOUNCE_MS)
            self.flash(f"Drone preset ‘{name}’ applied")

    def _display_options(self, o) -> None:
        """Truncate displayed drone plan at the same horizon as prediction uncertainty ('Draw uncertainty up to')."""
        self.s.display_horizon_s = float(o.unc_horizon_s)
        self._draw(force_ui=True)

    def load_scenario(self, name: str, seed: int) -> None:
        msg = self._guard(self.s.load_scenario, self.s.list_scenarios()[name], seed)
        if msg:
            self._loaded(msg)

    def pick_link_yaml(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Link configuration", str(self.s.root / "configs"), "YAML (*.yaml *.yml)")
        if p:
            self.s.link_cfg_path = Path(p)
            self.flash(f"Link config: {p} (applied on the next ‘Generate & load scenario’)", 6000)

    def open_meas(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "BS measurement CSV", str(self.s.root / "data"), "CSV (*.csv)")
        if not p:
            return
        msg = self._guard(self.s.load_meas_csv, Path(p))
        if msg:
            far = self.s.check_origin()
            if far > 20_000 and self.s.truth is None:
                r = QMessageBox.question(self, "Origin far from data",
                                         f"The measurements are {far / 1000:.1f} km from the Origin (configs/origin.json).\n"
                                         "Set Origin = first measurement? (There must be a single Origin for the code, Gazebo and SITL.)")
                if r == QMessageBox.Yes:
                    self.s.recenter_origin_on_first_measurement()
                    msg += " | Origin ← first measurement"
            elif far > 20_000:
                QMessageBox.warning(self, "Origin far from data", f"The measurements are {far / 1000:.1f} km from the Origin — check Origin/datum.")
            self._loaded(msg)

    def open_truth(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Ground-truth CSV", str(self.s.root / "data"), "CSV (*.csv)")
        if p:
            msg = self._guard(self.s.load_truth_csv_only, Path(p))
            if msg:
                self._loaded(msg)

    def open_dataset(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Dataset", str(self.s.root / "data"), "Metadata (*_meta.json)")
        if p:
            msg = self._guard(self.s.load_dataset, Path(p))
            if msg:
                self._loaded(msg)

    def use_manual(self, ask: bool = True) -> None:
        if ask and self.s.source is not None and not self.s.is_manual:
            if QMessageBox.question(self, "Manual", "Switch to the manual source? The current session will be reset.") != QMessageBox.Yes:
                return
        self.s.use_manual(self.manual_panel.clock.currentText())
        self._loaded("Manual source: add measurements in Advanced → Manual (the clock runs when you press Start)")
        self.ctrl_tabs.setCurrentWidget(self.adv_tabs)
        self.adv_tabs.setCurrentWidget(self.manual_panel)
        self.dock.show()

    def use_udp(self, host: str, port: int) -> None:
        msg = self._guard(self.s.use_udp, host, port, self.manual_panel.clock.currentText())
        if msg:
            self._loaded(msg)
            self.start()

    # ================================================================== manual input
    def submit_manual(self) -> None:
        if not self.s.is_manual:
            self.use_manual()
            if not self.s.is_manual:
                return
        try:
            m = self.manual_panel.build_measurement(self.s.frame)
        except ValueError as e:
            QMessageBox.warning(self, "Invalid measurement", str(e))
            return
        self.s.push_manual(m)
        self.manual_panel.advance_time()
        self._draw(force_ui=True)

    def fill_manual(self) -> None:
        est = self.s.estimate()
        if est is None:
            self.flash("No estimate yet (need at least one measurement with velocity, or two positions)", 4000)
            return
        self.manual_panel.fill_enu(self.s.t_now, *est.p_enu, *est.v_enu)

    # ================================================================== export
    def export_prediction(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export prediction", "pred.csv", "CSV (*.csv)")
        if p:
            try:
                self.s.export_prediction(Path(p))
                self.flash(f"Wrote {p}", 5000)
            except Exception as e:
                QMessageBox.warning(self, "Export failed", str(e))

    def export_plan(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export plan", "plan.csv", "CSV (*.csv)")
        if p:
            try:
                self.s.export_plan(Path(p))
                self.flash(f"Wrote {p}", 5000)
            except Exception as e:
                QMessageBox.warning(self, "Export failed", str(e))

    def save_png(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Save image", "map.png", "PNG (*.png)")
        if p:
            (self.map3d if self.view_tabs.currentWidget() is self.map3d else self.map).save_png(p)

    # ================================================================== Gazebo + SITL (ROS 2)
    def start_gazebo(self, opts: GazeboOptions) -> None:
        if self.gz_mode or self._gz_stopping is not None:
            return
        if self._ros_missing:
            QMessageBox.warning(self, "Gazebo", "ROS 2 is not available — start the GUI with scripts/run_gui.sh")
            return
        if self.s._scenario is None:
            QMessageBox.warning(self, "Gazebo", "Load a simulated scenario first (Mission tab -> Scenario -> Load).")
            return
        import subprocess
        if subprocess.run(["pgrep", "-f", "build/sitl/bin/[a]rducopter"], capture_output=True).returncode == 0:
            QMessageBox.warning(self, "Gazebo", "Another ArduPilot SITL is already running (ports 5760/14550 busy). Stop it first.")
            return
        if not self._apply_pending_setup():
            return
        path, seed = self.s._scenario
        opts = replace(opts, target=self.src_panel.target_model())      # Target visual model from Source/Mission
        try:                                                             # Detector weights: Advanced -> AI Detection
            opts = replace(opts, detect_model=self.algo_panel.detect_model())
        except ValueError as e:
            QMessageBox.warning(self, "Gazebo", str(e))
            return
        opts = replace(opts, terrain=self.terrain_panel.terrain_spec(),          # Ground profile: Advanced -> Ground
                       terrain_key=self.terrain_panel.api_key())
        plan = self._guard(build_launch, self.s.root, self.s.settings, self.s.frame, path, int(seed or 0),
                           self.s.link_cfg_path, self.s.target_start_enu(), opts)
        if plan is None:
            return
        from .ros_live import LiveState, RosLink, StackProcess
        self.running = False
        try:
            self.gz_proc = StackProcess(plan.argv, plan.env, self.s.root)
            state = LiveState(self.s.frame, plan.planner, path.stem)
            self.gz_link = RosLink(state)
        except Exception as e:                                # noqa: BLE001
            if self.gz_proc is not None:
                self.gz_proc.stop()
            self.gz_proc = self.gz_link = None
            QMessageBox.critical(self, "Gazebo", f"{type(e).__name__}: {e}")
            return
        self.gz_state = state
        self._gz_last_cam_log, self._gz_last_n_images = 0.0, 0
        self._zoom_reset(True)
        if self._zoom_disabled_for_mode():
            # Disable zoom distance shrinking for DI_v1 and LAST_PHASE (DnB/UtI) modes.
            self.gz_link.set_zoom(-1.0)
        else:
            self._send_zoom()                  # Follow and film (camera) tracks the Zoom slider % from launch
        self._gz_plan = plan
        self._auto_go_done = False
        self._auto_go_went = False
        self._mission_accomplished_snap = None
        self._gz_accomplished_stop_sent = False
        self._gz_ready_t = self._gz_go_t = None
        self._gz_reset_hold()
        self._set_gz_locked(True)
        self._auto_hide_settings_if_enabled()
        self.btn_tables.setChecked(False)
        self.tactical_top.clear_comms()
        self.map.set_terrain_spec(opts.terrain)
        self.camera.clear("Waiting for the Gazebo camera…\n(Gazebo + SITL start in ~20 s; the drone takes off, then the target "
                          "starts and the EKF initialises; press “Launch” when ready)")
        self.map.renderer.reset_view()
        self.map3d.renderer.reset_view()
        self.disp_panel.set_view_mode("fit")
        msg = f"Gazebo started: {path.stem} (seed {seed}), log {plan.log_dir}"
        if plan.warnings:                                  # Avoid modal dialogs that block GUI loop during startup
            msg += " | WARNING: " + "; ".join(plan.warnings)
        self.gz_warnings = list(plan.warnings)
        if plan.notes:
            msg += " | " + "; ".join(plan.notes)
        self.flash(msg, 15000)

    # ---- arrival hold: pause Gazebo world so lockstep SITL and ROS /clock pause together
    # Extra sim time [s] to follow after "Resume following" before auto-pausing (FINISHED).
    # 0.0 (default) = no automatic stop; override via CLI: python -m gui.app --gz-follow-s 10
    GZ_RESUME_EXTRA_S = 0.0

    def _gz_reset_hold(self) -> None:
        self._gz_hold = None              # None | "arrival" (awaiting Resume) | "user" (Pause) | "finished" (extra time elapsed)
        self._gz_released = False
        self._gz_resume_sim_t = math.nan
        self._gz_hold_wall = math.nan
        self._gz_pause_thread: Optional[threading.Thread] = None

    def _gz_world_pause(self, pause: bool) -> None:
        """Pause/resume the 'chase' Gazebo world via gz service in a background thread (~0.2-1 s CLI latency)."""
        import subprocess
        env = dict(os.environ, GZ_PARTITION=os.environ.get("DRONE_CHASE_GZ_PARTITION", "drone_chase"))
        cmd = ["gz", "service", "-s", "/world/chase/control", "--reqtype", "gz.msgs.WorldControl", "--reptype",
               "gz.msgs.Boolean", "--timeout", "3000", "--req", f"pause: {'true' if pause else 'false'}"]

        def work():
            for _ in range(3):
                try:
                    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=10)
                    if "true" in r.stdout:
                        print(f"[gui] Gazebo {'paused' if pause else 'resumed'}", flush=True)
                        return
                except (OSError, subprocess.TimeoutExpired):
                    pass
            print(f"[gui] Gazebo {'pause' if pause else 'resume'} FAILED", flush=True)
        self._gz_pause_thread = threading.Thread(target=work, daemon=True)
        self._gz_pause_thread.start()

    def _gz_begin_behavior(self) -> str:
        """Notify chase_node (/chase/behavior) to begin the selected post-breakpoint behavior; return display name."""
        name = self._effective_after_approach()
        if self.gz_link is not None:
            try:
                self.gz_link.begin_behavior(name)
            except Exception as e:                       # noqa: BLE001 — ROS errors must not crash the GUI
                self.flash(f"Gazebo: cannot send the behaviour: {e}", 8000)
        print(f"[gui] behaviour after approach: {name}", flush=True)
        return BEHAVIORS.get(name, name)

    def _gz_hold_step(self, now: float) -> None:
        st = self.gz_state
        if st is None:
            return
        seamless_mode = st.status.get("approach_mode") or self.s.settings.planner.effective_approach_mode
        seamless_beh = auto_behavior_for_approach(seamless_mode) if seamless_mode in APPROACH_SEAMLESS_MODES else None
        if self._gz_hold is None and not self._gz_released and st.status.get("phase") == "go" \
                and (st.status.get("di_mode") == "recovery" and st.status.get("behavior") == "last_phase"):
            self._gz_released = True
            self.flash("Direct Intcptv_1 fallback: ARRIVED -> LAST_PHASE active", 10000)
            print("[gui] Direct Intcptv_1 fallback -> LAST_PHASE active (no pause)", flush=True)
        elif self._gz_hold is None and not self._gz_released and st.status.get("phase") == "go" \
                and seamless_beh is not None \
                and (math.isfinite(st.t_arr_pred) or st.status.get("behavior") == seamless_beh):
            self._gz_released = True
            if st.status.get("behavior") != seamless_beh and self.gz_link is not None:
                try:
                    self.gz_link.begin_behavior(seamless_beh)
                except Exception as e:                       # noqa: BLE001 — ROS errors must not crash the GUI
                    self.flash(f"Gazebo: cannot send {seamless_beh}: {e}", 8000)
            beh_label = BEHAVIORS.get(seamless_beh, seamless_beh)
            self.flash(f"{seamless_mode.upper()}: ARRIVED -> seamless {beh_label}", 10000)
            print(f"[gui] {seamless_mode.upper()}: ARRIVED -> seamless {seamless_beh} active (no pause)", flush=True)
        elif self._gz_hold is None and not self._gz_released and st.status.get("phase") == "go" \
                and math.isfinite(st.t_arr_pred) and not self.s.settings.stop_at_arrival:     # Breakpoint without auto-pause
            self._gz_released = True
            name = self._gz_begin_behavior()
            self.flash(f"ARRIVED at the follow point {st.t_arr_pred:.1f} s after Let's go (no auto-pause) -> {name}", 10000)
            print(f"[gui] arrived t+{st.t_arr_pred:.1f} s -> no pause, behaviour {name}", flush=True)
        elif self._gz_hold is None and not self._gz_released and st.status.get("phase") == "go" \
                and math.isfinite(st.t_arr_pred):
            self._gz_hold, self._gz_hold_wall = "arrival", now
            self._gz_world_pause(True)
            off = getattr(st, "arr_steady_offset_m", math.nan)
            how = "" if not math.isfinite(off) else f" (steady, {off:.1f} m from the ideal point: blocked by a constraint)"
            self.flash(f"ARRIVED at the follow point{how} {st.t_arr_pred:.1f} s after Let's go -> Gazebo paused. "
                       + (f"“Resume following” runs {self.GZ_RESUME_EXTRA_S:.0f} s more." if self.GZ_RESUME_EXTRA_S > 0
                          else "“Resume following” keeps following (no automatic stop)."), 15000)
            print(f"[gui] arrived t+{st.t_arr_pred:.1f} s{how} -> pause", flush=True)
        elif self._gz_hold == "arrival" and self._gz_resume_after >= 0 and now - self._gz_hold_wall >= self._gz_resume_after:
            self.resume_following()
        elif self._gz_hold is None and self._gz_released and self.GZ_RESUME_EXTRA_S > 0 \
                and st.t_now >= self._gz_resume_sim_t + self.GZ_RESUME_EXTRA_S:
            self._gz_hold = "finished"
            self._gz_world_pause(True)
            self.flash(f"{self.GZ_RESUME_EXTRA_S:.0f} s after Resume -> simulation finished (Gazebo paused). Stop to end.", 15000)
            print(f"[gui] finished: {self.GZ_RESUME_EXTRA_S:.0f} s after Resume", flush=True)

    # ---- automatic Let's go by target-to-Base distance
    def auto_go_dist(self) -> Optional[float]:
        t = self.ed_go_dist.text().strip().replace(",", ".")
        try:
            v = float(t)
        except ValueError:
            return None
        return v if v >= 0 and math.isfinite(v) else None

    def _auto_go_step(self, snap) -> None:
        """Called every tick while running (internal or Gazebo); triggers once per run (re-arms on Reset/Start)."""
        if snap is None:
            return
        if self._auto_go_done:                 # already launched; re-arm only if phase returns to tracking (Reset / seek back)
            if snap.phase in ("go", "hover"):
                self._auto_go_went = True
            elif self._auto_go_went:
                self._auto_go_done = self._auto_go_went = False
        if self.gz_mode and self._gz_go_t is not None:
            return
        d_go = self.auto_go_dist()
        if d_go is None or self._auto_go_done or snap.est_pos is None:
            return
        if not (snap.phase == "tracking" and snap.tracking):
            return
        base = snap.base_enu if snap.base_enu is not None else np.zeros(3)
        d = float(np.hypot(*(np.asarray(snap.est_pos, float)[:2] - np.asarray(base, float)[:2])))
        if math.isfinite(d) and d <= d_go:
            self._auto_go_done = True
            self.flash(f"Target {d:.0f} m from Base (≤ {d_go:.0f} m) -> automatic Let's go", 10000)
            print(f"[gui] auto Let's go: target {d:.1f} m from base (≤ {d_go:g} m)", flush=True)
            self.lets_go()

    def gz_auto(self, go_after_s: float = -1.0, stop_after_s: float = 0.0, quit_on_stop: bool = False,
                resume_after_s: float = -1.0) -> None:
        """Configure unattended Gazebo automation: auto Let's go after go_after_s wall seconds once ready,
        auto Stop after stop_after_s seconds from Let's go (0 = disabled), and optionally quit when stopped."""
        self._gz_go_after, self._gz_stop_after, self._gz_quit_on_stop = float(go_after_s), float(stop_after_s), bool(quit_on_stop)
        self._gz_resume_after = float(resume_after_s)

    def _gz_auto_step(self, now: float) -> None:
        if self._gz_go_t is None and self._gz_go_after >= 0.0:
            if not self.act_go.isEnabled():
                self._gz_ready_t = None
            elif self._gz_ready_t is None:
                self._gz_ready_t = now
            elif now - self._gz_ready_t >= self._gz_go_after:
                self._gz_go_t = now
                self.lets_go()
                print("[gui] Let's go sent (auto)", flush=True)
        if self._gz_go_t is not None and self._gz_stop_after > 0.0 and now - self._gz_go_t >= self._gz_stop_after:
            print(f"[gui] auto stop {self._gz_stop_after:.0f} s after Let's go", flush=True)
            self.stop_gazebo()

    def _apply_pending_setup(self) -> bool:
        """Ensure Gazebo starts with the values shown in Setup by applying any unapplied edits first."""
        pend = self.setup_panel.pending_changes()
        if not pend:
            return True
        msg = self._guard(lambda: self.s.set_target(**self.setup_panel.target_dict()))
        if not msg:
            return False
        self._sync_auto_cam()
        self._loaded(msg)
        self.flash("Setup changes applied before Start: " + ", ".join(sorted(pend)), 10000)
        return True

    def _set_gz_locked(self, on: bool) -> None:
        for w in (self.src_panel, self.src_panel.quick_box, self.setup_panel, self.setup_panel.origin_box,
                  self.param_panel, self.drone_panel, self.drone_panel.approach_box, self.drone_panel.quick_box,
                  self.manual_panel, self.terrain_panel):
            if w is not None:
                w.setEnabled(not on)
        # Mark Advanced tab locked while Gazebo runs; Mission stays partially active for Stop/Status/Log.
        idx_adv = self.ctrl_tabs.indexOf(self.adv_tabs)
        if idx_adv >= 0:
            t = self.ctrl_tabs.tabText(idx_adv).replace(" (locked)", "")
            self.ctrl_tabs.setTabText(idx_adv, t + (" (locked)" if on else ""))
            self.ctrl_tabs.setTabToolTip(idx_adv, "Locked while Gazebo runs: press Stop Gazebo, change, then Start again"
                                         if on else "")
        if on:
            self.flash("Parameters are locked while Gazebo runs — press Stop Gazebo to change them", 12000)
        for a in self._sim_only_actions:
            a.setVisible(not on)
        self.act_reset.setEnabled(not on)                 # Start/Pause remain enabled in Gazebo (pause/resume world)
        self.act_start.setEnabled(True)
        self.act_pause.setEnabled(True)
        self.act_stop_gz.setVisible(on)
        self.act_stop_gz.setEnabled(on)
        self.gz_panel.set_running(on)
        self.algo_panel.set_running(on)
        self.src_panel.cmb_target.setEnabled(not on)

    def stop_gazebo(self) -> None:
        """Stop the Gazebo/SITL/ROS stack in a background thread (~20 s cleanup); _gz_tick finalizes when done."""
        if not self.gz_mode or self._gz_stopping is not None:
            return
        link, proc = self.gz_link, self.gz_proc

        def work():
            try:
                link.close()
            finally:
                proc.stop()
        self._gz_stopping = threading.Thread(target=work, daemon=True)
        self._gz_stopping.start()
        self.gz_panel.set_status("Stopping Gazebo / SITL / ROS nodes…")
        self.gz_panel.btn_stop.setEnabled(False)
        self.act_stop_gz.setEnabled(False)

    def _gz_finish(self, note: str) -> None:
        accomplished = self._mission_accomplished_snap is not None
        self.gz_state = self.gz_link = None
        self._gz_stopping = None
        self._gz_accomplished_stop_sent = False
        self._auto_go_done = self._auto_go_went = False
        self._gz_ready_t = self._gz_go_t = None
        self._zoom_reset(False)
        self._set_gz_locked(False)
        self._restore_auto_hidden_settings()
        if accomplished:
            self.camera.set_signal_lost(True, reason="TARGET 0001 NEUTRALIZED", accomplished=True)
            self.gz_panel.set_status("<b>MISSION ACCOMPLISHED</b> — Gazebo disconnected (ready for next run)")
            self.tactical_top.log_comms("Gazebo disconnected — system ready")
            self.flash("MISSION ACCOMPLISHED — Gazebo disconnected", 15000)
            self._draw(force_ui=True)
            print(f"[gui] MISSION ACCOMPLISHED ({note})", flush=True)
        else:
            self.camera.clear("No camera image.\nStart the Gazebo simulation in the ‘Mission’ tab.")
            self.gz_panel.set_status(note)
            self.flash(note, 8000)
            self._draw(force_ui=True)
            print(f"[gui] {note}", flush=True)
        if self._gz_quit_on_stop:
            QTimer.singleShot(500, self.close)

    # ------------------------------------------------------------------ Zoom (core/zoom.py, chase_node)
    def _build_zoom(self) -> QHBoxLayout:
        """Build 0-100% Zoom slider (desired bbox height / image height, Gazebo only). Sent on Start and slider drag."""
        from core.zoom import ZOOM_DEFAULT
        row = QHBoxLayout()
        row.setContentsMargins(8, 3, 8, 3)
        row.setSpacing(8)
        lb_z = QLabel("Zoom")
        lb_z.setStyleSheet(f"color:#e6edf3; font-family:'{theme.mono_font_family()}'; font-weight:700;")
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setRange(0, 100)
        self.zoom_slider.setValue(int(round(100 * ZOOM_DEFAULT)))
        self.zoom_slider.setToolTip("Desired target bounding-box height (% of the 1080-px image height), used by "
                                    "'Follow and film' (camera) after the approach:\nhigher -> the drone closes in, lower -> "
                                    "it backs off, keeping the bbox centred. Sent at Start and whenever you move it.\n"
                                    "Never closer than d_min (Drone tab). Gazebo only (needs the drone detector).")
        self.zoom_val = QLabel(f"{self.zoom_slider.value()} %")
        self.zoom_val.setMinimumWidth(40)
        self.zoom_val.setStyleSheet(f"color:#c9d1d9; font-family:'{theme.mono_font_family()}';")
        self.zoom_info = QLabel("Gazebo only")
        self.zoom_info.setStyleSheet("color:#8b98a8; font-size:10px;")
        self.zoom_info.setWordWrap(True)
        self._zoom_sent: Optional[float] = None
        self._zoom_timer = QTimer(self)
        self._zoom_timer.setSingleShot(True)
        self._zoom_timer.timeout.connect(self._send_zoom)
        self.zoom_slider.valueChanged.connect(self._zoom_changed)
        self.zoom_slider.setEnabled(False)
        row.addWidget(self.zoom_slider, 2)
        row.addWidget(lb_z)
        row.addWidget(self.zoom_val)
        row.addWidget(self.zoom_info, 2)
        return row

    def _zoom_changed(self, v: int) -> None:
        self.zoom_val.setText(f"{v} %")
        self._zoom_timer.start(300)                        # Debounce 0.3 s after user finishes dragging

    def _send_zoom(self) -> None:
        if self.gz_link is None:
            return
        frac = self.zoom_slider.value() / 100.0
        self.gz_link.set_zoom(frac)
        self._zoom_sent = frac
        print(f"[gui] zoom target {100 * frac:.0f} %", flush=True)

    def _zoom_reset(self, running: bool) -> None:
        from core.zoom import ZOOM_DEFAULT
        self._zoom_sent = None
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(int(round(100 * ZOOM_DEFAULT)))
        self.zoom_slider.blockSignals(False)
        self.zoom_val.setText(f"{self.zoom_slider.value()} %")
        self.zoom_slider.setEnabled(running)
        self.zoom_info.setText("bbox size target for Follow and film" if running else "Gazebo only")

    def _zoom_status_text(self) -> str:
        st = self.gz_state.status if self.gz_state is not None else {}
        d = self.gz_state.latest_detection() if self.gz_state is not None else None
        now = "—"
        if d is not None and d.get("bbox") is not None and d.get("height"):
            b = d["bbox"]
            now = f"{100 * (b[3] - b[1]) / d['height']:.1f} %"
        dist = st.get("follow_dist_m")
        dist = "—" if dist is None else f"{dist:.1f} m"
        b = st.get("vis_bias_enu")
        fr = "" if not b or not st.get("vis_updates") else f" · framing shift {math.hypot(*b):.1f} m"
        if st.get("zoom_target") is None:
            return f"bbox now {now} · follow distance {dist}{fr} · Follow and film: bbox -> slider %"
        return (f"bbox now {now} · target {100 * st['zoom_target']:.0f} % · follow distance {dist}{fr} · "
                f"{st.get('zoom_state', '')}")

    def _cam_tick(self) -> None:
        """Push latest Gazebo camera frame to CameraView (cheap: skipped if version unchanged or FOV cut)."""
        if self.gz_state is None or self._gz_stopping is not None:
            return
        if self.gz_state.fov_disconnected or self.camera.signal_lost:
            self.camera.set_signal_lost(
                True,
                reason="TARGET 0001 NEUTRALIZED" if self.gz_state.mission_accomplished
                else f"KSISR {self.camera.ksisr_index} FOV DISCONNECTED",
                accomplished=bool(self.gz_state.mission_accomplished),
            )
            return
        img, t_img, ver = self.gz_state.latest_image()
        self.camera.set_frame(img, t_img, ver)
        self.camera.set_detection(self.gz_state.latest_detection())

    def _gz_tick(self) -> None:
        if self._gz_stopping is not None:
            if not self._gz_stopping.is_alive():
                rc = self.gz_proc.proc.returncode if self.gz_proc else None
                self.gz_panel.set_log(list(self.gz_proc.lines) if self.gz_proc else [])
                self._gz_finish(f"Gazebo stopped (exit {rc})")
            return
        self._cam_tick()
        t0 = time.perf_counter()
        self._draw()
        self._gz_draw_ms.append(1e3 * (time.perf_counter() - t0))
        if (self._last_snap is not None and self._last_snap.mission_accomplished
                and not self._gz_accomplished_stop_sent):
            self._gz_accomplished_stop_sent = True
            self._mission_accomplished_snap = self._last_snap
            self._refresh_ui(self._last_snap)
            self.flash("MISSION ACCOMPLISHED — Target neutralized. Disconnecting Gazebo…", 15000)
            print("[gui] MISSION ACCOMPLISHED -> disconnecting Gazebo", flush=True)
            self.stop_gazebo()
            return
        now = time.perf_counter()
        if now - self._gz_last_panel >= 0.5:
            self._gz_last_panel = now
            s = self._last_snap
            self.gz_panel.set_log(list(self.gz_proc.lines)[-200:])
            st = self.gz_state.status
            fov = "—" if s is None or not math.isfinite(s.fov_fraction) else f"{100 * s.fov_fraction:.0f} %"
            arr = "—" if s is None or not math.isfinite(s.t_arrive_true_s) else f"{s.t_arrive_true_s:.1f} s"
            self.gz_panel.set_status(
                f"<b>Running</b> · sim t = {self.gz_state.t_now:.1f} s · phase {st.get('phase', '—')} · "
                f"EKF {'on' if st.get('tracking') else 'waiting'} · plan {st.get('plan_status') or '—'}<br>"
                f"camera {self.camera.fps():.1f} Hz · time to follow point (true target) {arr} · target in frame {fov}"
                if math.isfinite(self.camera.fps()) else
                f"<b>Running</b> · sim t = {self.gz_state.t_now:.1f} s · phase {st.get('phase', '—')} · waiting for camera…")
            self.zoom_info.setText(self._zoom_status_text())
            if self.gz_warnings:
                self.gz_panel.set_status(self.gz_panel.status.text() + "<br><span style='color:%s'>⚠ %s</span>"
                                         % (theme.WARNING, "<br>⚠ ".join(self.gz_warnings)))
            if self.gz_state.errors:
                self.gz_panel.set_status(self.gz_panel.status.text() + "<br><small>" + self.gz_state.errors[-1] + "</small>")
        if now - self._gz_last_cam_log >= 5.0:          # Periodically log camera/render FPS metrics
            n = self.gz_state.n_images
            if self._gz_last_cam_log > 0 and math.isfinite(self.camera.fps()):
                rx = (n - self._gz_last_n_images) / (now - self._gz_last_cam_log)
                d, pm = self._gz_draw_ms, self.camera.paint_ms
                print(f"[gui] camera received {rx:.1f} Hz · displayed {self.camera.fps():.1f} Hz · map draw "
                      f"{np.mean(d) if d else math.nan:.1f}/{max(d) if d else math.nan:.1f} ms (mean/max) · camera paint "
                      f"{np.mean(pm) if pm else math.nan:.1f}/{max(pm) if pm else math.nan:.1f} ms", flush=True)
                d.clear(); pm.clear()
            self._gz_last_cam_log, self._gz_last_n_images = now, n
        self._gz_auto_step(now)
        if self._gz_hold is None:
            self._auto_go_step(self._last_snap)
        self._gz_hold_step(now)
        if self._gz_stopping is not None:
            return
        if not self.gz_proc.running():
            self.gz_link.close()
            self.gz_panel.set_log(list(self.gz_proc.lines))
            self._gz_finish(f"Gazebo stack exited (code {self.gz_proc.proc.returncode}) — see the log below / "
                            f"{self._gz_plan.log_dir}")

    def closeEvent(self, e) -> None:
        if self.gz_mode or self._gz_stopping is not None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                if self._gz_stopping is not None:
                    self._gz_stopping.join(30)
                else:
                    self.gz_link.close()
                    self.gz_proc.stop()
            finally:
                QApplication.restoreOverrideCursor()
        self._terrain_loader.stop()
        self.tick_timer.stop()
        self.s.close()
        super().closeEvent(e)
