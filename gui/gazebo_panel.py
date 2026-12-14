"""gui/gazebo_panel.py — Gazebo simulation control panel for running the active scenario in Gazebo + ArduCopter SITL (ROS 2).

Emits start/stop signals only; MainWindow builds the launch plan (gui/gazebo_launch.py) and manages the ROS link (gui/ros_live.py).
"""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
                               QSlider, QVBoxLayout, QWidget)

from . import theme
from .gazebo_launch import VIEW_OFFSET_RANGE_M, GazeboOptions
from .panels import CollapsibleBox


class GazeboPanel(QWidget):
    startRequested = Signal(object)               # GazeboOptions
    stopRequested = Signal()

    def __init__(self, parent: Optional[QWidget] = None, target_combo: Optional[QComboBox] = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        g = QGroupBox("Gazebo simulation")
        f = QFormLayout(g)
        f.setContentsMargins(8, 6, 8, 6)
        f.setSpacing(4)
        self.cmb_vehicle = QComboBox()
        self.cmb_vehicle.addItem("iris (1.7 kg, TWR ~2)", "iris")
        self.cmb_vehicle.addItem("KSISR (FPV 3.5 kg, TWR 5.5, 47 m/s)", "ksisr")
        self.cmb_vehicle.setCurrentIndex(self.cmb_vehicle.findData("ksisr"))   # Default to KSISR
        self.cmb_vehicle.setToolTip("Drone model in Gazebo + its ArduCopter parameters.\n"
                                    "KSISR (CdA 0.10 m²) measured in SITL: 47.5 m/s level at 78° tilt, static TWR 5.5, hover 14 % throttle.")
        f.addRow("Vehicle", self.cmb_vehicle)
        if target_combo is not None:
            f.addRow("Target", target_combo)

        chk_row = QHBoxLayout()
        self.cb_window = QCheckBox("Gazebo window")
        self.cb_window.setToolTip("Off = headless Gazebo (camera still rendered, less CPU/GPU)")
        self.cb_detect = QCheckBox("YOLO detector (GPU)")
        self.cb_detect.setChecked(True)
        self.cb_detect.setToolTip("Runs 'Drone Detection' (YOLOv8s + SAHI + OC-SORT) on the Gazebo camera and draws its bounding "
                                  "box in the camera view.")
        self.cb_birds = QCheckBox("Add birds")
        self.cb_birds.setChecked(self.env_birds() > 0)
        self.cb_birds.setToolTip(f"Random bird flocks ({self.n_birds()} at a time, 4 of 10 species, flapping/gliding) fly across "
                                 "the drone camera view once the drone is above 10 m, to test the detector against birds.\n"
                                 "Visual only (no collision). Log: birds.log in the Gazebo log folder.")
        chk_row.addWidget(self.cb_window)
        chk_row.addWidget(self.cb_detect)
        chk_row.addWidget(self.cb_birds)
        f.addRow(chk_row)

        more = CollapsibleBox("More Gazebo options", expanded=False)
        self.cb_safe = QCheckBox("SITL measured vehicle dynamics")
        self.cb_safe.setChecked(True)
        self.cb_safe.setToolTip("On: v_max, a_max, tilt, drag… match the selected Gazebo drone (iris: 'standard' preset, "
                                "~25 m/s, 35°; KSISR: 46 m/s, 78°, measured); offsets, camera, horizon, d_min still from Drone.\n"
                                "Off: use the Drone tab dynamics as they are.")
        self.cb_rviz = QCheckBox("Open RViz")
        more.add_widget(self.cb_safe)
        more.add_widget(self.cb_rviz)
        vo_row = QHBoxLayout()
        self.sl_view = QSlider(Qt.Horizontal)
        self.sl_view.setRange(int(VIEW_OFFSET_RANGE_M[0]), int(VIEW_OFFSET_RANGE_M[1]))
        self.sl_view.setSingleStep(1)
        self.sl_view.setPageStep(5)
        self.sl_view.setValue(int(GazeboOptions().view_offset_m))
        self.lbl_view = QLabel()
        self.lbl_view.setMinimumWidth(42)
        tip = ("Gazebo window: when following the drone (KSISR/iris) or the Target, the view is locked this far behind it "
               "(along its horizontal flight direction, 15° above). Applied at Start; mouse wheel in the Gazebo window "
               "still zooms while running.")
        for w in (self.sl_view, self.lbl_view):
            w.setToolTip(tip)
        self.sl_view.valueChanged.connect(lambda v: self.lbl_view.setText(f"{v} m"))
        self.lbl_view.setText(f"{self.sl_view.value()} m")
        vo_row.addWidget(QLabel("View offset"))
        vo_row.addWidget(self.sl_view, 1)
        vo_row.addWidget(self.lbl_view)
        more.add_layout(vo_row)
        f.addRow(more)

        row = QHBoxLayout()
        self.btn_start = QPushButton("Start Gazebo")
        self.btn_start.setMinimumHeight(32)
        self.btn_start.setStyleSheet(theme.button_style(theme.SUCCESS, "#a8d5b9", 13))
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setMinimumHeight(32)
        self.btn_stop.setStyleSheet(theme.button_style(theme.DANGER, "#e8a9a9", 13))
        self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_start, 2)
        row.addWidget(self.btn_stop, 1)
        f.addRow(row)

        self.status = QLabel("Stopped")
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow(self.status)

        self.log_box = CollapsibleBox("Gazebo log", expanded=False)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setMaximumHeight(130)
        mono = QFont(theme.mono_font_family())
        mono.setPointSizeF(8.0)
        self.log.setFont(mono)
        self.log_box.add_widget(self.log)
        f.addRow(self.log_box)
        lay.addWidget(g)

        self.btn_start.clicked.connect(lambda: self.startRequested.emit(self.options()))
        self.btn_stop.clicked.connect(self.stopRequested.emit)

    log_dir = GazeboOptions().log_dir          # Overridable via CLI (--gz-log-dir)
    DEFAULT_BIRD_FLOCKS = 3

    @staticmethod
    def env_birds() -> int:
        """CHASE_BIRDS=N env var (matching run_chase_sim.sh): pre-checks 'Add birds' with N flocks."""
        try:
            return max(0, int(os.environ.get("CHASE_BIRDS", "0")))
        except ValueError:
            return 0

    def n_birds(self) -> int:
        return self.env_birds() or self.DEFAULT_BIRD_FLOCKS

    def options(self) -> GazeboOptions:
        return GazeboOptions(show_gazebo=self.cb_window.isChecked(), rviz=self.cb_rviz.isChecked(),
                             sitl_safe_dynamics=self.cb_safe.isChecked(), vehicle=self.cmb_vehicle.currentData(),
                             detect="gpu" if self.cb_detect.isChecked() else "", log_dir=self.log_dir,
                             birds=self.n_birds() if self.cb_birds.isChecked() else 0,
                             view_offset_m=float(self.sl_view.value()))

    def set_vehicle(self, name: str) -> None:
        i = self.cmb_vehicle.findData(name)
        if i < 0:
            raise ValueError(f"unknown vehicle: {name}")
        self.cmb_vehicle.setCurrentIndex(i)

    def set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        for w in (self.cmb_vehicle, self.cb_window, self.cb_rviz, self.cb_safe, self.cb_detect, self.cb_birds,
                  self.sl_view):
            w.setEnabled(not running)

    def set_unavailable(self, reason: str) -> None:
        self.btn_start.setEnabled(False)
        self.status.setText("ROS 2 is not available in this Python process — start the GUI with "
                            "<b>bash scripts/run_gui.sh</b>.<br><small>" + reason + "</small>")

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def set_log(self, lines) -> None:
        text = "\n".join(lines)
        if text != self.log.toPlainText():
            self.log.setPlainText(text)
            sb = self.log.verticalScrollBar()
            sb.setValue(sb.maximum())
