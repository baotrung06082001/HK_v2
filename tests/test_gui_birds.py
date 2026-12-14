"""GUI tests: 'Add birds' checkbox (Gazebo simulation tab) -> GazeboOptions.birds -> `run_chase_sim.sh --birds N` (offscreen)."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from core.geo import GeoFrame

ROOT = Path(__file__).resolve().parents[1]
SCN = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
LINK = ROOT / "configs" / "link_long_range.yaml"


def _plan(tmp_path, **kw):
    from gui.gazebo_launch import GazeboOptions, build_launch
    from gui.params import GuiSettings
    s = replace(GuiSettings.default(ROOT), closed_loop=False)
    fr = GeoFrame.from_json(ROOT / "configs" / "origin.json")
    return build_launch(ROOT, s, fr, SCN, 0, LINK, (0, 0, 0), GazeboOptions(log_dir=tmp_path, **kw))


def test_build_launch_birds_flag(tmp_path):
    a = _plan(tmp_path).argv
    assert a[a.index("--birds") + 1] == "0" and a.index("--birds") < a.index("--")      # off by default, always passed
    p = _plan(tmp_path, birds=3)
    assert p.argv[p.argv.index("--birds") + 1] == "3" and any("birds" in n for n in p.notes)
    for bad in (-1, 2.5):
        with pytest.raises(ValueError, match="birds"):
            _plan(tmp_path, birds=bad)


def test_run_chase_sim_parses_birds_flag():
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    assert '--birds) BIRDS="$2"' in sh and 'BIRDS="${CHASE_BIRDS:-0}"' in sh and "scripts/live_birds.py" in sh


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_panel_add_birds_checkbox(qapp, monkeypatch):
    from gui.gazebo_panel import GazeboPanel
    monkeypatch.delenv("CHASE_BIRDS", raising=False)
    p = GazeboPanel()
    assert p.cb_birds.text() == "Add birds" and not p.cb_birds.isChecked()
    # same row as "Gazebo window" and "YOLO detector"
    assert p.cb_birds.parentWidget() is p.cb_window.parentWidget()
    assert p.options().birds == 0
    p.cb_birds.setChecked(True)
    assert p.options().birds == GazeboPanel.DEFAULT_BIRD_FLOCKS == 3
    p.set_running(True)
    assert not p.cb_birds.isEnabled()
    p.set_running(False)
    assert p.cb_birds.isEnabled()
    # env CHASE_BIRDS=5 -> checked by default with 5 flocks
    monkeypatch.setenv("CHASE_BIRDS", "5")
    q = GazeboPanel()
    assert q.cb_birds.isChecked() and q.options().birds == 5
    monkeypatch.setenv("CHASE_BIRDS", "abc")
    r = GazeboPanel()
    assert not r.cb_birds.isChecked()
    from PySide6.QtCore import QCoreApplication, QEvent
    for w in (p, q, r):
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
