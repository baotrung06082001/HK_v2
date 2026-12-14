"""Advanced -> AI Detection (YOLO Weight): detector weights sorted newest first, verified default selected, passed via DETECT_MODEL."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from gui import algorithms_panel as ap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _panel(monkeypatch, env=None, **kw):
    if env is None:
        monkeypatch.delenv("DETECT_MODEL", raising=False)
    else:
        monkeypatch.setenv("DETECT_MODEL", env)
    return ap.AlgorithmsPanel(**kw)


def _drop(p):
    p.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _touch_weight(base: Path, rel: str, mtime: float) -> Path:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"pt")
    os.utime(p, (mtime, mtime))
    return p


def test_presets_and_default(app, monkeypatch):
    from PySide6.QtWidgets import QGroupBox
    keys = [w.key for w in ap.DETECTOR_WEIGHTS]
    assert len(set(keys)) == len(keys) and {"all_v2_bestwithoutbird_75mm", "all_v3_bestforbird", "all_v3t_bestoverall", "original"} <= set(keys)
    assert ap.find("all_v3t_bestoverall").model == "outputs/train/all_v3t/weights/best.pt" and ap.find("original").model == ""
    p = _panel(monkeypatch)
    assert [g.title() for g in p.findChildren(QGroupBox)] == ["YOLO Weight"]
    expected_default = ap.default_weight_key(ap.discover_weights())
    assert p.key() == expected_default
    if any(w.path().is_file() for w in ap.DETECTOR_WEIGHTS):
        idx_def = p.cmb_detect.findData(expected_default)
        assert idx_def >= 0 and "[default]" in p.cmb_detect.itemText(idx_def)
    p.set_key("all_v3t_bestoverall")
    assert p.detect_model() == "outputs/train/all_v3t/weights/best.pt" and "bird" in p.lbl_info.text().lower()
    p.set_key("original")
    assert p.detect_model() == ""
    p.set_key(ap.CUSTOM)
    with pytest.raises(ValueError, match="Custom"):
        p.detect_model()
    p.set_running(True)
    assert not p.cmb_detect.isEnabled() and not p.btn_refresh.isEnabled() and not p.btn_browse.isEnabled()
    p.set_running(False)
    assert p.cmb_detect.isEnabled() and p.btn_refresh.isEnabled() and p.btn_browse.isEnabled()
    _drop(p)


def test_sorted_by_timestamp_and_verified_default(app, monkeypatch, tmp_path):
    # Create weights with explicit timestamps: all_v3t > all_v1 > original > iris_close_v1
    _touch_weight(tmp_path, "outputs/train/iris_close_v1/weights/best.pt", 1_700_000_100)
    _touch_weight(tmp_path, "weights/best.pt", 1_700_000_200)
    _touch_weight(tmp_path, "outputs/train/all_v1/weights/best.pt", 1_700_000_300)
    _touch_weight(tmp_path, "outputs/train/all_v3t/weights/best.pt", 1_700_000_400)

    p = _panel(monkeypatch, detect_dir=tmp_path)
    ordered = [p.cmb_detect.itemData(i) for i in range(p.cmb_detect.count())]
    assert ordered[:4] == ["all_v3t_bestoverall", "all_v2_bestwithoutbird_75mm", "original", "iris_close_v1"]
    assert ordered[-1] == ap.CUSTOM
    # Verified all_v2 baseline stays default even when a newer weight exists on disk
    assert p.key() == "all_v2_bestwithoutbird_75mm"
    assert p.detect_model() == "outputs/train/all_v1/weights/best.pt"
    assert "[default]" in p.cmb_detect.itemText(1)
    assert "[default]" not in p.cmb_detect.itemText(0)
    assert p.cmb_detect.itemText(0).startswith("[")
    # Explicit "Newest" action switches to the newest file on disk
    p.reload_weights(select_newest=True)
    assert p.key() == "all_v3t_bestoverall"
    assert p.detect_model() == "outputs/train/all_v3t/weights/best.pt"
    _drop(p)


def test_auto_discover_new_weight_and_reload(app, monkeypatch, tmp_path):
    _touch_weight(tmp_path, "outputs/train/all_v1/weights/best.pt", 1_700_000_100)
    _touch_weight(tmp_path, "outputs/train/all_v4/weights/best.pt", 1_700_000_500)

    p = _panel(monkeypatch, detect_dir=tmp_path)
    assert p.has_key("all_v4")
    assert p.cmb_detect.itemData(0) == "all_v4"
    # Default stays on verified all_v2 when present; newest is still listed first
    assert p.key() == "all_v2_bestwithoutbird_75mm"
    assert p.detect_model() == "outputs/train/all_v1/weights/best.pt"

    # Add an even newer weight on disk, then reload selecting newest
    _touch_weight(tmp_path, "outputs/train/all_v5/weights/best.pt", 1_700_000_900)
    p.reload_weights(select_newest=True)
    assert p.cmb_detect.itemData(0) == "all_v5"
    assert p.key() == "all_v5"
    assert p.detect_model() == "outputs/train/all_v5/weights/best.pt"
    _drop(p)


def test_env_preselects(app, monkeypatch):
    p = _panel(monkeypatch, "outputs/train/all_v3/weights/best.pt")
    assert p.key() == "all_v3_bestforbird"
    _drop(p)
    p = _panel(monkeypatch, "")
    assert p.key() == "original"
    _drop(p)
    p = _panel(monkeypatch, "/x/y.pt")
    assert p.key() == ap.CUSTOM and p.detect_model() == "/x/y.pt"
    _drop(p)


def test_missing_file_disabled(app, monkeypatch, tmp_path):
    _touch_weight(tmp_path, "outputs/train/all_v1/weights/best.pt", 1_700_000_100)
    p = _panel(monkeypatch, detect_dir=tmp_path)
    m = p.cmb_detect.model()
    en = {p.cmb_detect.itemData(i): m.item(i).isEnabled() for i in range(p.cmb_detect.count())}
    assert en["all_v2_bestwithoutbird_75mm"] and not en["all_v3t_bestoverall"] and en[ap.CUSTOM]
    assert p.key() == "all_v2_bestwithoutbird_75mm" and p.cmb_detect.itemData(0) == "all_v2_bestwithoutbird_75mm"
    assert "missing" in p.cmb_detect.itemText(p.cmb_detect.findData("all_v3t_bestoverall"))
    _drop(p)


def test_old_keys_are_aliases(app, monkeypatch, tmp_path):
    """Legacy weight keys remain valid aliases (e.g., CLI --detect-weights all_v3t); disk folders unchanged."""
    assert ap.find("all_v3t").key == "all_v3t_bestoverall"
    assert ap.find("all_v3").model == "outputs/train/all_v3/weights/best.pt"
    assert ap.find("all_v1").model == ap.find("all_v2").model == "outputs/train/all_v1/weights/best.pt"
    _touch_weight(tmp_path, "outputs/train/all_v1/weights/best.pt", 1_700_000_100)
    _touch_weight(tmp_path, "outputs/train/all_v2/weights/best.pt", 1_700_000_150)   # same file as all_v1: no duplicate
    _touch_weight(tmp_path, "outputs/train/all_v3t/weights/best.pt", 1_700_000_200)
    p = _panel(monkeypatch, detect_dir=tmp_path)
    keys = [p.cmb_detect.itemData(i) for i in range(p.cmb_detect.count())]
    assert "all_v2" not in keys and "all_v3t" not in keys
    assert p.has_key("all_v3t") and p.has_key("all_v1")
    p.set_key("all_v1")
    assert p.key() == "all_v2_bestwithoutbird_75mm" and p.detect_model() == "outputs/train/all_v1/weights/best.pt"
    p.set_key("all_v3t")
    assert p.key() == "all_v3t_bestoverall" and "bestoverall" in p.cmb_detect.currentText()
    _drop(p)


def test_empty_dir_falls_back_to_default_key(app, monkeypatch, tmp_path):
    p = _panel(monkeypatch, detect_dir=tmp_path)
    assert p.key() == ap.DEFAULT_KEY
    _drop(p)


def test_launch_env(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "tests"))
    from test_gui_gazebo import _settings, frame
    from gui.gazebo_launch import GazeboOptions, build_launch
    s = _settings()
    scn = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
    link = ROOT / "configs" / "link_long_range.yaml"
    b = lambda **kw: build_launch(ROOT, s, frame(), scn, 0, link, (0, 0, 0), GazeboOptions(log_dir=tmp_path, **kw))
    assert "DETECT_MODEL" not in b().env                                  # None: launcher default (all_v1)
    if (ROOT / "Drone Detection" / ap.find("all_v3t").model).is_file():
        plan = b(detect_model=ap.find("all_v3t").model)
        assert plan.env["DETECT_MODEL"] == "outputs/train/all_v3t/weights/best.pt"
        assert any("all_v3t" in n for n in plan.notes)
    if (ROOT / "Drone Detection" / "weights" / "best.pt").is_file():
        assert b(detect_model="").env["DETECT_MODEL"] == ""
    with pytest.raises(ValueError, match="not found"):
        b(detect_model="outputs/train/nope/weights/best.pt")
    assert b(detect_model="outputs/train/nope/weights/best.pt", detect="").env["DETECT_MODEL"]  # detector off: skip check


def test_main_window_has_ai_detection_tab():
    src = (ROOT / "gui" / "main_window.py").read_text()
    assert '(self.algo_panel, "AI Detection")' in src and "self.algo_panel.detect_model()" in src
    assert "self.algo_panel.set_running(on)" in src
