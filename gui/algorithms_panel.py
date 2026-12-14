"""gui/algorithms_panel.py -- Advanced -> AI Detection tab: YOLO weight selection.

AI detection: selects YOLO weights for detector_node when launching Gazebo (nothing is replaced on disk:
each Start Gazebo run passes the selected path via env DETECT_MODEL to scripts/sim_setup/run_chase_sim.sh,
relative to the "Drone Detection" directory). Weights are listed by file modification timestamp (newest first),
while the verified baseline weight (`DEFAULT_KEY`, matching the clean `all_v2` stack) is selected as the
default whenever present on disk so unpromoted experimental runs never silently degrade LAST_PHASE tracking.
Short legacy keys (all_v1, all_v2, all_v3, all_v3t) are retained as aliases.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

ROOT = Path(__file__).resolve().parents[1]
DETECT_DIR = ROOT / "Drone Detection"
CUSTOM = "custom"


@dataclass(frozen=True)
class DetectorWeights:
    key: str
    label: str
    model: str            # DETECT_MODEL: relative to "Drone Detection"; "" = original weights/best.pt
    info: str

    def path(self, detect_dir: Path = DETECT_DIR) -> Path:
        return detect_dir / (self.model or "weights/best.pt")


@dataclass(frozen=True)
class WeightEntry:
    weights: DetectorWeights
    mtime: Optional[float]   # POSIX mtime of the weights file, or None if missing


DETECTOR_WEIGHTS: List[DetectorWeights] = [
    DetectorWeights("all_v3t_bestoverall", "all_v3t_bestoverall — birds + tiny drones, longest wide-lens range",
                    "outputs/train/all_v3t/weights/best.pt",
                    "Best all-round (recommended). No birds: longest range at 35 mm (R_confirm x1.15 vs all_v2; small UAVs "
                    "x1.08), x0.93 at 75 mm. With birds: 87 % frames on the drone, 1.4 % on a bird; false box on 13.7 % "
                    "bird images. Tiny-drone recall 0.68. 86/280 range runs with a wrong lock."),
    DetectorWeights("all_v3_bestforbird", "all_v3_bestforbird — fewest false alarms (birds), shorter range",
                    "outputs/train/all_v3/weights/best.pt",
                    "Safest when birds are around: 89 % frames on the drone, 1.4 % on a bird, 5.2 % false-track frames on "
                    "bird-only clips; fewest wrong locks (36/280). Costs range: R_confirm x0.78 (35 mm) / x0.74 (75 mm) vs "
                    "all_v2; needs ~10.5 px to confirm. Tiny-drone recall 0.40."),
    DetectorWeights("all_v2_bestwithoutbird_75mm", "all_v2_bestwithoutbird_75mm — no birds only, long lens",
                    "outputs/train/all_v1/weights/best.pt",
                    "Default baseline for bird-free long-lens detection. Longest range at 75 mm when NO birds (R_confirm "
                    "636 / 1351 m at 35 / 75 mm), but NOT trained against birds: 25.6 % frames tracking a bird, false "
                    "boxes on 84 % of bird images, 113/280 runs with a wrong lock."),
    DetectorWeights("iris_close_v1", "iris_close_v1 — iris, close range", "outputs/train/iris_close_v1/weights/best.pt",
                    "Fine-tuned on close-range views behind an iris target (rearclose / rearnear). Iris only."),
    DetectorWeights("iris_rearnear_v1", "iris_rearnear_v1 — iris, rear views", "outputs/train/iris_rearnear_v1/weights/best.pt",
                    "Fine-tuned on rear views of an iris target. Iris only."),
    DetectorWeights("original", "Original weights/best.pt (Anti-UAV300)", "",
                    "YOLOv8s trained on real Anti-UAV300 videos (no Gazebo fine-tune). Use for real-camera footage."),
]
DEFAULT_KEY = "all_v2_bestwithoutbird_75mm"   # verified clean-baseline default weight whenever present on disk
# Short key aliases accepted by find() / has_key() / set_key() / --detect-weights.
# Weight folders on disk use outputs/train/all_v1, all_v3, all_v3t.
KEY_ALIASES: Dict[str, str] = {
    "all_v3t": "all_v3t_bestoverall",
    "all_v3": "all_v3_bestforbird",
    "all_v1": "all_v2_bestwithoutbird_75mm",
    "all_v2": "all_v2_bestwithoutbird_75mm",
}


def resolve_key(key: str) -> str:
    """Resolve short weight aliases (all_v1 / all_v2 / all_v3 / all_v3t) to canonical preset keys."""
    return KEY_ALIASES.get(key, key)


def find(key: str) -> DetectorWeights:
    key = resolve_key(key)
    for w in DETECTOR_WEIGHTS:
        if w.key == key:
            return w
    raise KeyError(f"unknown weights '{key}'; available: {[w.key for w in DETECTOR_WEIGHTS]}")


def _file_mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime if path.is_file() else None
    except OSError:
        return None


def format_timestamp(mtime: Optional[float]) -> str:
    if mtime is None:
        return ""
    return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")


def discover_weights(detect_dir: Path = DETECT_DIR) -> List[WeightEntry]:
    """Return known presets plus any auto-discovered outputs/train/*/weights/best.pt, sorted newest first.

    Existing files are ordered by descending file modification time (mtime); missing presets follow in
    their defined fallback order.
    """
    items: List[tuple[DetectorWeights, Optional[float], int]] = []
    known_models = set()
    known_keys = set()

    for idx, w in enumerate(DETECTOR_WEIGHTS):
        norm = os.path.normpath(w.model) if w.model else ""
        known_models.add(norm)
        known_keys.add(w.key)
        items.append((w, _file_mtime(w.path(detect_dir)), idx))

    train_root = detect_dir / "outputs" / "train"
    if train_root.is_dir():
        extra_idx = len(items)
        for run_dir in sorted(train_root.iterdir(), key=lambda p: p.name):
            if not run_dir.is_dir():
                continue
            best_pt = run_dir / "weights" / "best.pt"
            if not best_pt.is_file():
                continue
            rel_model = f"outputs/train/{run_dir.name}/weights/best.pt"
            if os.path.normpath(rel_model) in known_models:
                continue
            key = run_dir.name
            if key in known_keys or key in KEY_ALIASES or key == CUSTOM:
                continue
            w = DetectorWeights(
                key=key,
                label=f"{run_dir.name} — trained weights",
                model=rel_model,
                info=f"Auto-discovered trained weights at Drone Detection/{rel_model}.",
            )
            known_models.add(os.path.normpath(rel_model))
            known_keys.add(key)
            items.append((w, _file_mtime(best_pt), extra_idx))
            extra_idx += 1

    # Existing files first (newest mtime on top), then missing files in fallback order.
    items.sort(key=lambda t: (0, -t[1], t[2]) if t[1] is not None else (1, 0.0, t[2]))
    return [WeightEntry(weights=w, mtime=mt) for w, mt, _ in items]


def default_weight_key(entries: Sequence[WeightEntry]) -> str:
    """Return DEFAULT_KEY if present on disk, else the newest available weight, else DEFAULT_KEY."""
    for e in entries:
        if e.weights.key == DEFAULT_KEY and e.mtime is not None:
            return DEFAULT_KEY
    for e in entries:
        if e.mtime is not None:
            return e.weights.key
    return DEFAULT_KEY


def newest_weight_key(detect_dir: Path = DETECT_DIR) -> str:
    """Return the key of the newest available weight on disk in detect_dir, or DEFAULT_KEY if none exist."""
    entries = discover_weights(detect_dir)
    for e in entries:
        if e.mtime is not None:
            return e.weights.key
    return DEFAULT_KEY


class AlgorithmsPanel(QWidget):
    """Advanced -> AI Detection. detect_model() -> DETECT_MODEL value for the next Start Gazebo."""

    def __init__(self, parent: Optional[QWidget] = None, detect_dir: Path = DETECT_DIR) -> None:
        super().__init__(parent)
        self.detect_dir = detect_dir
        self.custom_path = ""
        self._entries: List[WeightEntry] = []
        self._entries_by_key: Dict[str, WeightEntry] = {}
        self.default_key: str = DEFAULT_KEY

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(6)

        g = QGroupBox("YOLO Weight")
        f = QFormLayout(g)
        f.setContentsMargins(8, 6, 8, 6)

        w_row = QHBoxLayout()
        self.cmb_detect = QComboBox()
        self.cmb_detect.setToolTip(
            "Weights used by the drone detector (Gazebo camera) at the next Start Gazebo.\n"
            "Sorted by modification time (newest on top); the verified all_v2 baseline is selected by default.\n"
            "Nothing is replaced on disk: each run just loads the selected file."
        )
        self.btn_refresh = QPushButton("Newest")
        self.btn_refresh.setToolTip("Rescan weights by timestamp and select the newest available weight on disk.")
        self.btn_refresh.clicked.connect(lambda: self.reload_weights(select_newest=True))
        w_row.addWidget(self.cmb_detect, 1)
        w_row.addWidget(self.btn_refresh)
        f.addRow("Weights", w_row)

        row = QHBoxLayout()
        self.ed_path = QLabel()
        self.ed_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.ed_path.setWordWrap(True)
        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.clicked.connect(self._browse)
        row.addWidget(self.ed_path, 1)
        row.addWidget(self.btn_browse)
        f.addRow("File", row)

        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        f.addRow(self.lbl_info)

        note = QLabel(
            "<small>Listed newest first by file timestamp; the verified all_v2 baseline is selected by default "
            "(click Newest to switch to the most recent training run). "
            "Applied at Start Gazebo (needs “YOLO detector” ticked in Mission → Gazebo). "
            "Metrics are from held-out bird tests and detection-range sweeps.</small>"
        )
        note.setWordWrap(True)
        f.addRow(note)
        lay.addWidget(g)
        lay.addStretch(1)

        self._populate_weights()
        self.cmb_detect.currentIndexChanged.connect(self._update)
        self._init_from_env()
        self._update()

    # --- weight discovery & state ---
    def _populate_weights(self) -> None:
        self._entries = discover_weights(self.detect_dir)
        self._entries_by_key = {e.weights.key: e for e in self._entries}
        self.default_key = default_weight_key(self._entries)

        prev_blocked = self.cmb_detect.blockSignals(True)
        try:
            self.cmb_detect.clear()
            for e in self._entries:
                w = e.weights
                if e.mtime is not None:
                    ts = format_timestamp(e.mtime)
                    suffix = "  [default]" if w.key == self.default_key else ""
                    text = f"[{ts}] {w.label}{suffix}"
                else:
                    text = f"{w.label}  (file missing)"
                self.cmb_detect.addItem(text, w.key)
                if e.mtime is None:
                    self.cmb_detect.model().item(self.cmb_detect.count() - 1).setEnabled(False)
            self.cmb_detect.addItem("Custom file…", CUSTOM)
        finally:
            self.cmb_detect.blockSignals(prev_blocked)

    def reload_weights(self, select_newest: bool = False) -> None:
        """Rescan weight files on disk, re-sort by timestamp, and optionally select the newest file."""
        prev_key = self.key()
        self._populate_weights()
        if select_newest:
            newest = next((e.weights.key for e in self._entries if e.mtime is not None), self.default_key)
            self.set_key(newest)
        elif not prev_key or (prev_key != CUSTOM and prev_key not in self._entries_by_key):
            self.set_key(self.default_key)
        else:
            self.set_key(prev_key)
        self._update()

    def _init_from_env(self) -> None:
        """If DETECT_MODEL is set in env, preselect the matching weight (or Custom); else select newest default."""
        env = os.environ.get("DETECT_MODEL")
        if env is None:
            self.set_key(self.default_key)
            return
        for e in self._entries:
            w = e.weights
            same = (w.model == "") if env == "" else (w.model != "" and os.path.normpath(w.model) == os.path.normpath(env))
            if same:
                self.set_key(w.key)
                return
        self.custom_path = env
        self.set_key(CUSTOM)

    def has_key(self, key: str) -> bool:
        return resolve_key(key) in self._entries_by_key

    def key(self) -> str:
        return self.cmb_detect.currentData()

    def set_key(self, key: str) -> None:
        key = resolve_key(key)
        i = self.cmb_detect.findData(key)
        if i < 0:
            raise ValueError(f"unknown weights: {key}")
        self.cmb_detect.setCurrentIndex(i)

    def detect_model(self) -> str:
        """DETECT_MODEL value: relative to 'Drone Detection' or absolute (Custom); '' = original weights/best.pt."""
        k = self.key()
        if k == CUSTOM:
            if not self.custom_path:
                raise ValueError("AI Detection → YOLO Weight: 'Custom file…' selected but no file chosen")
            return self.custom_path
        entry = self._entries_by_key.get(k)
        if entry is not None:
            return entry.weights.model
        return find(k).model

    def set_running(self, running: bool) -> None:
        for w in (self.cmb_detect, self.btn_refresh, self.btn_browse):
            w.setEnabled(not running)

    # --- UI callbacks ---
    def _browse(self) -> None:
        start = str(self.detect_dir / "outputs" / "train")
        path, _ = QFileDialog.getOpenFileName(self, "YOLO weights", start, "PyTorch weights (*.pt)")
        if path:
            self.custom_path = path
            self.set_key(CUSTOM)
            self._update()

    def _update(self) -> None:
        k = self.key()
        if k == CUSTOM:
            if self.custom_path:
                mt = _file_mtime(Path(self.custom_path))
                ts = f"  (modified: {format_timestamp(mt)})" if mt is not None else ""
                self.ed_path.setText(f"{self.custom_path}{ts}")
            else:
                self.ed_path.setText("<i>choose a .pt file…</i>")
            self.lbl_info.setText("Your own weights file (any YOLOv8 .pt trained for the single class 'drone').")
            self.btn_browse.setVisible(True)
            return
        entry = self._entries_by_key.get(k)
        w = entry.weights if entry is not None else find(k)
        rel = w.model or "weights/best.pt"
        if entry is not None and entry.mtime is not None:
            ts = f"  (modified: {format_timestamp(entry.mtime)})"
        else:
            ts = "  (file missing)"
        self.ed_path.setText(f"<small>Drone Detection/{rel}{ts}</small>")
        self.lbl_info.setText(w.info)
        self.btn_browse.setVisible(True)
