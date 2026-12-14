from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from core.io_schema import COLUMNS, PredictionTable
from core.planner_api import PHASE_NAMES, PlanTable
from core.geo import yaw_enu_to_bearing

from .snapshot import MeasEvent

Col = Tuple[str, str, str]      # (header, format_spec, tooltip)


class ArrayTableModel(QAbstractTableModel):
    def __init__(self, cols: Sequence[Col], parent=None) -> None:
        super().__init__(parent)
        self._cols = list(cols)
        self._rows: List[Sequence] = []

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._cols)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal:
            if role == Qt.DisplayRole:
                return self._cols[section][0]
            if role == Qt.ToolTipRole:
                return self._cols[section][2]
        elif role == Qt.DisplayRole:
            return str(section + 1)
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self._rows[index.row()][index.column()]
        if role == Qt.DisplayRole:
            if isinstance(v, str):
                return v
            return "—" if v != v else format(v, self._cols[index.column()][1])
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def set_rows(self, rows: Sequence[Sequence]) -> None:
        if len(rows) != len(self._rows):
            self.beginResetModel()
            self._rows = rows
            self.endResetModel()
        elif rows:
            self._rows = rows
            self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, len(self._cols) - 1))

    def to_csv_text(self) -> str:
        head = ",".join(c[0] for c in self._cols)
        return head + "\n" + "\n".join(",".join(str(x) for x in r) for r in self._rows)


_PRED_FMT = {"t_s": ".3f", "lat_deg": ".8f", "lon_deg": ".8f", "alt_amsl_m": ".2f"}
_PRED_UNIT = {"t_s": "s", "lat_deg": "°", "lon_deg": "°", "alt_amsl_m": "m AMSL", "vN_mps": "m/s NED", "vE_mps": "m/s NED",
              "vD_mps": "m/s NED (D↓)", "sigN_m": "m", "sigE_m": "m", "sigD_m": "m", "sigvN_mps": "m/s", "sigvE_mps": "m/s",
              "sigvD_mps": "m/s"}


class PredictionTableModel(ArrayTableModel):
    """120-row prediction table matching io_schema.COLUMNS (GPS/NED with 1-sigma marginals)."""

    def __init__(self, parent=None) -> None:
        super().__init__([(c, _PRED_FMT.get(c, ".3f"), f"{c} [{_PRED_UNIT[c]}]") for c in COLUMNS], parent)

    def set_table(self, t: Optional[PredictionTable]) -> None:
        if t is None:
            self.set_rows([])
        else:
            self.set_rows(np.column_stack([getattr(t, c) for c in COLUMNS]).tolist())


class PlanTableModel(ArrayTableModel):
    _C = [("t_s", ".2f", "s"), ("E", ".2f", "m ENU"), ("N", ".2f", "m ENU"), ("U", ".2f", "m ENU"),
          ("vE", ".2f", "m/s ENU"), ("vN", ".2f", "m/s ENU"), ("vU", ".2f", "m/s ENU"),
          ("aE", ".2f", "m/s² ENU"), ("aN", ".2f", "m/s² ENU"), ("aU", ".2f", "m/s² ENU"),
          ("ψ_yaw [°]", ".1f", "ENU yaw: from East, counter-clockwise"),
          ("bearing [°]", ".1f", "ArduPilot yaw: from North, clockwise"), ("pha", "s", "approach | follow")]

    def __init__(self, parent=None) -> None:
        super().__init__(self._C, parent)

    def set_plan(self, p: Optional[PlanTable]) -> None:
        if p is None:
            self.set_rows([])
            return
        num = np.column_stack([p.t_s, p.p_enu, p.v_enu, p.a_enu, np.degrees(p.yaw_rad),
                               np.degrees(yaw_enu_to_bearing(p.yaw_rad))]).tolist()
        self.set_rows([r + [PHASE_NAMES.get(int(k), str(k))] for r, k in zip(num, p.phase)])


class LogTableModel(ArrayTableModel):
    _C = [("t_rx", ".3f", "s, time the drone received it"), ("t_meas", ".3f", "s, measurement validity time"), ("delay", ".3f", "s"),
          ("E", ".2f", "m"), ("N", ".2f", "m"), ("status", "s", "EKF: updated|partial|gated|init|…"),
          ("NIS", ".2f", "squared Mahalanobis distance"), ("OOSM", "s", "out-of-sequence arrival")]

    def __init__(self, parent=None) -> None:
        super().__init__(self._C, parent)

    def set_events(self, ev: Sequence[MeasEvent]) -> None:
        self.set_rows([[e.t_rx_s, e.t_meas_s, e.delay_s, e.e_m, e.n_m, e.status, e.nis, "yes" if e.oosm else ""]
                       for e in reversed(ev)])        # Most recent events first
