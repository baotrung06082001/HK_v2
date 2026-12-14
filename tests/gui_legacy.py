"""Legacy GUI settings used by mechanics tests (scenario's own start point, target
max speed from the scenario, FPV preset limits). Current defaults are tested in test_gui_defaults.py."""
from dataclasses import replace
from pathlib import Path

from core.planner_api import PlannerParams
from gui.params import GuiSettings, TargetStart, planner_preset


def legacy_settings(root: Path) -> GuiSettings:
    s = GuiSettings.default(root)
    return replace(s, target=TargetStart(override_start=False, start_frame="gps", e_m=float("nan"), n_m=float("nan"),
                                         u_m=float("nan"), psi_deg=0.0, v_max_mps=10.0,
                                         speed_from_scenario=True),
                   planner=planner_preset("fpv", PlannerParams(tau_link_s=0.0, tau_dyn_s=0.0)),
                   stop_at_arrival=True,
                   closed_loop=False)          # legacy mechanics tests assume open-loop mode (frozen table, hover after table end)
