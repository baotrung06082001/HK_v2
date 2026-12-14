from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

from core.geo import GeoFrame
from core.io_schema import Measurement
from sim.link import run_link
from sim.link_config import LinkConfig
from sim.scenario import Scenario, simulate

ROOT = Path(__file__).resolve().parents[1]
SHORT = ("straight", "constant_turn", "s_curve", "stop_and_go", "lane_change")
LONG = ("long_circle", "long_oval", "long_urban")   # plus straight_long (speed-ratio sweep) and DATA_SETS (bird/aircraft)


def scenario_path(name: str) -> Path:
    for d in ("scenarios", "scenarios_long"):
        p = ROOT / "configs" / d / f"{name}.yaml"
        if p.exists():
            return p
    raise FileNotFoundError(name)


@lru_cache(maxsize=None)
def get_frame() -> GeoFrame:
    return GeoFrame.from_json(ROOT / "configs" / "origin.json")


DATA_SETS = ("bird", "aircraft")                   # pre-generated datasets (data/<name>_*.csv): 3D truth + fixed measurements


@lru_cache(maxsize=None)
def _dataset(name: str):
    from sim.dataset import load_dataset
    return load_dataset(ROOT / "data", name=name, frame=get_frame())


@lru_cache(maxsize=None)
def get_truth(name: str):
    if name in DATA_SETS:
        return _dataset(name).truth
    return simulate(Scenario.from_file(scenario_path(name)))


@lru_cache(maxsize=None)
def get_link_cfg() -> LinkConfig:
    return LinkConfig.from_file(ROOT / "configs" / "link_default.yaml")


def make_measurements(name: str, seed: int) -> List[Measurement]:
    """Return ISAC measurements (with noise/bias/delay/dropout/clock skew) in arrival order for the given link seed."""
    if name in DATA_SETS:                           # fixed realization per dataset; seed is ignored
        return list(_dataset(name).stream)
    return run_link(get_truth(name), get_link_cfg(), get_frame(), seed).measurements
