import copy
from pathlib import Path

import pytest
import yaml

from core.geo import GeoFrame
from sim.link_config import LinkConfig
from sim.scenario import Scenario, simulate

ROOT = Path(__file__).resolve().parents[1]
ZERO_BIAS = {ch: {"sigma_per_sqrt_s": 0.0, "tau_s": None, "init_std": 0.0, "max_abs": None}
             for ch in ("range_m", "az_deg", "el_deg", "vr_mps")}


@pytest.fixture(scope="session")
def frame() -> GeoFrame:
    return GeoFrame.from_json(ROOT / "configs" / "origin.json")


@pytest.fixture(scope="session")
def link_dict() -> dict:
    return yaml.safe_load((ROOT / "configs" / "link_default.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def make_link(link_dict):
    """Build a LinkConfig by partially overriding link_default.yaml."""
    def _make(**over) -> LinkConfig:
        d = copy.deepcopy(link_dict)
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                d[k].update(v)
            else:
                d[k] = v
        return LinkConfig.from_dict(d)
    return _make


@pytest.fixture(scope="session")
def scn_dir() -> Path:
    return ROOT / "configs" / "scenarios"


@pytest.fixture(scope="session")
def truths(scn_dir):
    """Ground truth for the built-in scenarios (simulated once per test session)."""
    return {p.stem: simulate(Scenario.from_file(p)) for p in sorted(scn_dir.glob("*.yaml"))}
