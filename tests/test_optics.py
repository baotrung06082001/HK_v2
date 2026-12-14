import math
from pathlib import Path

import pytest

from core.optics import ff_focal_from_fov_h, fov_from_ff_focal

ROOT = Path(__file__).resolve().parents[1]


def test_fov_from_ff_focal_known_values():
    h, v = fov_from_ff_focal(50.0, 1440, 1080)
    assert h == pytest.approx(38.18, abs=0.01) and v == pytest.approx(29.11, abs=0.02)
    # diagonal matches full-frame: 50 mm -> 46.8 deg diagonal
    d = math.degrees(2 * math.atan(math.hypot(math.tan(math.radians(h / 2)), math.tan(math.radians(v / 2)))))
    assert d == pytest.approx(math.degrees(2 * math.atan(21.633 / 50.0)), abs=0.01)
    assert fov_from_ff_focal(35.0)[0] == pytest.approx(52.62, abs=0.01)
    assert fov_from_ff_focal(135.0)[0] == pytest.approx(14.61, abs=0.01)
    # 4:3 square pixels: tan(v/2)/tan(h/2) = 3/4
    assert math.tan(math.radians(v / 2)) / math.tan(math.radians(h / 2)) == pytest.approx(0.75)
    # 90 deg horizontal FOV ~ 17.3 mm
    assert ff_focal_from_fov_h(90.0) == pytest.approx(17.31, abs=0.01)


def test_ff_focal_roundtrip_and_validation():
    for f in (8.0, 24.0, 50.0, 85.0, 135.0, 400.0):
        assert ff_focal_from_fov_h(fov_from_ff_focal(f)[0]) == pytest.approx(f, rel=1e-9)
    with pytest.raises(ValueError):
        fov_from_ff_focal(0.0)
    with pytest.raises(ValueError):
        ff_focal_from_fov_h(180.0)


def test_gui_default_focal_50mm_and_set_param():
    from gui.params import GuiSettings
    from gui.session import Session
    st = GuiSettings.default(ROOT)
    assert st.cam_focal_ff_mm == 35.0
    assert st.planner.fov_h_deg == pytest.approx(52.62, abs=0.01) and st.planner.fov_v_deg == pytest.approx(40.70, abs=0.01)
    s = Session(ROOT)
    s.set_param("cam_focal_ff_mm", 135.0)
    p = s.settings.planner
    assert p.fov_h_deg == pytest.approx(14.61, abs=0.01) and p.fov_v_deg == pytest.approx(10.98, abs=0.01)
    assert s.dirty
