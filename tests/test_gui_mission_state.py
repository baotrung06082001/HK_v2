import math

from gui.snapshot import FrameSnapshot, mission_state, phase_segments


def snap(**kw):
    base = dict(t0_s=0.0, t1_s=120.0, t_now_s=5.0, phase="tracking")
    base.update(kw)
    return FrameSnapshot(**base)


def test_states():
    assert mission_state(snap()) == "tracking"
    assert mission_state(snap(phase="go", t_go_s=8.0, t_now_s=10.0)) == "flying"
    assert mission_state(snap(phase="go", t_go_s=8.0, t_now_s=33.0, t_arrive_pred_s=24.8, arrived=True)) == "arrived"
    assert mission_state(snap(phase="go", t_go_s=8.0, t_now_s=40.0, t_arrive_pred_s=24.8)) == "arrived"   # resumed
    assert mission_state(snap(phase="hover", t_go_s=8.0, t_now_s=70.0, t_hover_s=67.0)) == "hover"


def test_segments_are_contiguous_and_end_now():
    s = snap(phase="hover", t_go_s=8.0, t_arrive_pred_s=24.8, t_hover_s=67.0, t_now_s=70.0)
    seg = phase_segments(s)
    assert [k for *_x, k in seg] == ["tracking", "flying", "arrived", "hover"]
    assert seg[0][0] == 0.0 and seg[-1][1] == 70.0
    assert all(math.isclose(a[1], b[0]) for a, b in zip(seg, seg[1:]))
    assert math.isclose(seg[2][0], 8.0 + 24.8)


def test_segments_before_go_and_hover_without_arrival():
    assert phase_segments(snap(t_now_s=0.0)) == [(0.0, 0.0, "tracking")]
    seg = phase_segments(snap(phase="hover", t_go_s=8.0, t_hover_s=60.0, t_now_s=61.0))
    assert [k for *_x, k in seg] == ["tracking", "flying", "hover"]
