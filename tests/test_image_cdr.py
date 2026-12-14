from __future__ import annotations

import struct

import numpy as np
import pytest

from ros2_nodes.codec import image_from_cdr


def _encode(sec, nsec, frame_id, h, w, enc, step, data, little=True):
    e = "<" if little else ">"
    out = bytearray(b"\x00\x01\x00\x00" if little else b"\x00\x00\x00\x00")

    def align4():
        out.extend(b"\0" * ((-(len(out) - 4)) % 4))

    def string(s):
        align4()
        bs = s.encode() + b"\0"
        out.extend(struct.pack(e + "I", len(bs)) + bs)

    out.extend(struct.pack(e + "iI", sec, nsec))
    string(frame_id)
    align4()
    out.extend(struct.pack(e + "II", h, w))
    string(enc)
    out.append(0)
    align4()
    out.extend(struct.pack(e + "II", step, len(data)))
    out.extend(data)
    return bytes(out)


@pytest.mark.parametrize("frame_id,enc", [("", "rgb8"), ("cam", "rgb8"), ("camera_link_x", "bgr8"), ("ab", "rgb8")])
@pytest.mark.parametrize("little", [True, False])
def test_decode_matches_pixels(frame_id, enc, little):
    rng = np.random.default_rng(1)
    h, w, pad = 5, 7, 3
    img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    src = img[..., ::-1] if enc == "bgr8" else img
    rows = np.zeros((h, 3 * w + pad), np.uint8)
    rows[:, :3 * w] = src.reshape(h, 3 * w)
    raw = _encode(1234, 500_000_000, frame_id, h, w, enc, 3 * w + pad, rows.tobytes(), little)
    t, a = image_from_cdr(raw)
    assert t == pytest.approx(1234.5)
    assert a.shape == (h, w, 3) and a.dtype == np.uint8
    np.testing.assert_array_equal(a, img)


def test_negative_sec_and_unsupported_encoding():
    raw = _encode(-2, 0, "", 1, 1, "rgb8", 3, b"\x01\x02\x03")
    assert image_from_cdr(raw)[0] == -2.0
    assert image_from_cdr(_encode(0, 0, "", 1, 1, "mono8", 1, b"\x01")) is None
    assert image_from_cdr(_encode(0, 0, "", 2, 2, "rgb8", 6, b"\x00" * 6)) is None     # truncated payload
    assert image_from_cdr(b"\x00") is None


def test_contiguous_rgb8_is_zero_copy_view():
    h, w = 4, 6
    raw = _encode(0, 0, "f", h, w, "rgb8", 3 * w, bytes(range(h * w * 3)))
    _, a = image_from_cdr(raw)
    assert a.flags["C_CONTIGUOUS"] and not a.flags["OWNDATA"]


def test_camera_view_accepts_readonly_view():
    """CameraView.set_frame accepts read-only views from image_from_cdr without copying."""
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from gui.camera_view import CameraView
    QApplication.instance() or QApplication([])
    h, w = 3, 4
    raw = _encode(0, 0, "", h, w, "rgb8", 3 * w, bytes(range(h * w * 3)))
    t, a = image_from_cdr(raw)
    v = CameraView()
    v.set_frame(a, t, 1)
    assert v.has_image and v._img.width() == w and v._img.height() == h
    assert v._img.pixelColor(1, 0).red() == 3


def test_matches_rclpy_serialization():
    rclpy_ser = pytest.importorskip("rclpy.serialization")
    msg_mod = pytest.importorskip("sensor_msgs.msg")
    m = msg_mod.Image()
    m.header.stamp.sec, m.header.stamp.nanosec, m.header.frame_id = 77, 250_000_000, "cam_link"
    m.height, m.width, m.encoding, m.step = 2, 3, "rgb8", 9
    m.data = bytes(range(18))
    t, a = image_from_cdr(rclpy_ser.serialize_message(m))
    assert t == pytest.approx(77.25)
    np.testing.assert_array_equal(a.reshape(-1), np.arange(18, dtype=np.uint8))
