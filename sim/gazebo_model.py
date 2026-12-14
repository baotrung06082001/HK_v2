from __future__ import annotations

import math
import re
import shutil
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "iris_fixed_cam"
MODELS_DIR = ROOT / "sim" / "gazebo" / "models"
TEMPLATE_DIR = MODELS_DIR / MODEL_NAME
CAM_MODELS = {"iris": "iris_fixed_cam", "ksisr": "ksisr_fixed_cam"}     # Gazebo vehicle -> camera-equipped model (shared cam_link layout)
# Camera sensor: 1440 x 1080 global shutter at 60.3 fps (Gazebo renders instantaneously; vertical FOV follows 4:3 aspect).
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_RATE_HZ = 1440, 1080, 60.3


def sensor_vfov_deg(fov_h_deg: float, width: int = CAMERA_WIDTH, height: int = CAMERA_HEIGHT) -> float:
    """Vertical FOV (deg) of a width x height square-pixel sensor with horizontal FOV fov_h_deg."""
    return math.degrees(2.0 * math.atan(math.tan(math.radians(fov_h_deg) / 2.0) * height / width))


def camera_image_size(fov_h_deg: float, fov_v_deg: float, width: int = 960) -> tuple:
    if not (0.0 < fov_h_deg < 170.0 and 0.0 < fov_v_deg < 170.0):
        raise ValueError("FOV ∈ (0, 170)°")
    h = width * math.tan(math.radians(fov_v_deg) / 2) / math.tan(math.radians(fov_h_deg) / 2)
    h = max(2 * int(round(h / 2)), 16)
    if h > 4 * width:
        raise ValueError("vertical FOV too large relative to horizontal FOV")
    return int(width), int(h)


def write_camera_model(dst_models_dir: Path, cam_tilt_deg: float, fov_h_deg: float, fov_v_deg: float,
                       width: int = CAMERA_WIDTH, rate_hz: float = CAMERA_RATE_HZ, vehicle: str = "iris",
                       height: Optional[int] = None, gimbal: bool = False, gimbal_min_deg: float = -90.0,
                       gimbal_max_deg: float = 90.0) -> Path:
    """Write <dst_models_dir>/<iris|ksisr>_fixed_cam/{model.config, model.sdf} and return the model directory.

    If height is None, derive it from fov_v_deg; otherwise height is fixed and fov_v_deg is ignored (use sensor_vfov_deg).
    """
    if vehicle not in CAM_MODELS:
        raise ValueError(f"vehicle ∈ {sorted(CAM_MODELS)}")
    name = CAM_MODELS[vehicle]
    tdir = MODELS_DIR / name
    if not -90.0 <= cam_tilt_deg <= 90.0:
        raise ValueError("cam_tilt_deg ∈ [-90, 90]")
    w, h = camera_image_size(fov_h_deg, fov_v_deg, width) if height is None else (int(width), int(height))
    sdf = (tdir / "model.sdf").read_text(encoding="utf-8")
    subs = [
        (r'(<link name="cam_link">\s*<pose degrees="true">)([^<]*)(</pose>)',
         lambda m: m.group(1) + _set_pitch(m.group(2), 0.0 if gimbal else cam_tilt_deg) + m.group(3)),
        (r"<horizontal_fov>[^<]*</horizontal_fov>", lambda m: f"<horizontal_fov>{math.radians(fov_h_deg):.7f}</horizontal_fov>"),
        (r"<width>\d+</width>", lambda m: f"<width>{w}</width>"),
        (r"<height>\d+</height>", lambda m: f"<height>{h}</height>"),
        (r"<update_rate>[^<]*</update_rate>", lambda m: f"<update_rate>{rate_hz:g}</update_rate>"),
    ]
    if gimbal:
        if not gimbal_min_deg < gimbal_max_deg:
            raise ValueError("gimbal_min_deg < gimbal_max_deg")
        lo, hi = math.radians(gimbal_min_deg), math.radians(gimbal_max_deg)
        subs += [
            (r'<joint name="cam_joint" type="fixed">(\s*<parent>[^<]*</parent>\s*<child>cam_link</child>)\s*</joint>',
             lambda m: ('<joint name="cam_joint" type="revolute">' + m.group(1) +
                        f"\n      <axis><xyz>0 1 0</xyz><limit><lower>{lo:.7f}</lower><upper>{hi:.7f}</upper>"
                        "<effort>10</effort></limit><dynamics><damping>0.001</damping></dynamics></axis>\n    </joint>\n\n"
                        '    <plugin filename="GimbalLevel" name="drone_chase::GimbalLevel">\n'
                        f"      <joint>cam_joint</joint><link>cam_link</link><pitch_deg>{cam_tilt_deg:g}</pitch_deg>\n"
                        f"      <lower_deg>{gimbal_min_deg:g}</lower_deg><upper_deg>{gimbal_max_deg:g}</upper_deg>"
                        "<gain>40</gain><max_rate_dps>600</max_rate_dps>\n    </plugin>")),
        ]
    for pat, rep in subs:
        sdf, n = re.subn(pat, rep, sdf, count=1)
        if n != 1:
            raise RuntimeError(f"template model structure changed, pattern not found: {pat!r}")
    out = Path(dst_models_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tdir / "model.config", out / "model.config")
    (out / "model.sdf").write_text(sdf, encoding="utf-8")
    return out


def _set_pitch(pose: str, pitch_deg: float) -> str:
    v = pose.split()
    if len(v) != 6:
        raise RuntimeError("cam_link pose must have 6 numbers")
    v[4] = f"{pitch_deg:g}"
    return " ".join(v)


def main(argv=None) -> None:
    """CLI for run_chase_sim.sh when --model-dir is omitted: generate a camera model matching PlannerParams with optional planner.<field>:=value overrides."""
    import argparse
    from dataclasses import replace
    from core.planner_api import PlannerParams
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--vehicle", default="iris")
    a, rest = ap.parse_known_args(argv)              # Extra ROS args forwarded to chase_node (-p k:=v, --ros-args, ...)
    keys = {"cam_tilt_deg": float, "fov_h_deg": float, "gimbal_min_deg": float, "gimbal_max_deg": float,
            "cam_gimbal": lambda s: s.strip().lower() in ("true", "1", "yes")}
    kw = {}
    for o in rest:
        k, sep, v = o.partition(":=")
        k = k.removeprefix("planner.")
        if sep and k in keys:
            kw[k] = keys[k](v)
    prm = replace(PlannerParams(), **kw)
    out = write_camera_model(Path(a.out), prm.cam_tilt_deg, prm.fov_h_deg, sensor_vfov_deg(prm.fov_h_deg),
                             vehicle=a.vehicle, height=CAMERA_HEIGHT, gimbal=prm.cam_gimbal,
                             gimbal_min_deg=prm.gimbal_min_deg, gimbal_max_deg=prm.gimbal_max_deg)
    print(f"{out} (gimbal={prm.cam_gimbal}, cam_tilt_deg={prm.cam_tilt_deg:g})")


if __name__ == "__main__":
    main()
