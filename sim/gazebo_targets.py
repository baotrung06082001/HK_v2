"""sim/gazebo_targets.py -- Gazebo target model definitions (the "car" entity posed by scenario_node), pure Python.

    python -m sim.gazebo_targets            # regenerate target_zephyr (from ardupilot_gazebo mesh)
    python -m sim.gazebo_targets --fuel     # re-import target_{vtol,cessna,car} from Gazebo Fuel cache (~/.gz/fuel)
                                            #   (pre-download: gz fuel download -u <url in FUEL_SOURCES>)

Target models use a single link with no gravity or joints; scenario_node sets the pose each tick via
/world/chase/set_pose so trajectories are identical regardless of shape (selecting a model does not alter
scenario path, altitude, or speed). Aerial targets optionally include collision geometry and a contact sensor.
Model frame is FLU: +x = direction of travel (matches scenario psi), +z = up.
  * iris   : model://target_iris (hand-authored, ardupilot_gazebo Iris mesh, 0.55 m)
  * vtol   : PX4 "Standard VTOL" (Gazebo Fuel, CC-BY 4.0, Roman Bapst / PX4): X8 wing + 4 lift rotors + pusher
  * plane  : PX4 "rc_cessna" (Gazebo Fuel, CC0): fixed-wing RC Cessna
  * wing   : Zephyr (ardupilot_gazebo flying wing, model://zephyr mesh): source mesh nose -y -> rotated +90 deg about z
  * car    : OpenRobotics "Prius Hybrid" (Gazebo Fuel, CC0): source mesh nose -y -> rotated +90 deg; origin at road surface
Importing from Fuel flattens all visuals onto one link: pose_visual_in_model = pose_link * pose_visual (links without
pose default to model frame per SDF 1.9), drops joints/collisions/sensors/plugins, and copies meshes/textures into
sim/gazebo/models/<name>/.
"""
from __future__ import annotations

import copy
import math
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "sim" / "gazebo" / "models"
FUEL_CACHE = Path.home() / ".gz" / "fuel" / "fuel.gazebosim.org"

from sim.gazebo_targets_uav import UAV_TARGET_META

# option key -> (model directory, GUI label)
TARGETS: Dict[str, Tuple[str, str]] = {
    "iris": ("target_iris", "Iris quadcopter"),
    "vtol": ("target_vtol", "VTOL (PX4 Standard VTOL)"),
    "plane": ("target_cessna", "Fixed-wing plane (RC Cessna)"),
    "wing": ("target_zephyr", "Flying wing (Zephyr)"),
    **{k: (v[0], v[1]) for k, v in UAV_TARGET_META.items()},
    "car": ("target_car", "Car (Toyota Prius)"),
}
DEFAULT_TARGET = "iris"
DRONE_LIKE = ("iris", "vtol", "plane", "wing", *UAV_TARGET_META.keys())   # aerial targets for YOLO detector

# model directory -> (Fuel cache relative path, download URL, license/author, extra yaw [rad], skipped visuals)
FUEL_SOURCES: Dict[str, Tuple[str, str, str, float, Tuple[str, ...]]] = {
    "target_vtol": ("px4/models/standard vtol/1", "https://fuel.gazebosim.org/1.0/PX4/models/Standard VTOL",
                    "CC-BY 4.0, Roman Bapst / PX4 (Gazebo Fuel 'Standard VTOL')", 0.0, ()),
    "target_cessna": ("px4/models/rc_cessna/1", "https://fuel.gazebosim.org/1.0/PX4/models/rc_cessna",
                      "CC0 1.0, PX4 (Gazebo Fuel 'rc_cessna')", 0.0, ("airspeed_visual",)),
    "target_car": ("openrobotics/models/prius hybrid/3", "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Prius Hybrid",
                   "CC0 1.0, Open Robotics (Gazebo Fuel 'Prius Hybrid')", math.pi / 2, ("steering_wheel/visual", "rear_axle/visual")),
}

Pose = Tuple[float, float, float, float, float, float]


# ------------------------------------------------------------------ pose (Gazebo: R = Rz(yaw) * Ry(pitch) * Rx(roll))
def rpy_to_R(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def R_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-6:
        return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])
    return 0.0, p, math.atan2(-R[0, 1], R[1, 1])          # gimbal lock: fold remaining rotation into yaw


def T_of(pose: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*pose[3:6])
    T[:3, 3] = pose[:3]
    return T


def pose_of(T: np.ndarray) -> Pose:
    return (*(float(v) for v in T[:3, 3]), *R_to_rpy(T[:3, :3]))


def parse_pose(el: Optional[ET.Element]) -> Pose:
    """Parse SDF <pose> values (ignores relative_to; see frame_resolver)."""
    if el is None or not (el.text or "").strip():
        return (0.0,) * 6
    v = [float(x) for x in el.text.split()]
    if el.get("degrees") == "true":
        v[3:] = [math.radians(a) for a in v[3:]]
    return tuple(v)  # type: ignore[return-value]


# ------------------------------------------------------------------ procedural SDF
def _f(x: float) -> str:
    s = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _pose(p: Sequence[float]) -> str:
    return "<pose>" + " ".join(_f(v) for v in p) + "</pose>"


def _mesh(name: str, pose: Pose, uri: str, submesh: str) -> str:
    return (f'      <visual name="{name}">{_pose(pose)}<geometry><mesh><uri>{uri}</uri><submesh><name>{submesh}</name>'
            f"<center>true</center></submesh></mesh></geometry></visual>")


# Aerial target collision & inertial envelopes: model_dir -> (mass_kg, (ixx, iyy, izz), (px, py, pz), (sx, sy, sz))
# Isotropic inertia prevents explicit-Euler gyroscopic blowup (w x Iw = 0) in DART after high-speed impact.
TARGET_COLLISION: Dict[str, Tuple[float, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = {
    "target_vtol": (2.0, (0.14, 0.14, 0.14), (0.0, 0.0, 0.02), (0.85, 1.90, 0.22)),
    "target_cessna": (1.5, (0.08, 0.08, 0.08), (-0.08, 0.0, 0.0), (0.85, 1.05, 0.26)),
    "target_zephyr": (1.5, (0.06, 0.06, 0.06), (-0.05, 0.0, 0.0), (0.55, 1.35, 0.16)),
}

# Visual-only propeller/rotor spin specs (model_dir -> ((visual_name, (ax, ay, az), omega_rad_s), ...))
TARGET_PROPS: Dict[str, Tuple[Tuple[str, Tuple[float, float, float], float], ...]] = {
    "target_iris": (
        ("rotor_0", (0, 0, 1), 37.0),
        ("rotor_1", (0, 0, 1), 37.0),
        ("rotor_2", (0, 0, 1), -37.0),
        ("rotor_3", (0, 0, 1), -37.0),
    ),
    "target_vtol": (
        ("rotor_0__rotor_0_visual", (0, 0, 1), 35.0),
        ("rotor_1__rotor_1_visual", (0, 0, 1), 35.0),
        ("rotor_2__rotor_2_visual", (0, 0, 1), -35.0),
        ("rotor_3__rotor_3_visual", (0, 0, 1), -35.0),
        ("rotor_puller__rotor_puller_visual", (1, 0, 0), 33.0),
    ),
    "target_cessna": (
        ("rotor_puller__rotor_puller_visual", (1, 0, 0), 33.0),
    ),
    "target_zephyr": (
        ("propeller", (1, 0, 0), 35.0),
    ),
}


def prop_spin_plugin_xml(model_name: str, link: str = "body") -> str:
    specs = TARGET_PROPS.get(model_name)
    if not specs:
        return ""
    lines = [f'    <plugin filename="PropSpin" name="drone_chase::PropSpin">',
             f'      <link_name>{link}</link_name>']
    for vis, (ax, ay, az), omega in specs:
        lines.append(f'      <prop><visual>{vis}</visual><axis>{_f(ax)} {_f(ay)} {_f(az)}</axis><omega>{_f(omega)}</omega></prop>')
    lines.append("    </plugin>")
    return "\n" + "\n".join(lines)


def _model(name: str, comment: str, visuals: List[str]) -> str:
    body = "\n".join(visuals)
    if name in TARGET_COLLISION:
        mass, (ixx, iyy, izz), (px, py, pz), (sx, sy, sz) = TARGET_COLLISION[name]
        inertial_xml = (
            f"<kinematic>false</kinematic>\n      <gravity>false</gravity>\n"
            f"      <inertial>\n"
            f"        <mass>{_f(mass)}</mass>\n"
            f"        <inertia><ixx>{_f(ixx)}</ixx><ixy>0</ixy><ixz>0</ixz><iyy>{_f(iyy)}</iyy><iyz>0</iyz><izz>{_f(izz)}</izz></inertia>\n"
            f"      </inertial>\n"
            f'      <collision name="body_collision">\n'
            f"        <pose>{_f(px)} {_f(py)} {_f(pz)} 0 0 0</pose>\n"
            f"        <geometry><box><size>{_f(sx)} {_f(sy)} {_f(sz)}</size></box></geometry>\n"
            f"        <surface>\n"
            f"          <bounce><restitution_coefficient>0.05</restitution_coefficient><threshold>0.0</threshold></bounce>\n"
            f"          <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>\n"
            f"          <contact><ode><soft_cfm>0.005</soft_cfm><soft_erp>0.2</soft_erp></ode></contact>\n"
            f"        </surface>\n"
            f"      </collision>\n"
            f'      <sensor name="impact_contact" type="contact">\n'
            f"        <contact>\n"
            f"          <collision>body_collision</collision>\n"
            f"        </contact>\n"
            f"        <always_on>true</always_on>\n"
            f"        <update_rate>200</update_rate>\n"
            f"      </sensor>"
        )
    else:
        inertial_xml = "<gravity>false</gravity>\n      <inertial><mass>1.0</mass></inertial>"
    note = (
        'Aerial target: scenario_node sets pose before impact; collision + contact sensor enabled for physical impact simulation. +x = forward.'
        if name in TARGET_COLLISION else
        'VISUAL ONLY: no gravity, no collision; scenario_node sets pose (entity "car" in world). +x = forward.'
    )
    plugin_xml = prop_spin_plugin_xml(name)
    return f"""<?xml version="1.0"?>
<!--
  {comment}
  AUTO-GENERATED by sim/gazebo_targets.py; edit there, do not hand-edit.
  {note}
-->
<sdf version="1.9">
  <model name="{name}">
    <static>false</static>
    <link name="body">
      {inertial_xml}
{body}
    </link>{plugin_xml}
  </model>
</sdf>
"""


def zephyr_visuals() -> List[str]:
    """Zephyr mesh (ardupilot_gazebo model://zephyr/meshes/wing.dae): nose -y, z up -> rotate yaw +90 deg: (x, y) -> (-y, x).
    Propeller/flap offsets match ardupilot_gazebo/models/zephyr/model.sdf (propeller link pitch 90 deg -> rpy (0, 90 deg, 90 deg))."""
    uri, h = "model://zephyr/meshes/wing.dae", math.pi / 2
    return [
        _mesh("wing", (0, 0, 0, 0, 0, h), uri, "Wing"),
        _mesh("propeller", (-0.07, 0, 0.008, 0, h, h), uri, "Propeller"),
        _mesh("flap_left", (-0.239, 0.453, 0.007, 0, 0, h), uri, "Flap_Left"),
        _mesh("flap_right", (-0.239, -0.453, 0.007, 0, 0, h), uri, "Flap_Right"),
    ]


def target_sdfs() -> Dict[str, str]:
    """Procedurally generated models (no Fuel required): directory -> model.sdf."""
    return {"target_zephyr": _model("target_zephyr", "Zephyr flying-wing target (ardupilot_gazebo mesh).",
                                    zephyr_visuals())}


def model_config(name: str, desc: str) -> str:
    return (f'<?xml version="1.0"?>\n<model>\n  <name>{name}</name>\n  <version>1.0</version>\n'
            f"  <sdf version=\"1.9\">model.sdf</sdf>\n  <description>{desc}</description>\n</model>\n")


# ------------------------------------------------------------------ import Fuel models as visual-only targets
def frame_resolver(model: ET.Element):
    """Map link/joint/frame name -> 4x4 transform T in model frame. SDF defaults: link/frame relative to model,
    joint relative to child link; <pose relative_to="X"> resolves recursively against frame X."""
    els = {}
    for tag in ("link", "joint", "frame"):
        for e in model.findall(tag):
            els[e.get("name")] = e
    cache: Dict[str, np.ndarray] = {"__model__": np.eye(4)}

    def T(name: str, depth: int = 0) -> np.ndarray:
        if name in cache:
            return cache[name]
        if depth > 32 or name not in els:
            raise ValueError(f"cannot resolve frame {name!r}")
        e = els[name]
        pe = e.find("pose")
        rel = pe.get("relative_to") if pe is not None else None
        if not rel:
            rel = e.findtext("child").strip() if e.tag == "joint" else (e.get("attached_to") if e.tag == "frame" else None)
        base = T(rel, depth + 1) if rel else np.eye(4)
        cache[name] = base @ T_of(parse_pose(pe))
        return cache[name]
    return T


def flatten_visuals(src_sdf: Path, dst_name: str, yaw: float = 0.0, skip: Sequence[str] = ()) -> List[ET.Element]:
    """Flatten all <visual> elements of a Fuel model into model frame (plus extra yaw about z), rewriting mesh URIs to model://dst_name/meshes/."""
    root = ET.parse(src_sdf).getroot()
    model = root.find("model")
    pre = T_of((0, 0, 0, 0, 0, yaw))
    resolve = frame_resolver(model)
    out = []
    for link in model.findall("link"):
        L = resolve(link.get("name"))
        for v in link.findall("visual"):
            key = f"{link.get('name')}/{v.get('name')}"
            if v.get("name") in skip or key in skip:
                continue
            nv = ET.Element("visual", name=f"{link.get('name')}__{v.get('name')}")
            pe = ET.SubElement(nv, "pose")
            pe.text = " ".join(_f(x) for x in pose_of(pre @ L @ T_of(parse_pose(v.find("pose")))))
            for child in v:
                if child.tag != "pose":
                    nv.append(copy.deepcopy(child))
            for u in nv.iter("uri"):
                t = (u.text or "").strip()
                if "/files/meshes/" in t:
                    u.text = f"model://{dst_name}/meshes/" + t.split("/files/meshes/", 1)[1]
                elif t.startswith("meshes/"):
                    u.text = f"model://{dst_name}/" + t
            out.append(nv)
    return out


def fuel_model_sdf(dst_name: str, src_dir: Path) -> str:
    _, url, lic, yaw, skip = FUEL_SOURCES[dst_name]
    vis = flatten_visuals(Path(src_dir) / "model.sdf", dst_name, yaw, skip)
    body = []
    for v in vis:
        ET.indent(v, space="  ", level=3)
        body.append("      " + ET.tostring(v, encoding="unicode").rstrip())
    label = {d: lab for d, lab in TARGETS.values()}[dst_name]
    return _model(dst_name, f"Target {label}: imported from {url}\n  License: {lic}."
                  + (f" Extra yaw rotation {math.degrees(yaw):.0f} deg (source mesh nose -y)." if yaw else ""), body)


def import_fuel(models_dir: Path = MODELS_DIR, cache: Path = FUEL_CACHE) -> List[Path]:
    out = []
    for d, (rel, url, lic, _, _) in FUEL_SOURCES.items():
        src = Path(cache) / rel
        if not (src / "model.sdf").exists():
            raise FileNotFoundError(f"{src} missing; run: gz fuel download -u \"{url}\"")
        dst = Path(models_dir) / d
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for sub in ("meshes", "materials"):
            if (src / sub).exists():
                shutil.copytree(src / sub, dst / sub)
        (dst / "model.sdf").write_text(fuel_model_sdf(d, src))
        label = {k: lab for k, lab in TARGETS.values()}[d]
        (dst / "model.config").write_text(model_config(d, f"{label} -- visual-only chase target. Source: {url}. "
                                                          f"License: {lic}"))
        out.append(dst)
    return out


def write_all(models_dir: Path = MODELS_DIR) -> List[Path]:
    labels = {d: lab for d, lab in TARGETS.values()}
    out = []
    for d, sdf in target_sdfs().items():
        p = Path(models_dir) / d
        p.mkdir(parents=True, exist_ok=True)
        (p / "model.sdf").write_text(sdf)
        (p / "model.config").write_text(model_config(d, labels[d] + " -- visual-only chase target"))
        out.append(p)
    return out


if __name__ == "__main__":
    for p in (import_fuel() if "--fuel" in sys.argv[1:] else write_all()):
        print("wrote", p)
