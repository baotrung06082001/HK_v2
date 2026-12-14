"""Tests for KSISR (sim/gazebo_vehicle.py): physics design, generated model/param sync, camera model, and GUI launch."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from sim import gazebo_vehicle as gv

ROOT = Path(__file__).resolve().parents[1]


def test_design_meets_spec():
    d = gv.design()
    s = d.spec
    assert (s.mass_kg, s.twr, s.tilt_at_vmax_deg, s.drag_area_m2) == (3.5, 5.5, 78.0, 0.10)
    # Static TWR at full throttle: 4 * k_T * omega_max^2 = 5.5 * m * g
    w = gv.omega_ss(1.0, d)
    assert w == pytest.approx(s.omega_max_radps, rel=1e-6)
    assert 4 * d.thrust_coef * w * w / (s.mass_kg * gv.G) == pytest.approx(5.5, rel=1e-9)
    T_h = 4 * d.thrust_coef * gv.omega_ss(d.c_hover, d) ** 2
    assert T_h == pytest.approx(s.mass_kg * gv.G, rel=1e-6)
    assert d.torque_coef / d.thrust_coef == pytest.approx(s.yaw_torque_per_thrust_m)
    assert d.drag_coef == pytest.approx(0.5 * gv.RHO * 0.10)
    # Force balance at 78 deg: without rotor drag equals sqrt(mg tan(beta) / kd); with rotor drag slightly lower (SITL 47.47 m/s, CdA 0.10)
    ideal = math.sqrt(3.5 * gv.G * math.tan(math.radians(78)) / d.drag_coef)
    assert gv.level_speed(78, gv.KsisrSpec(rotor_drag_coef=0.0), d.thrust_coef) == pytest.approx(ideal, rel=1e-6)
    assert 0.9 * ideal < d.v_max_mps < ideal
    assert d.v_max_mps == pytest.approx(gv.MEASURED["v_level_max_mps"], rel=0.02)          # design matches measurement
    # ArduCopter allows leaning up to acos(hover_throttle / 0.8) in AltHold: must be >= 78 deg
    assert gv.althold_lean_limit_deg(d) >= 78.0
    # Rotor PID stable at 1 ms step, motor time constant ~25 ms
    assert d.p_gain * 0.001 / s.rotor_izz < 0.5
    tau = s.rotor_izz / (d.p_gain + s.joint_damping + 2 * d.torque_coef * d.omega_hover_radps)
    assert tau == pytest.approx(s.motor_tau_s, rel=1e-6)
    assert d.cmd_max_nm > s.joint_damping * w + d.torque_coef * w * w
    assert s.body_mass_kg + 4 * s.rotor_mass_kg + s.imu_mass_kg + s.cam_mass_kg == pytest.approx(3.5)


def test_spec_validation():
    with pytest.raises(ValueError):
        gv.KsisrSpec(arm_m=0.07)                  # 15 cm props collide
    with pytest.raises(ValueError):
        gv.KsisrSpec(mass_kg=0.1)                 # rotors/IMU/camera heavier than total mass
    with pytest.raises(ValueError):
        gv.design(gv.KsisrSpec(motor_tau_s=10.0))
    with pytest.raises(ValueError):
        gv.KsisrSpec(tilt_at_vmax_deg=80.0, twr=5.5)        # 1/cos(80 deg) = 5.76 > TWR: cannot hold altitude
    with pytest.raises(ValueError):                        # ArduCopter: acos(hover_throttle / 0.8) < 78 deg at low TWR
        gv.ardupilot_params(gv.design(gv.KsisrSpec(twr=5.0, tilt_at_vmax_deg=78.0)))


def test_repo_files_match_generator(tmp_path):
    """sim/gazebo/models/ksisr* and sim/gazebo/ksisr_sitl.parm must match generator output (python -m sim.gazebo_vehicle)."""
    gv.write_all(tmp_path / "models", tmp_path / "k.parm")
    for name in ("ksisr", "ksisr_fixed_cam"):
        for f in ("model.sdf", "model.config"):
            assert (tmp_path / "models" / name / f).read_text() == (gv.MODELS_DIR / name / f).read_text(), \
                f"{name}/{f} out of sync with generator: run python -m sim.gazebo_vehicle"
    assert (tmp_path / "k.parm").read_text() == gv.PARM_PATH.read_text()
    for rel in (gv.BODY_MESH_REL, gv.NACELLE_MESH_REL, gv.ARM_WING_MESH_REL, gv.TAIL_FIN_MESH_REL):
        assert (tmp_path / "models" / "ksisr" / rel).read_bytes() == (gv.MODELS_DIR / "ksisr" / rel).read_bytes(), rel


def _stl(raw):
    import struct
    import numpy as np
    n = struct.unpack("<I", raw[80:84])[0]
    assert len(raw) == 84 + 50 * n
    return np.array([struct.unpack("<12f", raw[84 + 50 * k:84 + 50 * k + 48]) for k in range(n)])


def _outward(tri, inside):
    import numpy as np
    c = tri[:, 3:].reshape(-1, 3, 3).mean(axis=1)
    return bool(np.all(np.einsum("ij,ij->i", tri[:, :3], c - inside) > 0))


def test_rugby_body_pusher_geometry():
    """Interceptor geometry (500 mm x Ø140 mm fuselage, NACA 0018 airfoil wing struts, bullet nacelles,
    boat-tail fins, 350 mm opposite motor spacing, Ø190 mm pusher props with collision discs, CG at rotor plane)."""
    import numpy as np
    s = gv.KsisrSpec()
    assert 2 * math.sqrt(2) * s.arm_m == pytest.approx(0.35) and s.prop_diameter_m == 0.19
    assert (s.body_height_m, s.body_diameter_m) == (0.50, 0.14)
    tri = _stl(gv.body_mesh_stl(s))
    v = tri[:, 3:].reshape(-1, 3)
    assert v[:, 2].max() - v[:, 2].min() == pytest.approx(0.50, abs=1e-6)
    assert v[:, 2].max() == pytest.approx(s.body_top_z_m, abs=1e-6)
    assert v[:, 2].min() == pytest.approx(s.body_bottom_z_m, abs=1e-6)
    assert 2 * np.hypot(v[:, 0], v[:, 1]).max() == pytest.approx(0.14, abs=1e-6)
    assert 2 * s.body_radius_at(s.body_bottom_z_m) == pytest.approx(s.body_base_diameter_m, abs=1e-6)
    # Closed outward-normal verification via signed volume > 0
    def _signed_vol(t):
        vv = t[:, 3:].reshape(-1, 3, 3)
        return float(np.sum(np.einsum("ij,ij->i", vv[:, 0], np.cross(vv[:, 1], vv[:, 2]))) / 6.0)
    assert _signed_vol(tri) > 0.0
    # Bullet motor nacelle mesh
    tn = _stl(gv.nacelle_mesh_stl(s))
    vn = tn[:, 3:].reshape(-1, 3)
    top = vn[:, 2].max()
    assert top == pytest.approx(s.nacelle_body_top_z_m + s.nacelle_nose_m - s.arm_z_m, abs=1e-6)
    assert 2 * np.hypot(vn[:, 0], vn[:, 1]).max() == pytest.approx(s.nacelle_diameter_m, abs=1e-6)
    assert np.hypot(vn[vn[:, 2] > top - 1e-6][:, 0], vn[vn[:, 2] > top - 1e-6][:, 1]).max() < 1e-9
    assert _signed_vol(tn) > 0.0
    # NACA 0018 airfoil wing strut & NACA 0012 tail fin meshes
    tw = _stl(gv.arm_wing_mesh_stl(s))
    vw = tw[:, 3:].reshape(-1, 3)
    assert vw[:, 0].max() == pytest.approx(math.sqrt(2) * s.arm_m, abs=1e-6)
    assert vw[:, 2].min() > s.rotor_z_m  # wing clears pusher propeller plane
    assert _signed_vol(tw) > 0.0
    tf = _stl(gv.tail_fin_mesh_stl(s))
    assert _signed_vol(tf) > 0.0
    assert s.rotor_z_m < s.nacelle_bottom_z_m < s.arm_z_m
    # Clearances: props clear body, props clear each other, props clear ground
    assert math.sqrt(2) * s.arm_m - 0.095 > s.body_radius_at(s.rotor_z_m) + 0.005
    assert 2 * s.arm_m > 1.05 * 0.19
    assert gv.spawn_z() == pytest.approx(-s.body_bottom_z_m + 0.005) and s.rotor_z_m > s.body_bottom_z_m
    cyl = gv.body_collision_cylinders(s)
    assert cyl[0][0] - cyl[0][2] / 2 == pytest.approx(s.body_bottom_z_m)
    assert cyl[0][1] == pytest.approx(s.body_radius_at(s.body_bottom_z_m))
    # Preserve reference inertia
    assert gv.design().inertia == pytest.approx((0.0252103, 0.0302073, 0.0510343), rel=1e-5)
    m = ET.fromstring(gv.model_sdf(gv.design())).find("model")
    bl = m.find("link[@name='base_link']")
    assert bl.find("visual[@name='body']/geometry/mesh/uri").text == "model://ksisr/meshes/body.stl"
    assert [x.find("geometry/mesh/uri").text for x in bl.findall("visual") if x.get("name").startswith("arm_")] == \
        ["model://ksisr/meshes/arm_wing.stl"] * 4
    assert [x.find("geometry/mesh/uri").text for x in bl.findall("visual") if x.get("name").startswith("nacelle")] == \
        ["model://ksisr/meshes/nacelle.stl"] * 4
    assert [x.find("geometry/mesh/uri").text for x in bl.findall("visual") if x.get("name").startswith("tail_fin_")] == \
        ["model://ksisr/meshes/tail_fin.stl"] * 4
    # Full collision envelope: body + 4 airfoil arms + 4 nacelles + 4 Ø190 mm propeller discs
    col_names = {c_.get("name") for c_ in bl.findall("collision")}
    for i in range(4):
        assert f"arm_collision_{i}" in col_names
        assert f"nacelle_collision_{i}" in col_names
        assert f"prop_collision_{i}" in col_names
        assert float(bl.find(f"collision[@name='prop_collision_{i}']/geometry/cylinder/radius").text) == pytest.approx(0.095)
        assert float(m.find(f"link[@name='rotor_{i}']/pose").text.split()[2]) == pytest.approx(s.rotor_z_m)
        assert float(m.find(f"link[@name='rotor_{i}']/visual[@name='prop']/geometry/box/size").text.split()[0]) == 0.19
    assert not [c_ for c_ in bl.findall("collision") if "leg" in c_.get("name") or "foot" in c_.get("name")]
    # Total drone CG == rotor plane center (0, 0, 0)
    cam = ET.fromstring(gv.fixed_cam_sdf(gv.design())).find("model/link[@name='cam_link']")
    def _xyz(el):
        return np.array([float(x) for x in el.text.split()[:3]]) if el is not None else np.zeros(3)
    parts = [(float(l_.find("inertial/mass").text), _xyz(l_.find("pose")) + _xyz(l_.find("inertial/pose")))
             for l_ in m.findall("link")]
    parts.append((float(cam.find("inertial/mass").text), np.array([float(x) for x in cam.find("pose").text.split()[:3]])))
    M = sum(mm for mm, _ in parts)
    com = sum(mm * pp for mm, pp in parts) / M
    rotors = np.array([[float(x) for x in m.find(f"link[@name='rotor_{i}']/pose").text.split()[:3]] for i in range(4)])
    assert M == pytest.approx(3.5) and np.allclose(com, rotors.mean(axis=0), atol=1e-7)
    assert np.allclose(rotors[:, 2], 0.0)


def test_model_sdf_structure():
    d = gv.design()
    root = ET.fromstring(gv.model_sdf(d))
    m = root.find("model")
    assert m.get("name") == "ksisr"
    mass = sum(float(l.find("inertial/mass").text) for l in m.findall("link"))
    assert mass + d.spec.cam_mass_kg == pytest.approx(3.5)
    plug = m.find("plugin[@name='ArduPilotPlugin']")
    ch = plug.findall("control")
    assert [c.get("channel") for c in ch] == ["0", "1", "2", "3"]
    mult = [float(c.find("multiplier").text) for c in ch]
    assert mult[0] > 0 and mult[1] > 0 and mult[2] < 0 and mult[3] < 0          # 1,2 CCW; 3,4 CW (ArduCopter quad X)
    pos = [tuple(float(v) for v in m.find(f"link[@name='rotor_{i}']/pose").text.split()[:2]) for i in range(4)]
    assert [(math.copysign(1, x), math.copysign(1, y)) for x, y in pos] == [(1, -1), (-1, 1), (1, 1), (-1, -1)]
    prop = m.find("plugin[@name='drone_chase::KsisrPropulsion']")
    assert prop.get("filename") == "KsisrPropulsion"
    assert float(prop.find("thrust_coef").text) == pytest.approx(d.thrust_coef, rel=1e-5)
    assert float(prop.find("body_drag_area").text) == 0.10 and float(prop.find("pitch_speed").text) == 0.0
    assert [r.find("joint").text for r in prop.findall("rotor")] == [f"rotor_{i}_joint" for i in range(4)]
    assert not m.findall("plugin[@name='gz::sim::systems::LiftDrag']")
    assert plug.find("imuName").text == "imu_link::imu_sensor"


def test_parm_and_planner_dynamics():
    d = gv.design()
    p = gv.ardupilot_params(d)
    assert p["ANGLE_MAX"] == 7800 and p["MOT_SPIN_MAX"] == 1.0
    assert p["WPNAV_SPEED"] > 100 * d.v_max_mps
    assert p["MOT_THST_HOVER"] == pytest.approx(gv.MEASURED["hover_throttle"], abs=0.02)   # SITL measured 14.4%
    dyn = gv.planner_dynamics(d)
    from core.planner_api import PlannerParams
    prm = PlannerParams(**dyn)                                      # valid params
    assert prm.v_max_mps <= gv.MEASURED["v_level_max_mps"] and prm.tilt_max_deg == 78.0
    assert prm.drag_per_m == gv.MEASURED["drag_quad_per_m"] and prm.drag_lin_per_s == gv.MEASURED["drag_lin_per_s"]
    # Planner terminal speed at 78 deg (a_drag = (c_lin + c_d * v) * v) matches measured speed within tolerance
    from core.planner_api import drag_terminal_speed
    v_t = drag_terminal_speed(gv.G * math.tan(math.radians(78)), prm)
    assert v_t == pytest.approx(gv.MEASURED["v_level_max_mps"], rel=0.025)
    assert prm.thrust_acc_max_mps2 == pytest.approx(5.5 * gv.G, rel=1e-3)
    assert gv.spawn_z() > -d.spec.body_bottom_z_m


def test_camera_model_for_ksisr(tmp_path):
    from sim.gazebo_model import write_camera_model
    out = write_camera_model(tmp_path, cam_tilt_deg=20.0, fov_h_deg=90.0, fov_v_deg=60.0, vehicle="ksisr")
    assert out.name == "ksisr_fixed_cam"
    root = ET.parse(out / "model.sdf").getroot()
    link = root.find("./model/link[@name='cam_link']")
    assert float(link.find("pose").text.split()[4]) == 20.0
    assert root.find("./model/include/uri").text == "model://ksisr"
    assert root.find("./model/joint/parent").text == "ksisr::base_link"
    with pytest.raises(ValueError):
        write_camera_model(tmp_path, 20.0, 90.0, 60.0, vehicle="nope")


def test_build_launch_ksisr(tmp_path):
    from core.geo import GeoFrame
    from gui.gazebo_launch import GazeboOptions, build_launch
    from gui.params import GuiSettings
    s = GuiSettings.default(ROOT)
    scn = ROOT / "configs" / "scenarios_long" / "straight_long.yaml"
    plan = build_launch(ROOT, s, GeoFrame.from_json(ROOT / "configs" / "origin.json"), scn, 1,
                        ROOT / "configs" / "link_long_range.yaml", (400.0, 0.0, 0.0),
                        GazeboOptions(log_dir=tmp_path, vehicle="ksisr"))
    a = plan.argv
    assert a[a.index("--vehicle") + 1] == "ksisr"
    assert (tmp_path / "models" / "ksisr_fixed_cam" / "model.sdf").exists()
    dyn = gv.planner_dynamics(gv.design())
    assert plan.planner.v_max_mps == dyn["v_max_mps"] and plan.planner.tilt_max_deg == 78.0
    assert plan.planner.drag_per_m == gv.MEASURED["drag_quad_per_m"]
    assert plan.planner.drag_lin_per_s == gv.MEASURED["drag_lin_per_s"]
    chase = a[a.index("--") + 1:]
    assert f"planner.drag_lin_per_s:={gv.MEASURED['drag_lin_per_s']!r}" in chase      # forwarded to chase_node
    assert f"planner.v_max_mps:={dyn['v_max_mps']!r}" in chase and "planner.tilt_max_deg:=78.0" in chase
    assert not any("exceeds" in w for w in plan.warnings)
    with pytest.raises(ValueError):
        build_launch(ROOT, s, GeoFrame.from_json(ROOT / "configs" / "origin.json"), scn, 1,
                     ROOT / "configs" / "link_long_range.yaml", (400.0, 0.0, 0.0), GazeboOptions(log_dir=tmp_path, vehicle="x"))


def test_run_chase_sim_builds_ksisr_world(tmp_path):
    """KSISR world substitution snippet in run_chase_sim.sh replaces model URI, entity name, and spawn Z."""
    import subprocess
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    seg = sh[sh.index("    sed -e "):sh.index('    WORLD="$LOG_DIR/chase_ksisr.sdf"')]
    script = f'set -e\nWORLD={ROOT}/sim/gazebo/worlds/chase.sdf\nLOG_DIR={tmp_path}\nSPAWN_Z={gv.spawn_z()}\n' + seg
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    w = ET.parse(tmp_path / "chase_ksisr.sdf").getroot()
    inc = [i for i in w.iter("include") if i.find("uri").text == "model://ksisr_fixed_cam"]
    assert len(inc) == 1 and inc[0].find("name").text == "KSISR"
    assert float(inc[0].find("pose").text.split()[2]) == pytest.approx(gv.spawn_z())


def test_propulsion_plugin_builds_and_exports_symbol(tmp_path):
    """sim/gazebo/plugins/KsisrPropulsion.cc builds (requires libgz-sim8-dev) and exports drone_chase::KsisrPropulsion."""
    import shutil
    import subprocess
    if shutil.which("cmake") is None or not Path("/usr/include/gz/sim8").exists():
        pytest.skip("cmake or libgz-sim8-dev not available")
    src = ROOT / "sim" / "gazebo" / "plugins"
    b = tmp_path / "build"
    r = subprocess.run(["cmake", "-S", str(src), "-B", str(b), "-DCMAKE_BUILD_TYPE=Release"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    r = subprocess.run(["cmake", "--build", str(b), "-j4"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    so = b / "libKsisrPropulsion.so"
    syms = subprocess.run(["nm", "-DC", str(so)], capture_output=True, text=True).stdout
    assert "drone_chase::KsisrPropulsion" in syms


def test_psc_velxy_imax_covers_cruise_drag():
    """ArduPilot horizontal velocity I-term must cover cruise drag; default 10 m/s^2 IMAX is insufficient.
    KSISR CdA 0.10 drag model: d ~= c_lin * v + c_d * v^2."""
    from pathlib import Path
    parm = Path(__file__).resolve().parents[1] / "sim" / "gazebo" / "ksisr_sitl.parm"
    vals = dict(line.split()[:2] for line in parm.read_text().splitlines() if line and not line.startswith("#"))
    imax = float(vals["PSC_VELXY_IMAX"]) / 100.0
    v = 0.97 * gv.MEASURED["v_level_max_mps"]               # KSISR planner v_max
    assert imax >= gv.MEASURED["drag_lin_per_s"] * v + gv.MEASURED["drag_quad_per_m"] * v * v
