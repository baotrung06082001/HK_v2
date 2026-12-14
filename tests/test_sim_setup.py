"""Tests for simulation setup scripts (scripts/sim_setup/).

Always runs bash/python syntax and structural checks. Full Gazebo + SITL + MAVROS end-to-end tests
run only when DRONE_CHASE_E2E=1 (requires built ~/ardupilot, ardupilot_gazebo, ros-humble-mavros).
"""
from __future__ import annotations

import os
import py_compile
import shutil
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from core.planner_api import PlannerParams

SETUP = Path(__file__).resolve().parents[1] / "scripts" / "sim_setup"
SHELL_SCRIPTS = ["install_system_deps.sh", "run_gz_sitl.sh", "e2e_check.sh", "env.sh", "run_chase_sim.sh"]
PY_SCRIPTS = ["sitl_smoke.py", "mavros_check.py"]


@pytest.mark.parametrize("name", SHELL_SCRIPTS)
def test_shell_syntax(name):
    subprocess.run(["bash", "-n", str(SETUP / name)], check=True)


@pytest.mark.parametrize("name", PY_SCRIPTS)
def test_python_compiles(name, tmp_path):
    py_compile.compile(str(SETUP / name), cfile=str(tmp_path / "x.pyc"), doraise=True)


def test_ports_are_consistent():
    """SITL SERIAL0 streams UDP to the port MAVROS listens on; MAVROS runs in /mavros namespace."""
    run = (SETUP / "run_gz_sitl.sh").read_text()
    assert "--serial0 udpclient:127.0.0.1:14550" in run
    assert "fcu_url:=udp://:14550@" in run
    assert "namespace:=mavros" in run
    assert "/mavros/" in (SETUP / "mavros_check.py").read_text()


ROOT = SETUP.parents[1]


def test_world_matches_origin_and_sitl_params_exist():
    """World <spherical_coordinates> matches configs/origin.json (also verified by run_chase_sim.sh)."""
    import json
    import re
    o = json.loads((ROOT / "configs" / "origin.json").read_text())
    w = (ROOT / "sim" / "gazebo" / "worlds" / "chase.sdf").read_text()
    get = lambda tag: float(re.search(f"<{tag}>([^<]+)</{tag}>", w).group(1))
    assert (get("latitude_deg"), get("longitude_deg"), get("elevation")) == (o["lat_deg"], o["lon_deg"], o["alt_m"])
    assert "<world_frame_orientation>ENU</world_frame_orientation>" in w
    parm = (ROOT / "sim" / "gazebo" / "chase_sitl.parm").read_text().split()
    assert "WPNAV_SPEED" in parm and "ANGLE_MAX" in parm
    idx = parm.index("SIM_FLOAT_EXCEPT")
    assert parm[idx + 1] == "0"


def test_target_is_visual_only_iris_named_car():
    """Gazebo target entity is named 'Target' (default model://target_iris) with collision & contact sensor,
    and chase.sdf scene has 200x300 m facility_ground, 5 workshop buildings, 15 m white BASE, and no road."""
    import xml.etree.ElementTree as ET
    w = ET.parse(ROOT / "sim" / "gazebo" / "worlds" / "chase.sdf").getroot()
    inc = [i for i in w.iter("include") if i.findtext("name") == "Target"]
    assert len(inc) == 1 and inc[0].findtext("uri") == "model://target_iris"
    assert not [m for m in w.iter("model") if m.get("name") in ("car", "road")]
    fg = [m for m in w.iter("model") if m.get("name") == "facility_ground"]
    assert len(fg) == 1
    fg_sz = [float(x) for x in fg[0].find("link/visual/geometry/box/size").text.split()]
    assert sorted(fg_sz[:2]) == [200.0, 300.0]
    workshops = [m for m in w.iter("model") if (m.get("name") or "").startswith("workshop_")]
    assert len(workshops) == 5
    for ws in workshops:
        sx, sy, sz = (float(x) for x in ws.find("link/visual/geometry/box/size").text.split())
        assert 5.0 <= sz <= 10.0 and 5.0 <= min(sx, sy) <= 10.0 and 10.0 <= max(sx, sy) <= 15.0
    base = [m for m in w.iter("model") if m.get("name") == "BASE"]
    assert len(base) == 1
    dome_z = float(base[0].find("link/visual[@name='dome']/pose").text.split()[2])
    dome_r = float(base[0].findtext("link/visual[@name='dome']/geometry/sphere/radius"))
    assert dome_z + dome_r == pytest.approx(15.0)
    rgb = [float(x) for x in base[0].findtext("link/visual[@name='body']/material/diffuse").split()[:3]]
    assert min(rgb) >= 0.95
    m = ET.parse(ROOT / "sim" / "gazebo" / "models" / "target_iris" / "model.sdf").getroot()
    links = list(m.iter("link"))
    assert len(links) == 1 and links[0].findtext("gravity") == "false"
    assert links[0].findtext("kinematic") == "false"
    iner = links[0].find("inertial/inertia")
    assert iner is not None
    assert float(iner.findtext("ixx")) == float(iner.findtext("iyy")) == float(iner.findtext("izz"))
    assert links[0].find("collision[@name='body_collision']") is not None
    assert links[0].find("sensor[@name='impact_contact']") is not None
    plugins = list(m.iter("plugin"))
    assert len(plugins) == 1 and plugins[0].get("filename") == "PropSpin" and not list(m.iter("joint"))
    uris = [u.text for u in m.iter("uri")]
    assert "model://iris_with_standoffs/meshes/iris.dae" in uris and sum("iris_prop_" in u for u in uris) == 4
    gz = Path(os.environ.get("ARDUPILOT_GZ_HOME", Path.home() / "ardupilot_gazebo")) / "models"
    if gz.is_dir():
        for u in uris:
            assert (gz / u.removeprefix("model://")).is_file(), u


E2E = pytest.mark.skipif(os.environ.get("DRONE_CHASE_E2E") != "1", reason="set DRONE_CHASE_E2E=1 to run Gazebo+SITL+MAVROS")


@E2E
def test_e2e_gazebo_sitl_mavros(tmp_path):
    assert shutil.which("gz"), "Gazebo not found"
    assert (Path.home() / "ardupilot/build/sitl/bin/arducopter").exists(), "ArduPilot SITL not built"
    r = subprocess.run(["bash", str(SETUP / "e2e_check.sh")], env={**os.environ, "LOG_DIR": str(tmp_path)},
                       capture_output=True, text=True, timeout=420)
    assert r.returncode == 0 and "E2E OK" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]


@E2E
def test_e2e_closed_loop_chase(tmp_path):
    """Full ROS stack: target runs toward BS at 8 m/s, drone takes off, Go after 8 s, evaluated 60 s vs true target."""
    import json
    r = subprocess.run(["bash", str(SETUP / "run_chase_sim.sh"), "--headless", "--closed-loop", "--go-after", "8",
                        "--run-after-go", "60"],
                       env={**os.environ, "LOG_DIR": str(tmp_path)}, capture_output=True, text=True, timeout=400)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("SUMMARY ")]
    assert line, r.stdout[-3000:] + r.stderr[-2000:]
    s = json.loads(line[-1][8:])
    assert s["t_arrive_s"] is not None and s["t_arrive_s"] < 30.0, s        # reaches true target follow point (3 m, 2 m/s)
    assert s["follow_err_median_m"] < 4.0 and s["in_fov_frac"] > 0.7, s
    assert s["d_min_car_m"] > PlannerParams().safe_dist_m, s
    assert s["final_status"]["n_plan_errors"] == 0, s


def test_fixed_camera_model_matches_planner_params():
    """Gazebo camera (sim/gazebo/models/iris_fixed_cam) matches planner camera model: tilt and horizontal/vertical FOV."""
    import math
    import xml.etree.ElementTree as ET
    prm = PlannerParams()
    model = ROOT / "sim" / "gazebo" / "models" / "iris_fixed_cam" / "model.sdf"
    root = ET.parse(model).getroot()
    link = root.find("./model/link[@name='cam_link']")
    pose = [float(x) for x in link.find("pose").text.split()]
    assert link.find("pose").get("degrees") == "true"
    assert pose[3] == 0 and pose[5] == 0 and pose[4] == pytest.approx(prm.cam_tilt_deg)   # +pitch = nose-down (FLU)
    cam = link.find("./sensor[@type='camera']/camera")
    hfov = float(cam.find("horizontal_fov").text)
    w, h = (int(cam.find(f"image/{k}").text) for k in ("width", "height"))
    vfov = 2 * math.atan(math.tan(hfov / 2) * h / w)
    assert math.degrees(hfov) == pytest.approx(prm.fov_h_deg, abs=0.01)
    assert math.degrees(vfov) == pytest.approx(prm.fov_v_deg, abs=0.5)
    j = root.find("./model/joint[@name='cam_joint']")
    assert j.get("type") == "fixed" and j.find("child").text == "cam_link"
    assert "model://iris_fixed_cam" in (ROOT / "sim" / "gazebo" / "worlds" / "chase.sdf").read_text()
    assert "sim/gazebo/models" in (ROOT / "scripts" / "sim_setup" / "env.sh").read_text()
    assert "/chase/camera/image@sensor_msgs/msg/Image" in (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()


def test_run_chase_sim_detect_option():
    """--detect [gpu|cpu] launches detector_node via 'Drone Detection' venv python (path contains space, must be quoted)."""
    import subprocess
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh")]).returncode == 0
    assert '--detect) DETECT=gpu; case "${2:-}" in gpu|cpu)' in sh
    assert '"$DETECT_PY" -m ros2_nodes.detector_node' in sh and 'detector_dir:="$DETECT_DIR"' in sh
    seg = sh[sh.index("while [ $# -gt 0 ]; do"):sh.index("done", sh.index("while [ $# -gt 0 ]; do")) + 4]
    for args, want in (("--detect", "gpu"), ("--detect cpu", "cpu"), ("--detect --rviz", "gpu"), ("", "")):
        r = subprocess.run(["bash", "-c", 'DETECT=""; RVIZ=0; SCN_P=(); VI_P=(); EXTRA=()\n' + seg + '\necho "D=$DETECT"', "x",
                            *args.split()], capture_output=True, text=True)
        assert r.returncode == 0 and r.stdout.strip().endswith(f"D={want}"), (args, r.stdout, r.stderr)
    py = ROOT / "Drone Detection" / ".venv" / "bin" / "python"
    if py.exists():                                         # detector venv can import pure codec/detector_core modules
        r = subprocess.run([str(py), "-c", "import ros2_nodes.codec, ros2_nodes.detector_core"], cwd=ROOT,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_target_models_visual_only_and_up_to_date():
    """sim/gazebo_targets: each target has a valid single-link model matching generator output and valid mesh URIs."""
    import os
    from sim.gazebo_targets import DEFAULT_TARGET, DRONE_LIKE, MODELS_DIR, TARGETS, target_sdfs
    assert DEFAULT_TARGET == "iris" and TARGETS["iris"][0] == "target_iris"
    for d, sdf in target_sdfs().items():
        assert (MODELS_DIR / d / "model.sdf").read_text() == sdf, f"{d}: run python -m sim.gazebo_targets"
    from sim.gazebo_targets import FUEL_CACHE, FUEL_SOURCES, fuel_model_sdf
    for d, (rel, url, lic, _, _) in FUEL_SOURCES.items():          # Fuel-imported models: license recorded and matches cache if present
        assert lic.split()[0] in (MODELS_DIR / d / "model.config").read_text()
        if (FUEL_CACHE / rel / "model.sdf").exists():
            assert (MODELS_DIR / d / "model.sdf").read_text() == fuel_model_sdf(d, FUEL_CACHE / rel), d
    gz_models = Path(os.environ.get("ARDUPILOT_GZ_HOME", Path.home() / "ardupilot_gazebo")) / "models"
    for key, (d, label) in TARGETS.items():
        root = ET.parse(MODELS_DIR / d / "model.sdf").getroot()
        assert ET.parse(MODELS_DIR / d / "model.config").getroot().findtext("name") == d
        links = list(root.iter("link"))
        assert len(links) == 1 and links[0].findtext("gravity") == "false", key
        if key in DRONE_LIKE:
            assert links[0].findtext("kinematic") == "false"
            assert links[0].find("collision[@name='body_collision']") is not None
            assert links[0].find("sensor[@name='impact_contact']") is not None
        else:
            assert not list(root.iter("collision")), key
        assert not list(root.iter("joint")), key
        plugins = list(root.iter("plugin"))
        vis_names = {v.get("name") for v in links[0].findall("visual")}
        prop_targets = {"iris", "vtol", "plane", "wing", "shahed129", "mohajer2", "ababil1", "shahed107", "shahed136"}
        if key in prop_targets:
            assert len(plugins) == 1 and plugins[0].get("filename") == "PropSpin", key
            props = list(plugins[0].findall("prop"))
            assert props, key
            for pr in props:
                vname = pr.findtext("visual")
                assert vname in vis_names, f"{key}: PropSpin visual {vname!r} not in {vis_names}"
                assert abs(float(pr.findtext("omega"))) > 0.0, key
        else:
            assert not plugins, key
        assert len(list(root.iter("visual"))) >= 4, key
        for u in root.iter("uri"):                                  # referenced mesh exists (in repo or ardupilot_gazebo)
            assert u.text.startswith("model://"), u.text
            m = u.text.removeprefix("model://")
            assert (MODELS_DIR / m).exists() or (gz_models / m).exists() or not gz_models.exists(), u.text


def test_run_chase_sim_target_option(tmp_path):
    """--target substitutes model://target_iris in world copy while keeping entity name 'Target'; unknown name exits 2."""
    import subprocess
    sh = (ROOT / "scripts" / "sim_setup" / "run_chase_sim.sh").read_text()
    seg = sh[sh.index('case "$TARGET" in'):sh.index("# --- terrain")]
    from sim.gazebo_targets import TARGETS
    for t, (model, _) in TARGETS.items():
        script = (f'set -e\nROOT={ROOT}\nWORLD=$ROOT/sim/gazebo/worlds/chase.sdf\nLOG_DIR={tmp_path}\nTARGET={t}\n'
                  + seg + 'echo "$WORLD"')
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        w = ET.parse(r.stdout.strip()).getroot()
        inc = [i for i in w.iter("include") if i.findtext("name") == "Target"]
        assert len(inc) == 1 and inc[0].findtext("uri") == f"model://{model}"
    r = subprocess.run(["bash", "-c", f"ROOT={ROOT}\nWORLD=x\nLOG_DIR={tmp_path}\nTARGET=boat\n" + seg],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "--target" in r.stderr


def test_fuel_flatten_composes_link_and_visual_poses(tmp_path):
    """Flatten visuals into a single link: pose_link o pose_visual, joint relative_to, extra yaw; rpy <-> R roundtrip."""
    import math
    import numpy as np
    from sim.gazebo_targets import R_to_rpy, flatten_visuals, rpy_to_R
    for rpy in ((0.3, -0.4, 2.0), (0, math.pi / 2, math.pi / 2), (1.2, 0.1, -3.0)):
        assert np.allclose(rpy_to_R(*R_to_rpy(rpy_to_R(*rpy))), rpy_to_R(*rpy), atol=1e-9)
    src = tmp_path / "m.sdf"
    src.write_text("""<sdf version="1.9"><model name="m">
      <link name="a"><pose>1 0 0 0 0 1.5707963267948966</pose>
        <visual name="v"><pose>1 0 0 0 0 0</pose><geometry><mesh><uri>https://x/files/meshes/a.dae</uri></mesh></geometry></visual>
      </link>
      <link name="w"><pose relative_to="j">0 0 0 0 0 0</pose><visual name="v"><geometry><box><size>1 1 1</size></box></geometry></visual></link>
      <joint name="j" type="fixed"><pose relative_to="a">0 2 0 0 0 0</pose><parent>a</parent><child>w</child></joint>
      <link name="s"><visual name="skipme"><geometry><box><size>1 1 1</size></box></geometry></visual></link>
    </model></sdf>""")
    vis = flatten_visuals(src, "dst", yaw=math.pi / 2, skip=("skipme",))
    assert [v.get("name") for v in vis] == ["a__v", "w__v"]
    p = [[float(x) for x in v.findtext("pose").split()] for v in vis]
    # a: (1,0) rotated 90 deg -> visual at (1,1); extra 90 deg yaw: (x,y) -> (-y,x) = (-1,1)
    assert np.allclose(p[0][:3], [-1, 1, 0], atol=1e-6) and abs(abs(p[0][5]) - math.pi) < 1e-6
    # w: joint frame = a o (0,2,0) -> (1,0)+R90*(0,2) = (-1,0); extra yaw -> (0,-1)
    assert np.allclose(p[1][:3], [0, -1, 0], atol=1e-6)
    assert vis[0].findtext(".//uri") == "model://dst/meshes/a.dae"


def test_fastdds_profile_fits_camera_image():
    """env.sh points FASTRTPS_DEFAULT_PROFILES_FILE to an SHM profile sized for 1440x1080 RGB camera frames @ 60 Hz,
    avoiding Fast DDS 512 KB default SHM fallback to UDP."""
    import xml.etree.ElementTree as ET
    from sim.gazebo_model import CAMERA_HEIGHT, CAMERA_WIDTH
    d = Path(__file__).resolve().parents[1] / "scripts" / "sim_setup"
    env = (d / "env.sh").read_text()
    assert "FASTRTPS_DEFAULT_PROFILES_FILE" in env and "fastdds_shm.xml" in env
    ns = {"f": "http://www.eprosima.com/xml/schemas/fastdds-profiles"}
    root = ET.parse(d / "fastdds_shm.xml").getroot()
    shm = [t for t in root.iterfind(".//f:transport_descriptor", ns) if t.findtext("f:type", namespaces=ns) == "SHM"]
    assert len(shm) == 1
    seg = int(shm[0].findtext("f:segment_size", namespaces=ns))
    assert seg >= 8 * CAMERA_WIDTH * CAMERA_HEIGHT * 3                 # several frames in flight concurrently
    part = root.find(".//f:participant[@is_default_profile='true']", ns)
    ids = [e.text for e in part.iterfind(".//f:userTransports/f:transport_id", ns)]
    assert shm[0].findtext("f:transport_id", namespaces=ns) in ids
    assert any(t.findtext("f:type", namespaces=ns) == "UDPv4" and t.findtext("f:transport_id", namespaces=ns) in ids
               for t in root.iterfind(".//f:transport_descriptor", ns))   # keep UDP for discovery and remote hosts


def test_procedural_six_uav_targets_have_meshes_collision_and_dataset_entries():
    """All 6 procedural UAV target models have valid SDF 1.9, watertight STL visuals + collision.stl,
    isotropic inertia, contact sensors, and entries in TARGETS + AIRCRAFT dataset registry."""
    from sim.aircraft_dataset import AIRCRAFT
    from sim.gazebo_targets import DRONE_LIKE, TARGETS
    from sim.gazebo_targets_uav import UAV_TARGET_META

    models_dir = ROOT / "sim" / "gazebo" / "models"
    for key, (model_dir, _label, _span, _dims) in UAV_TARGET_META.items():
        assert key in TARGETS and key in DRONE_LIKE and key in AIRCRAFT
        assert AIRCRAFT[key].repo_model == model_dir
        d = models_dir / model_dir
        assert (d / "model.config").exists() and (d / "model.sdf").exists()
        root = ET.parse(d / "model.sdf").getroot()
        link = root.find(".//link[@name='body']")
        assert link is not None
        assert link.findtext("kinematic") == "false" and link.findtext("gravity") == "false"
        iner = link.find("inertial/inertia")
        assert float(iner.findtext("ixx")) == float(iner.findtext("iyy")) == float(iner.findtext("izz"))
        col = link.find("collision[@name='body_collision']")
        assert col is not None
        col_uri = col.findtext(".//uri")
        assert col_uri == f"model://{model_dir}/meshes/collision.stl"
        assert (d / "meshes" / "collision.stl").stat().st_size > 100
        assert link.find("sensor[@name='impact_contact']") is not None
        vis_uris = [v.findtext(".//uri") for v in link.findall("visual")]
        assert len(vis_uris) >= 4
        for uri in vis_uris:
            stl_name = uri.split("/")[-1]
            assert (d / "meshes" / stl_name).stat().st_size > 100
    # All targets in TARGETS have high-contrast 360x240 preview PNGs for GUI hover preview
    preview_dir = ROOT / "gui" / "assets" / "targets"
    for key in TARGETS:
        p = preview_dir / f"{key}.png"
        assert p.exists() and p.stat().st_size > 5_000, f"missing/tiny preview for {key}"
