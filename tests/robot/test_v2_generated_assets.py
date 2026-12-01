"""Keep scene-free Isaac interchange assets synchronized with canonical V2."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robot.robot_spec import (
    EXPECTED_JOINTS,
    ISAAC_URDF_PATH,
    JOINT_ORDER,
    MODEL_PATH,
    ROBOT_ONLY_MJCF_PATH,
    TOTAL_MASS_KG,
    URDF_PATH,
)
from tools.robot.build_robot_only_mjcf import build_robot_only_mjcf
from tools.robot import export_v2_urdf as urdf_exporter


def test_robot_only_mjcf_is_fresh_and_has_no_scene(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    generated = build_robot_only_mjcf(output=tmp_path / "robot.xml")
    assert generated.read_bytes() == ROBOT_ONLY_MJCF_PATH.read_bytes(), (
        "Regenerate robot/cyberduck_v2_robot.xml after editing the canonical MJCF"
    )
    source = ET.parse(MODEL_PATH).getroot()
    robot = ET.parse(generated).getroot()
    assert robot.find("visual") is None
    assert robot.findall("worldbody/geom") == []
    assert robot.findall("worldbody/light") == []
    assert len(robot.findall("worldbody/body")) == 1
    for section in ("worldbody/body", "actuator", "sensor", "default"):
        actual = ET.canonicalize(ET.tostring(robot.find(section), encoding="unicode"), strip_text=True)
        expected = ET.canonicalize(ET.tostring(source.find(section), encoding="unicode"), strip_text=True)
        assert actual == expected


def test_robot_only_compiles_with_identical_articulation_dynamics():
    scene = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    robot = mujoco.MjModel.from_xml_path(str(ROBOT_ONLY_MJCF_PATH))
    for count in ("nbody", "nq", "nv", "nu", "nsensor"):
        assert getattr(scene, count) == getattr(robot, count)
    for field in (
        "body_mass", "body_pos", "body_quat", "body_ipos", "body_inertia",
        "jnt_axis", "jnt_range", "actuator_trnid", "actuator_gear",
        "actuator_ctrlrange", "actuator_forcerange", "sensor_type", "sensor_objid",
    ):
        np.testing.assert_array_equal(getattr(scene, field), getattr(robot, field))
    assert scene.ngeom > robot.ngeom
    for pose in (np.zeros(8), np.linspace(0.01, 0.08, 8)):
        dynamics = []
        for model in (scene, robot):
            data = mujoco.MjData(model)
            data.qpos[7:] = pose
            mujoco.mj_forward(model, data)
            inertia = data.M if hasattr(data, "M") else data.qM
            dynamics.append((inertia.copy(), data.qfrc_bias.copy()))
        for source, derived in zip(*dynamics):
            np.testing.assert_allclose(source, derived, atol=1e-12, rtol=0)


def test_urdf_is_fresh_and_uses_existing_visual_meshes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    robot = build_robot_only_mjcf(output=tmp_path / "robot.xml")
    # Export into a temporary folder without touching the shipped MJCF asset.
    monkeypatch.setattr(urdf_exporter, "build_robot_only_mjcf", lambda: robot)
    generated = urdf_exporter.export_v2_urdf(output=tmp_path / "robot.urdf")
    assert generated.read_bytes() == URDF_PATH.read_bytes(), (
        "Regenerate robot/cyberduck_v2.urdf after editing the canonical MJCF"
    )
    urdf = ET.parse(generated).getroot()
    visual_meshes = urdf.findall("link/visual/geometry/mesh")
    assert visual_meshes
    for mesh in visual_meshes:
        assert (URDF_PATH.parent / mesh.get("filename")).is_file()
    assert urdf.findall("link/collision/geometry/mesh") == []
    assert urdf.find("joint[@type='floating']/child").get("link") == "trunk_base"
    assert len(urdf.findall("joint[@type='revolute']")) == 8


def test_isaac_urdf_is_fresh_floating_root_and_matches_canonical_dynamics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    robot = build_robot_only_mjcf(output=tmp_path / "robot.xml")
    monkeypatch.setattr(urdf_exporter, "build_robot_only_mjcf", lambda: robot)
    generated = urdf_exporter.export_v2_isaac_urdf(output=tmp_path / "robot_isaac.urdf")
    assert ISAAC_URDF_PATH.is_file(), "Missing generated Isaac URDF asset"
    assert generated.read_bytes() == ISAAC_URDF_PATH.read_bytes(), (
        "Regenerate src/robot/cyberduck_v2_isaac.urdf after editing the canonical MJCF"
    )

    urdf = ET.parse(generated).getroot()
    assert urdf.tag == "robot"
    assert urdf.get("name") == "cyberduck_v2"
    assert urdf.find("mujoco") is None
    assert urdf.find("link[@name='world']") is None
    assert urdf.findall("joint[@type='floating']") == []

    links = urdf.findall("link")
    expected_links = [
        "trunk_base", "neck", "head",
        "left_hip", "left_thigh", "left_shin", "left_foot",
        "right_hip", "right_thigh", "right_shin", "right_foot",
    ]
    assert [el.get("name") for el in links] == expected_links
    assert links[0].get("name") == "trunk_base"

    revolutes = urdf.findall("joint[@type='revolute']")
    assert [j.get("name") for j in revolutes] == list(JOINT_ORDER)
    for j in revolutes:
        spec = EXPECTED_JOINTS[j.get("name")]
        axis = [float(x) for x in j.find("axis").get("xyz").split()]
        assert tuple(axis) == spec["axis"]
        lim = j.find("limit")
        assert float(lim.get("lower")) == spec["lower"]
        assert float(lim.get("upper")) == spec["upper"]
        assert float(lim.get("effort")) == 1.0
        assert float(lim.get("velocity")) == 6.0
        dyn = j.find("dynamics")
        assert float(dyn.get("damping")) == 0.25
        assert float(dyn.get("friction")) == 0.008

    fixed = urdf.findall("joint[@type='fixed']")
    assert [j.get("name") for j in fixed] == ["left_foot_fixed", "right_foot_fixed"]

    mjcf_root = ET.parse(ROBOT_ONLY_MJCF_PATH).getroot()
    mjcf_bodies = {b.get("name"): b for b in mjcf_root.iter("body")}
    total_mass = 0.0
    for link in links:
        name = link.get("name")
        inertial = link.find("inertial")
        assert inertial is not None
        mass_val = float(inertial.find("mass").get("value"))
        total_mass += mass_val
        mjcf_in = mjcf_bodies[name].find("inertial")
        assert mass_val == float(mjcf_in.get("mass"))
        xyz = [float(v) for v in inertial.find("origin").get("xyz").split()]
        mjcf_xyz = [float(v) for v in mjcf_in.get("pos").split()]
        np.testing.assert_allclose(xyz, mjcf_xyz, atol=1e-9, rtol=0)
        inertia = inertial.find("inertia")
        urdf_diag = [float(inertia.get(k)) for k in ("ixx", "iyy", "izz")]
        mjcf_diag = [float(v) for v in mjcf_in.get("diaginertia").split()]
        np.testing.assert_allclose(urdf_diag, mjcf_diag, atol=1e-9, rtol=0)

    assert np.isclose(total_mass, TOTAL_MASS_KG, atol=1e-6)
    visual_meshes = urdf.findall("link/visual/geometry/mesh")
    assert visual_meshes
    for mesh in visual_meshes:
        assert (ISAAC_URDF_PATH.parent / mesh.get("filename")).is_file()
    assert urdf.findall("link/collision/geometry/mesh") == []
