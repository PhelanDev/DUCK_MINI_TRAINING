"""Tests for Interactive 3D Viewer and Project Documentation (Task 6).

Covers:
- Verification that tools/robot/interactive_viewer.py and README.md exist.
- Verification of comprehensive Vietnamese documentation sections in README.md.
- Interactive viewer pose presets, kinematics limits, and headless execution.
- Headless gait demonstration and stability verification.
- Verification of the reset last_actions fix in ParallelSimRunner.
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize("control_dt", [0.02, 0.04])
def test_viewer_uses_stage_goal_holds_stop_and_resets(stage, control_dt):
    from sim.env.terrain_curriculum import stage_goal_xy, get_stage_config
    from tools.robot import interactive_viewer as iv

    model, data, _ = iv._setup_viewer_scene("src/robot/cyberduck_v2.xml", 0.002, stage, False, "stand")
    ctx = iv._init_viewer_nav_context(model, object(), True, stage=stage, control_dt=control_dt)
    assert ctx["nav_goal_xy"] == stage_goal_xy(stage)
    assert ctx["stage_cfg"] == get_stage_config(stage)
    assert ctx["stage"] == stage
    assert ctx["goal_hold_required_steps"] == round(1 / control_dt)
    data.qpos[:2] = stage_goal_xy(stage)
    ctx["last_stage3_cmd"][:] = 1
    for tick in range(1, ctx["goal_hold_required_steps"] + 1):
        status = iv._update_viewer_goal_grade(model, data, ctx, (0.22, 0, 0))
        assert status == ("PASS" if tick == ctx["goal_hold_required_steps"] else "HOLD")
        cmd, scan, _ = iv._step_viewer_nav(model, data, ctx, tick * control_dt, (0.22, 0, 0))
        assert cmd == (0, 0, 0) and scan is None
        np.testing.assert_array_equal(ctx["last_stage3_cmd"], 0)
    assert ctx["goal_reached"]
    iv._reset_viewer_nav_state(ctx)
    assert ctx["goal_hold_steps"] == 0
    assert not ctx["in_goal_zone"] and not ctx["goal_reached"]
    assert not ctx["out_of_bounds"] and ctx["fail_reason"] is None


@pytest.mark.parametrize("stage,xy,reason", [
    (0, (-0.51, 0), "OUT_OF_BOUNDS"), (1, (0.8, 0.495), "OUT_OF_BOUNDS"),
    (2, (0, 1.06), "OUT_OF_BOUNDS"), (3, (4.1, 0.56), "OUT_OF_BOUNDS"),
    (0, (0, 0), "FALLEN"),
])
def test_viewer_reports_track_failure_and_falls(stage, xy, reason):
    from tools.robot import interactive_viewer as iv

    model, data, _ = iv._setup_viewer_scene("src/robot/cyberduck_v2.xml", 0.002, stage, False, "stand")
    ctx = iv._init_viewer_nav_context(model, object(), False, stage=stage)
    data.qpos[:2] = xy
    if reason == "FALLEN":
        data.qpos[2] = 0.05
    assert iv._update_viewer_goal_grade(model, data, ctx, (0.2, 0, 0)) == "FAIL:" + reason
    assert ctx["out_of_bounds"] is (reason == "OUT_OF_BOUNDS")
    assert ctx["fail_reason"] == reason


def test_viewer_leaving_goal_restarts_hold_from_zero():
    from tools.robot import interactive_viewer as iv

    model, data, _ = iv._setup_viewer_scene("src/robot/cyberduck_v2.xml", 0.002, 0, False, "stand")
    ctx = iv._init_viewer_nav_context(model, object(), False)
    data.qpos[0] = 2
    assert iv._update_viewer_goal_grade(model, data, ctx, (0.2, 0, 0)) == "HOLD"
    data.qpos[0] = 1.7
    assert iv._update_viewer_goal_grade(model, data, ctx, (0.2, 0, 0)) == "WALK"
    assert ctx["goal_hold_steps"] == 0 and not ctx["in_goal_zone"]
    data.qpos[0] = 2
    iv._update_viewer_goal_grade(model, data, ctx, (0.2, 0, 0))
    assert ctx["goal_hold_steps"] == 1


@pytest.mark.parametrize("policy_active", [False, True])
def test_headless_returns_strict_grade_metrics(monkeypatch, policy_active):
    from tools.robot import interactive_viewer as iv

    monkeypatch.setattr(iv, "load_viewer_policy", lambda *a, **k: object())
    monkeypatch.setattr(iv, "resolve_viewer_model_path", lambda *a: "src/robot/cyberduck_v2.xml")
    monkeypatch.setattr(iv, "policy_step", lambda *a: np.zeros(8, dtype=np.float32))
    metrics = iv.run_simulation_headless(duration=0.1, policy_path="mock.pt" if policy_active else None,
                                        auto_reset=False)
    assert metrics["goal_reached"] is False and metrics["out_of_bounds"] is False
    assert metrics["fail_reason"] == ("MISSED_GOAL" if policy_active else None)
    assert metrics["task_status"] == ("FAIL:MISSED_GOAL" if policy_active else "STABLE")
    assert isinstance(metrics["final_x"], float) and isinstance(metrics["final_y"], float)


@pytest.mark.parametrize("stage,use_nav,stage3", [(3, True, True), (0, True, False), (3, False, False)])
def test_stage3_viewer_nav_geometry_and_config_contract(stage, use_nav, stage3):
    import mujoco
    from sim.env.terrain_curriculum import apply_stage
    from tools.robot.interactive_viewer import _init_viewer_nav_context

    model = mujoco.MjModel.from_xml_path(os.path.join(PROJECT_ROOT, "src/robot/cyberduck_v2.xml"))
    apply_stage(model, stage)
    ctx = _init_viewer_nav_context(model, object(), use_nav, control_dt=0.04, stage=stage)
    active_stairs = [
        gid for gid in range(model.ngeom)
        if (("stair" in (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""))
            or "platform" in name or name == "floor_exit")
        and model.geom_pos[gid, 2] + model.geom_size[gid, 2] > 0.0
    ]
    assert ctx["stage3_active"] is stage3
    assert ctx["planner"].cfg.safe_dist == (0.45 if stage3 else 0.75)
    assert ctx["planner"].cfg.max_vx == 0.25 and ctx["planner"].cfg.max_wz == 0.55
    if stage3:
        assert ctx["planner"].cfg.robot_radius == 0.14
        assert ctx["stair_min_x"] == min(model.geom_pos[g, 0] - model.geom_size[g, 0] for g in active_stairs)
        assert ctx["stair_half_w"] == min(model.geom_size[g, 1] for g in active_stairs)
    assert ctx["control_dt"] == 0.04
    np.testing.assert_array_equal(ctx["last_stage3_cmd"], np.zeros(3, dtype=np.float32))
    assert ctx["last_stage3_cmd"].dtype == np.float32


@pytest.mark.parametrize("pos,goal,dt", [((1.5, 0.44), (4.5, 0.0), 0.02),
                                        ((1.5, -0.25), (1.6, 0.0), 0.04),
                                        ((4.6, 0.0), (4.5, 0.0), 0.01)])
def test_stage3_viewer_nav_lookahead_lane_slew_and_runner_parity(monkeypatch, pos, goal, dt):
    import math
    from types import SimpleNamespace
    from unittest.mock import Mock
    from sim.behaviors.nav_planner import apply_stage3_lane_command, curriculum_lookahead, slew_limit_stage3_command
    from sim.env.run_parallel_sim import ParallelSimRunner
    from tools.robot import interactive_viewer as viewer

    yaw = 0.4
    data = SimpleNamespace(qpos=np.array([*pos, 0.2, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
                           sensordata=np.zeros(14))
    yaw = float(viewer.quat_to_yaw(data.qpos[3:7]))
    planner = Mock(cfg=viewer.NavPlannerConfig.curriculum())
    raw_cmd = np.array([0.25, 0.02, 0.30], dtype=np.float32)
    planner.compute_command_from_quat.return_value = raw_cmd.copy()
    scanner = Mock()
    scanner.get_virtual_rays.return_value = np.full(5, 2.0, dtype=np.float32)
    scanner.desired_head_angles.return_value = (0.3, 0.0)
    ctx = dict(enabled=True, stage3_active=True, scanner=scanner, planner=planner,
               nav_goal_xy=goal, stair_min_x=1.60, stair_half_w=0.45,
               last_stage3_cmd=np.zeros(3, dtype=np.float32), control_dt=dt)
    monkeypatch.setattr(viewer, "_read_viewer_tof", lambda *args: 2.0)
    pos_xy = np.asarray(pos, dtype=np.float32)
    lane = apply_stage3_lane_command(raw_cmd, pos_xy, yaw, 1.60, 0.45, 0.55)
    runner = ParallelSimRunner.__new__(ParallelSimRunner)
    runner.stair_min_x, runner.stair_half_w, runner.nav_planner = 1.60, 0.45, planner
    np.testing.assert_array_equal(runner._stage3_lane_command(raw_cmd, pos_xy, yaw), lane)
    expected_goal = np.array([min(goal[0], float(pos_xy[0]) + curriculum_lookahead(pos_xy[1])), goal[1]], dtype=np.float32) if goal[0] > pos_xy[0] else np.asarray(goal, dtype=np.float32)
    last = np.zeros(3, dtype=np.float32)
    for step in range(2):
        cmd, head, tof = viewer._step_viewer_nav(None, data, ctx, step * dt, (0.2, 0, 0))
        kwargs = planner.compute_command_from_quat.call_args.kwargs
        assert kwargs["continuous_steering"] is True
        np.testing.assert_array_equal(kwargs["goal_xy"], expected_goal)
        expected = slew_limit_stage3_command(lane, last, dt)
        np.testing.assert_allclose(cmd, expected, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(ctx["last_stage3_cmd"], expected)
        assert abs(cmd[0] - last[0]) <= 1.49 * dt + 1e-7
        assert abs(cmd[2] - last[2]) <= 5.95 * dt + 1e-7
        assert head == (0.3, 0.0) and tof == 2.0
        last = expected.copy()
    np.testing.assert_array_equal(raw_cmd, [np.float32(0.25), np.float32(0.02), np.float32(0.30)])


def test_stage2_viewer_nav_matches_runner_config_and_smooth_command(monkeypatch):
    import math
    from types import SimpleNamespace
    from unittest.mock import Mock
    import mujoco
    from sim.behaviors.active_head_scanner import ActiveHeadScanner, rangefinder_world_hit_kwargs
    from sim.behaviors.nav_planner import curriculum_lookahead, slew_limit_stage3_command
    from sim.env.run_parallel_sim import ParallelSimRunner
    from sim.env.terrain_curriculum import apply_stage
    from tools.robot import interactive_viewer as viewer

    model = mujoco.MjModel.from_xml_path(os.path.join(PROJECT_ROOT, "src/robot/cyberduck_v2.xml"))
    apply_stage(model, 2)
    ctx = viewer._init_viewer_nav_context(model, object(), True, control_dt=0.02, stage=2)
    assert ctx["stage2_active"] is True
    assert ctx["stage3_active"] is False
    assert ctx["planner"].cfg == viewer.NavPlannerConfig.curriculum()
    assert ctx["max_episode_steps"] == 1500

    pos = np.array([2.80, 0.25], dtype=np.float32)
    yaw = 0.10
    diagonal = math.sqrt(0.5)
    data = SimpleNamespace(
        qpos=np.array([pos[0], pos[1], 0.202, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]),
        sensordata=np.zeros(14),
        site_xpos=np.array([[2.85, 0.26, 0.30]]),
        site_xmat=np.array([[diagonal, 0.0, diagonal, diagonal, 0.0, -diagonal, 0.0, 1.0, 0.0]]),
    )
    planner = Mock(cfg=viewer.NavPlannerConfig.curriculum())
    raw_cmd = np.array([0.21, 0.0, 0.25], dtype=np.float32)
    planner.compute_command_from_quat.return_value = raw_cmd.copy()
    scanner = ActiveHeadScanner(max_range_m=2.0)
    monkeypatch.setattr(viewer, "_read_viewer_tof", lambda *args: 0.6)
    monkeypatch.setattr(
        viewer,
        "apply_stage3_lane_command",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Stage 2 must not apply Stage 3 lane guidance")),
    )
    viewer_ctx = dict(
        enabled=True, stage2_active=True, stage3_active=False, scanner=scanner, planner=planner,
        nav_goal_xy=(3.60, 0.0), stair_min_x=0.08, stair_half_w=0.45,
        tof_site_id=0, last_stage3_cmd=np.zeros(3, dtype=np.float32),
        stage3_escape_yaw=0.0, control_dt=0.02,
    )
    cmd, _, tof = viewer._step_viewer_nav(model, data, viewer_ctx, 0.2, (0.2, 0.0, 0.0))
    kwargs = planner.compute_command_from_quat.call_args.kwargs
    expected_goal = np.array([min(3.60, float(pos[0]) + curriculum_lookahead(float(pos[1]))), 0.0], dtype=np.float32)
    assert tof == 0.6
    assert kwargs["continuous_steering"] is True
    assert kwargs["throttle_near_goal"] is False
    np.testing.assert_array_equal(kwargs["goal_xy"], expected_goal)
    expected_hit = rangefinder_world_hit_kwargs(0.6, 2.0, data.site_xpos[0], data.site_xmat[0], yaw)["hit_world_xy"]
    np.testing.assert_allclose(scanner._world_hits[2], expected_hit, atol=1e-6)
    expected_cmd = slew_limit_stage3_command(raw_cmd, np.zeros(3, dtype=np.float32), 0.02)
    np.testing.assert_allclose(cmd, expected_cmd, atol=1e-7)
    np.testing.assert_array_equal(viewer_ctx["last_stage3_cmd"], expected_cmd)

    runner = ParallelSimRunner(
        stage=2, terrain_mode="curriculum", num_envs=1, num_threads=1,
        max_episode_steps=viewer.stage_max_episode_steps(2),
    )
    try:
        assert runner.nav_planner.cfg == viewer.NavPlannerConfig.curriculum()
        assert runner.max_episode_steps == ctx["max_episode_steps"] == 1500
    finally:
        runner.close()


def test_reset_viewer_nav_state_clears_scanner_and_command_in_place():
    from unittest.mock import Mock
    from tools.robot.interactive_viewer import _reset_viewer_nav_state

    scanner = Mock()
    last = np.ones(3, dtype=np.float32)
    ctx = {"scanner": scanner, "last_stage3_cmd": last, "stage3_escape_yaw": 0.55}
    _reset_viewer_nav_state(ctx)
    scanner.reset.assert_called_once_with()
    assert ctx["last_stage3_cmd"] is last
    assert ctx["stage3_escape_yaw"] == 0.0
    np.testing.assert_array_equal(last, 0.0)
    _reset_viewer_nav_state({})
    _reset_viewer_nav_state({"scanner": None})


@pytest.mark.parametrize("pos,yaw,expected", [
    ((0.5, 0.2), 0.1, [0.25, 0.02, 0.30]),
    ((1.5, 0.44), 0.6, [0.11929573, 0.02, -0.55]),
    ((1.7, -0.46), -0.6, [0.10883939, 0.02, 0.55]),
    ((2.0, 0.0), -0.8, [0.25, 0.02, 0.55]),
])
def test_stage3_clear_lane_brakes_for_outward_motion_and_turns_inward(pos, yaw, expected):
    from sim.behaviors.nav_planner import apply_stage3_lane_command

    command = np.array([0.25, 0.02, 0.30], dtype=np.float32)
    actual = apply_stage3_lane_command(command, np.asarray(pos), yaw, 1.60, 0.45, 0.55)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert actual.dtype == np.float32 and actual is not command


@pytest.mark.parametrize("dt", [0.01, 0.02, 0.04])
def test_stage3_slew_limits_both_signs_without_limiting_lateral_command(dt):
    from sim.behaviors.nav_planner import STAGE3_CMD_MAX_RATE, slew_limit_stage3_command

    np.testing.assert_array_equal(STAGE3_CMD_MAX_RATE, np.array([1.49, np.inf, 5.95], dtype=np.float32))
    last = np.array([0.10, -0.01, 0.20], dtype=np.float64)
    command = np.array([-0.25, 10.0, 0.55], dtype=np.float64)
    expected = np.asarray(last, dtype=np.float32) + np.array([
        -np.float32(1.49) * np.float32(dt), np.float32(10.01),
        np.float32(5.95) * np.float32(dt),
    ], dtype=np.float32)
    actual = slew_limit_stage3_command(command, last, dt)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(last, [0.10, -0.01, 0.20])


def test_viewer_and_docs_exist():
    """Step 1 baseline test as specified in task-6-brief.md."""
    assert os.path.exists(os.path.join(PROJECT_ROOT, "src", "tools", "robot", "interactive_viewer.py"))
    assert os.path.exists(os.path.join(PROJECT_ROOT, "README.md"))
    with open(os.path.join(PROJECT_ROOT, "README.md"), "r", encoding="utf-8") as f:
        content = f.read()
        assert "CyberDuck V2" in content
        assert "run_parallel_sim.py" in content


def test_readme_comprehensive_content():
    """Verify README.md contains all required technical sections in Vietnamese."""
    readme_path = os.path.join(PROJECT_ROOT, "README.md")
    assert os.path.exists(readme_path), "README.md must exist"

    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 1. Overview: MG996R hardware target and CAD-synced V2 simulation parameters
    assert "MG996R" in content
    assert "1.263" in content
    assert "0.202" in content
    assert "head_tof" in content
    assert "811" not in content
    assert "not a verified MG996R" not in content

    # 2. Kinematic tree & link dimensions (2 DOF head, 6 DOF legs)
    assert "head_yaw" in content
    assert "head_pitch" in content
    assert "hip_roll" in content
    assert "hip_pitch" in content
    assert "knee_pitch" in content

    # 3. Model verification
    assert "verify_model.py" in content

    # 4. Interactive 3D visualization
    assert "interactive_viewer.py" in content

    # 5. Parallel simulation benchmark
    assert "run_parallel_sim.py" in content
    assert "--num_envs" in content or "--envs" in content

    # 6. RL Sim-to-Real training guide with the V2 37x8 contract and ONNX export
    assert "37" in content
    assert "8" in content   # 8-dim action
    assert "Sim-to-Real" in content or "sim-to-real" in content or "Sim-To-Real" in content
    assert "ONNX" in content
    assert "ESP32" in content


def test_interactive_viewer_presets_and_limits():
    """Verify interactive_viewer module exports valid joint configurations and presets."""
    from tools.robot.interactive_viewer import (
        JOINT_NAMES,
        POSE_PRESETS,
        JOINT_LIMITS,
        build_arg_parser,
    )

    assert len(JOINT_NAMES) == 8
    expected_joints = [
        "head_yaw",
        "head_pitch",
        "left_hip_roll",
        "left_hip_pitch",
        "left_knee_pitch",
        "right_hip_roll",
        "right_hip_pitch",
        "right_knee_pitch",
    ]
    assert JOINT_NAMES == expected_joints

    # Verify standard presets
    for preset_name in ["stand", "squat", "left_step", "right_step", "bow"]:
        assert preset_name in POSE_PRESETS, f"Preset {preset_name} missing from POSE_PRESETS"
        pose_angles = POSE_PRESETS[preset_name]
        assert len(pose_angles) == 8

        # Check values are strictly within physical joint limits
        for i, jname in enumerate(JOINT_NAMES):
            low, high = JOINT_LIMITS[jname]
            angle = pose_angles[i]
            assert low <= angle <= high, (
                f"Preset '{preset_name}' joint '{jname}' angle {angle} outside [{low}, {high}]"
            )


def test_interactive_viewer_cli_parser():
    """Verify CLI argument parsing handles options correctly."""
    from tools.robot.interactive_viewer import build_arg_parser

    parser = build_arg_parser()
    args = parser.parse_args(["--headless", "--duration", "2.5", "--pose", "squat"])
    assert args.headless is True
    assert args.duration == 2.5
    assert args.pose == "squat"

    args_gait = parser.parse_args(["--gait-demo", "--duration", "1.0"])
    assert args_gait.gait_demo is True


def test_interactive_viewer_headless_simulation():
    """Run headless simulation for a short duration to test physical stability."""
    from tools.robot.interactive_viewer import run_simulation_headless

    metrics = run_simulation_headless(
        model_path="src/robot/cyberduck_v2.xml",
        pose="stand",
        duration=0.1,
        dt=0.002,
    )

    assert metrics["completed_steps"] > 0
    assert metrics["final_root_z"] > 0.12  # Must not collapse to ground
    assert metrics["is_stable"] is True
    assert np.all(np.isfinite(metrics["final_joint_angles"]))


def test_interactive_viewer_gait_demo_headless():
    """Run gait demonstration in headless mode."""
    from tools.robot.interactive_viewer import run_simulation_headless

    metrics = run_simulation_headless(
        model_path="src/robot/cyberduck_v2.xml",
        pose="stand",
        duration=0.1,
        gait_demo=True,
        dt=0.002,
    )

    assert metrics["completed_steps"] > 0
    assert metrics["final_root_z"] > 0.12
    assert metrics["is_stable"] is True


def test_interactive_viewer_pd_gains_sync():
    """Verify interactive viewer PD gains match MicroDuck8DoFConfig."""
    import inspect
    from tools.robot.interactive_viewer import apply_pd_control
    from sim.env.env_config import _DEFAULT_CFG

    sig = inspect.signature(apply_pd_control)
    kp_default = sig.parameters["kp"].default
    kd_default = sig.parameters["kd"].default
    assert kp_default == _DEFAULT_CFG.KP == 13.5
    assert kd_default == _DEFAULT_CFG.KD == 0.9


def test_reset_last_actions_fix():
    """Test the deferred item: runner.last_actions[dones] is zeroed when envs reset."""
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        decimation=5,
    )
    try:
        # Step once with non-zero actions
        nonzero_actions = np.ones((4, 8), dtype=np.float32) * 0.8
        runner.step(nonzero_actions)
        # Normal step should have last_actions == nonzero_actions
        np.testing.assert_allclose(runner.last_actions, nonzero_actions, atol=1e-5)

        # Force environment 1 to fall over so done is triggered
        runner.datas[1].qpos[2] = 0.02  # z height < 0.08 threshold

        # Step again
        obs, rewards, dones, infos = runner.step(nonzero_actions)

        assert dones[1] == True, "Environment 1 should be marked as done"
        # Environment 1 must have its last_actions reset to 0.0
        np.testing.assert_allclose(
            runner.last_actions[1],
            np.zeros(8, dtype=np.float32),
            atol=1e-5,
            err_msg="Reset environment 1 must have last_actions zeroed",
        )
        # Other environments should still have nonzero last_actions
        for i in [0, 2, 3]:
            if not dones[i]:
                np.testing.assert_allclose(
                    runner.last_actions[i],
                    nonzero_actions[i],
                    atol=1e-5,
                )
    finally:
        runner.close()


def test_interactive_viewer_main_headless(monkeypatch):
    """Verify interactive_viewer main() function returns 0 in headless mode."""
    from tools.robot.interactive_viewer import main

    monkeypatch.setattr(
        sys,
        "argv",
        ["interactive_viewer.py", "--headless", "--duration", "0.05", "--dt", "0.005"],
    )
    exit_code = main()
    assert exit_code == 0


def test_interactive_viewer_cli_simulation(monkeypatch):
    """Verify run_interactive_cli processes standard commands and exits gracefully."""
    from tools.robot.interactive_viewer import run_interactive_cli

    commands = iter([
        "pose squat",
        "set head_pitch 0.1",
        "step 10",
        "status",
        "reset",
        "help",
        "quit",
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(commands))

    # Should run and exit without raising an exception
    run_interactive_cli(model_path="src/robot/cyberduck_v2.xml", dt=0.005)


def test_configure_viewer_camera():
    """Verify configure_viewer_camera sets default camera orientation to avoid black screen on hybrid GPUs."""
    from tools.robot.interactive_viewer import configure_viewer_camera

    class DummyCamera:
        def __init__(self):
            self.lookat = [0.0, 0.0, 0.0]
            self.distance = 0.0
            self.azimuth = 0.0
            self.elevation = 0.0

    cam = DummyCamera()
    configure_viewer_camera(cam)
    assert cam.lookat == [0.0, 0.0, 0.15]
    assert cam.distance == 1.2
    assert cam.azimuth == 135.0
    assert cam.elevation == -20.0

    # Verify custom parameters
    configure_viewer_camera(
        cam,
        lookat=(0.1, 0.2, 0.3),
        distance=2.0,
        azimuth=90.0,
        elevation=-30.0,
    )
    assert cam.lookat == [0.1, 0.2, 0.3]
    assert cam.distance == 2.0
    assert cam.azimuth == 90.0
    assert cam.elevation == -30.0

    # If MuJoCo is installed, test with real mujoco.MjvCamera instance
    try:
        import mujoco
        real_cam = mujoco.MjvCamera()
        configure_viewer_camera(real_cam)
        np.testing.assert_allclose(real_cam.lookat, [0.0, 0.0, 0.15], atol=1e-5)
        assert real_cam.distance == pytest.approx(1.2)
        assert real_cam.azimuth == pytest.approx(135.0)
        assert real_cam.elevation == pytest.approx(-20.0)
    except ImportError:
        pass




def test_interactive_viewer_policy_headless_stability(tmp_path):
    """A deterministic zero-action V2 policy holds the nominal stance in the viewer."""
    from tools.robot.interactive_viewer import run_simulation_headless
    from sim.env.policy_contract import observation_schema

    import torch
    from tools.train.train_ppo import ActorCritic
    from robot.robot_spec import MODEL_NAME

    actor = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=16)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
    ckpt_path = tmp_path / "v2_nominal.pt"
    torch.save({
        "model_state_dict": actor.state_dict(),
        "model_name": MODEL_NAME,
        "obs_dim": 37,
        "action_dim": 8,
        "hidden_dim": 16,
        "squash_actions": False,
        "observation_schema": observation_schema(37, True, 0.02),
    }, ckpt_path)

    metrics = run_simulation_headless(
        model_path="src/robot/cyberduck_v2.xml",
        policy_path=ckpt_path,
        duration=0.5,
        dt=0.002,
        auto_reset=False,
    )
    assert metrics["completed_steps"] > 0
    # Check stance directly without an automatic reset masking a fall.
    assert metrics["final_root_z"] > 0.12, f"Robot collapsed to z={metrics['final_root_z']:.3f}m"
    assert metrics["is_stable"] is True


def test_interactive_viewer_fallback_and_stairs_handling(monkeypatch):
    """Verify interactive viewer fallback branch and stair stage application work cleanly without TypeError or missing args."""
    import inspect
    from tools.robot.interactive_viewer import (
        run_interactive_viewer,
        run_opencv_viewer,
        run_simulation_headless,
    )

    # 1. run_opencv_viewer must accept stairs parameter
    sig_cv = inspect.signature(run_opencv_viewer)
    assert "stairs" in sig_cv.parameters, "run_opencv_viewer must accept 'stairs' parameter"
    assert sig_cv.parameters["stairs"].default is False

    # 2. Check source of run_opencv_viewer applies stair stage
    src_path = Path(PROJECT_ROOT) / "src" / "tools" / "robot" / "interactive_viewer.py"
    src = src_path.read_text(encoding="utf-8")
    assert "if stairs and apply_stair_stage is not None:" in src, (
        "run_opencv_viewer must apply stair stage when stairs=True"
    )

    # 3. Simulate GLFW/OpenGL failure in run_interactive_viewer and verify fallback passes all args cleanly
    called_args = {}

    def mock_headless(**kwargs):
        called_args.update(kwargs)
        return {
            "completed_steps": 10,
            "sim_time": 0.02,
            "final_root_z": 0.17,
            "is_stable": True,
            "left_touch": 1.0,
            "right_touch": 1.0,
        }

    monkeypatch.setattr("tools.robot.interactive_viewer._CV2_AVAILABLE", False)
    monkeypatch.setattr("tools.robot.interactive_viewer.run_simulation_headless", mock_headless)

    import mujoco
    def mock_launch_passive(*a, **k):
        raise RuntimeError("Mock GLFW/OpenGL failure")
    monkeypatch.setattr(mujoco.viewer, "launch_passive", mock_launch_passive)

    run_interactive_viewer(
        model_path="src/robot/cyberduck_v2.xml",
        pose="squat",
        duration=0.01,
        stage=2,
        stairs=True,
        auto_reset=False,
        gait="spot_turn",
        track=True,
        target_color="red",
    )

    assert called_args.get("stage") == 2
    assert called_args.get("stairs") is True
    assert called_args.get("auto_reset") is False
    assert called_args.get("gait") == "spot_turn"
    assert called_args.get("track") is True
    assert called_args.get("target_color") == "red"


def test_viewer_stage0_applies_wide_pillars_submerges_stairs_and_spawns_native_height(monkeypatch):
    """Stage 0 in viewer must still apply terrain_curriculum.apply_stage(model, 0) and spawn at model.qpos0[2]."""
    import mujoco
    from tools.robot.interactive_viewer import run_simulation_headless
    from sim.env.terrain_curriculum import apply_stage

    model_rel = "src/robot/cyberduck_v2.xml"
    model_abs = os.path.join(PROJECT_ROOT, model_rel)
    ref_model = mujoco.MjModel.from_xml_path(model_abs)
    apply_stage(ref_model, 0)
    stair_id = mujoco.mj_name2id(ref_model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_0")
    pillar_id = mujoco.mj_name2id(ref_model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_0")

    captured = {}
    orig_mj_step = mujoco.mj_step

    def spy_mj_step(model, data):
        if "initial_z" not in captured:
            captured["initial_z"] = float(data.qpos[2])
            captured["stair0_z"] = float(model.geom_pos[stair_id, 2])
            captured["pillar0_size0"] = float(model.geom_size[pillar_id, 0])
        return orig_mj_step(model, data)

    monkeypatch.setattr(mujoco, "mj_step", spy_mj_step)

    run_simulation_headless(
        model_path=model_rel,
        pose="stand",
        duration=0.01,
        dt=0.002,
        stage=0,
        stairs=False,
        auto_reset=False,
    )

    assert captured["initial_z"] == pytest.approx(float(ref_model.qpos0[2]), abs=1e-4)
    assert captured["stair0_z"] == pytest.approx(float(ref_model.geom_pos[stair_id, 2]), abs=1e-5)
    assert captured["pillar0_size0"] == pytest.approx(float(ref_model.geom_size[pillar_id, 0]), abs=1e-5)


def test_extract_viewer_observation_filters_floor_lidar_hits():
    """Runner and viewer keep valid finite brow head_tof observation with floor-hit filtering at 37D."""
    import mujoco
    from tools.robot.interactive_viewer import extract_viewer_observation
    from sim.env.run_parallel_sim import ParallelSimRunner, extract_filtered_head_tof_range

    runner = ParallelSimRunner(
        model_path=os.path.join(PROJECT_ROOT, "src", "robot", "cyberduck_v2.xml"),
        num_envs=1,
        stage=0,
        terrain_mode="hurdles",
    )
    try:
        runner.reset()
        m = runner.model
        d = runner.datas[0]
        head_pitch_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "head_pitch")
        qadr = int(m.jnt_qposadr[head_pitch_jnt])

        # Find downward head pitch angle that hits the floor within cutoff while filtered range returns 2.0m
        found_floor_hit = False
        for pitch in (0.75, 0.65, 0.55, 0.45, -0.45):
            d.qpos[0] = -0.3
            d.qpos[1] = 0.0
            d.qpos[qadr] = pitch
            mujoco.mj_forward(m, d)
            raw = float(d.sensordata[runner.head_tof_sensor_adr])
            filtered = extract_filtered_head_tof_range(
                m, d, lidar_max=2.0, site_id=runner.head_tof_site_id, sensor_adr=runner.head_tof_sensor_adr
            )
            if 0.0 < raw < 1.5 and filtered == 2.0:
                found_floor_hit = True
                break

        assert found_floor_hit, "Test setup failed to aim brow head_tof ray at the floor"
        assert runner.get_head_tof_range(0) == pytest.approx(2.0)
        obs = extract_viewer_observation(
            m,
            d,
            cmd_vel=np.array([0.22, 0.0, 0.0], dtype=np.float32),
            obs_dim=37,
        )
        assert obs.shape == (37,)
        assert np.all(np.isfinite(obs))
    finally:
        runner.close()


def test_run_opencv_viewer_handles_getwindowproperty_error_and_passes_stairs(monkeypatch):
    """OpenCV viewer exits cleanly if getWindowProperty raises cv2.error, and main() passes stairs=args.stairs."""
    import types
    import mujoco
    import tools.robot.interactive_viewer as iv

    class DummyCv2Error(Exception):
        pass

    class DummyRenderer:
        def __init__(self, *args, **kwargs):
            pass

        def update_scene(self, *args, **kwargs):
            pass

        def render(self):
            return np.zeros((480, 640, 3), dtype=np.uint8)

    fake_cv2 = types.SimpleNamespace(
        error=DummyCv2Error,
        WINDOW_AUTOSIZE=1,
        COLOR_RGB2BGR=0,
        FONT_HERSHEY_SIMPLEX=0,
        WND_PROP_VISIBLE=1,
        namedWindow=lambda *a, **k: None,
        cvtColor=lambda img, code: img,
        putText=lambda *a, **k: None,
        imshow=lambda *a, **k: None,
        waitKey=lambda *a, **k: -1,
        getWindowProperty=lambda *a, **k: (_ for _ in ()).throw(DummyCv2Error("NULL window")),
        destroyAllWindows=lambda *a, **k: None,
    )

    monkeypatch.setattr(iv, "cv2", fake_cv2, raising=False)
    monkeypatch.setattr(iv, "_CV2_AVAILABLE", True)
    monkeypatch.setattr(mujoco, "Renderer", DummyRenderer)
    monkeypatch.setattr(iv.time, "sleep", lambda *_: None)

    # Should exit gracefully without raising DummyCv2Error when [X] closes the window
    iv.run_opencv_viewer(
        model_path="src/robot/cyberduck_v2.xml",
        duration=1.0,
        stage=0,
        dt=0.002,
    )

    # main() must forward stairs=args.stairs to run_opencv_viewer
    captured = {}

    def spy_opencv_viewer(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(iv, "run_opencv_viewer", spy_opencv_viewer)
    monkeypatch.setattr(sys, "argv", ["interactive_viewer.py", "--opencv", "--stairs", "--stage", "2"])
    iv.main()
    assert captured.get("stairs") is True


def test_maybe_hot_reload_policy_reloads_when_mtime_increases(monkeypatch, tmp_path):
    """Verify _maybe_hot_reload_policy throttles checks, reloads on mtime bump, and handles errors safely."""
    from tools.robot.interactive_viewer import _maybe_hot_reload_policy

    dummy_policy_old = "old_policy"
    dummy_policy_new = "new_policy"
    policy_file = tmp_path / "dummy_policy.pt"
    policy_file.write_bytes(b"initial_content")

    t0 = 1000.0
    mtime0 = 500.0

    stat_called = [0]
    orig_getmtime = os.path.getmtime

    def counting_getmtime(path):
        stat_called[0] += 1
        return orig_getmtime(path)

    monkeypatch.setattr(os.path, "getmtime", counting_getmtime)

    # 0. Edge cases: empty/None policy_path or None current_policy
    assert _maybe_hot_reload_policy(None, dummy_policy_old, mtime0, t0) == (dummy_policy_old, mtime0, t0)
    assert _maybe_hot_reload_policy(str(policy_file), None, mtime0, t0) == (None, mtime0, t0)

    # 1. Within check_interval (elapsed < 1.0s), does not stat or reload
    pol, mtime, last_check = _maybe_hot_reload_policy(
        str(policy_file),
        dummy_policy_old,
        last_mtime=mtime0,
        last_check_wall=t0,
        check_interval=1.0,
        now=t0 + 0.5,
    )
    assert pol is dummy_policy_old
    assert mtime == mtime0
    assert last_check == t0
    assert stat_called[0] == 0

    # 2. When mtime increases past check_interval, reloads updated weights via load_viewer_policy
    monkeypatch.setattr(
        "tools.robot.interactive_viewer.load_viewer_policy",
        lambda p: dummy_policy_new,
    )
    new_mtime = mtime0 + 10.0
    monkeypatch.setattr(os.path, "getmtime", lambda p: new_mtime)

    pol2, mtime2, last_check2 = _maybe_hot_reload_policy(
        str(policy_file),
        dummy_policy_old,
        last_mtime=mtime0,
        last_check_wall=t0,
        check_interval=1.0,
        now=t0 + 1.2,
    )
    assert pol2 is dummy_policy_new
    assert mtime2 == new_mtime
    assert last_check2 == t0 + 1.2

    # If mtime is equal to last_mtime, does not reload
    pol3, mtime3, last_check3 = _maybe_hot_reload_policy(
        str(policy_file),
        dummy_policy_new,
        last_mtime=new_mtime,
        last_check_wall=t0 + 1.2,
        check_interval=1.0,
        now=t0 + 2.5,
    )
    assert pol3 is dummy_policy_new
    assert mtime3 == new_mtime
    assert last_check3 == t0 + 2.5

    # 3. If checkpoint temporarily fails to load (e.g. mid-write / corrupt), preserves current_policy without raising
    def broken_loader(p):
        raise RuntimeError("Mock file partially written / corrupt")

    monkeypatch.setattr("tools.robot.interactive_viewer.load_viewer_policy", broken_loader)
    monkeypatch.setattr(os.path, "getmtime", lambda p: new_mtime + 5.0)

    pol4, mtime4, last_check4 = _maybe_hot_reload_policy(
        str(policy_file),
        dummy_policy_new,
        last_mtime=new_mtime,
        last_check_wall=t0 + 2.5,
        check_interval=1.0,
        now=t0 + 4.0,
    )
    assert pol4 is dummy_policy_new
    assert mtime4 == new_mtime
    assert last_check4 == t0 + 4.0

    # Also handles getmtime raising FileNotFoundError safely
    def broken_getmtime(p):
        raise FileNotFoundError("Policy file removed")

    monkeypatch.setattr(os.path, "getmtime", broken_getmtime)
    pol5, mtime5, last_check5 = _maybe_hot_reload_policy(
        str(policy_file),
        dummy_policy_new,
        last_mtime=new_mtime,
        last_check_wall=t0 + 4.0,
        check_interval=1.0,
        now=t0 + 6.0,
    )
    assert pol5 is dummy_policy_new
    assert mtime5 == new_mtime
    assert last_check5 == t0 + 6.0


def test_viewer_setup_refreshes_bvh_and_rate_limits_head_scan(monkeypatch):
    import mujoco
    from sim.env.env_config import _DEFAULT_CFG
    from tools.robot import interactive_viewer as iv

    model, data, target_pose = iv._setup_viewer_scene("src/robot/cyberduck_v2.xml", 0.002, stage=3, stairs=False, pose="stand")
    ref_bvh = model.bvh_aabb.copy()
    mujoco.mj_setConst(model, data)
    np.testing.assert_allclose(model.bvh_aabb, ref_bvh, rtol=0.0, atol=1e-7)

    monkeypatch.setattr(iv, "extract_viewer_observation", lambda *a, **k: np.zeros(37, dtype=np.float32))
    monkeypatch.setattr(iv, "policy_step", lambda *a, **k: np.zeros(8, dtype=np.float32))
    last_targets = target_pose.copy()
    targets, new_last, _ = iv._step_viewer_policy_control(
        object(), model, data, (0.2, 0.0, 0.0),
        np.zeros(8, dtype=np.float32), last_targets, 0, 0.02, head_scan=(1.0, 0.5),
    )
    max_delta = _DEFAULT_CFG.MAX_VELOCITY * 0.02
    assert targets[0] == pytest.approx(max_delta, abs=1e-6)
    assert targets[1] == pytest.approx(max_delta, abs=1e-6)
    np.testing.assert_array_equal(targets, new_last)
