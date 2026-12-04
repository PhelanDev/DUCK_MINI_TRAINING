import math

import numpy as np
import pytest


def _command_at_pose(runner, x, y, yaw, lidar=None, step=0, planner_command=None):
    import mujoco

    data = runner.datas[0]
    data.qpos[:3] = [x, y, 0.202]
    data.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
    data.qvel[:] = 0.0
    mujoco.mj_forward(runner.model, data)
    runner.episode_steps[0] = step
    if planner_command is not None:
        runner.nav_planner.compute_command_from_quat = lambda **kwargs: np.asarray(
            planner_command, dtype=np.float32
        )
    runner.update_nav_commands([0], lidar_obs=np.full(5, 2.0, dtype=np.float32) if lidar is None else lidar)
    return runner.commands[0, :3].copy()


@pytest.mark.parametrize(
    ("x", "y", "yaw", "expected_yaw"),
    [
        (1.25, -0.276, 0.8, None),
        (1.25, 0.276, -0.8, None),
        (1.653, -0.276, 0.8, 0.47),
        (1.598, 0.294, -0.8, -0.49),
        (1.653, 0.276, -0.8, -0.47),
        (1.598, -0.294, 0.8, 0.49),
    ],
)
def test_stage3_inward_heading_keeps_planner_wz_and_converges(x, y, yaw, expected_yaw):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=3,
        terrain_mode="curriculum",
        use_nav_planner=True,
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
        num_envs=1,
        num_threads=1,
    )
    try:
        command = _command_at_pose(runner, x, y, yaw)
        planner_command = runner.nav_planner.compute_command_from_quat(
            pos_xy=np.array([x, y], dtype=np.float32),
            quat_wxyz=runner.datas[0].qpos[3:7].copy(),
            goal_xy=np.array([min(4.5, x + (0.55 if abs(y) > 0.22 else 0.85)), 0.0], dtype=np.float32),
            lidar_ranges=np.full(5, 2.0, dtype=np.float32),
        )
        assert np.array_equal(command[:2], planner_command[:2])

        if x < 1.40:
            assert command[2] == pytest.approx(float(planner_command[2]), abs=1e-6)
            return

        target_yaw = float(np.clip(math.atan2(-y, 0.50), -0.25, 0.25))
        yaw_err = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
        expected_wz = float(np.clip(yaw_err * 2.0, -0.55, 0.55))
        assert command[2] == pytest.approx(expected_wz, abs=1e-6)
        assert command[2] * yaw < 0.0
        assert abs(command[2]) > 0.35

        sim_x, sim_y, sim_yaw = x, y, yaw
        for step in range(round(3.0 / runner.control_dt)):
            command = _command_at_pose(runner, sim_x, sim_y, sim_yaw, step=step)
            dt = runner.control_dt
            sim_x += float(command[0]) * 0.85 * np.cos(sim_yaw) * dt
            sim_y += float(command[0]) * 0.85 * np.sin(sim_yaw) * dt
            sim_yaw = float(
                np.arctan2(
                    np.sin(sim_yaw + float(command[2]) * 0.20 * dt),
                    np.cos(sim_yaw + float(command[2]) * 0.20 * dt),
                )
            )

        assert sim_yaw == pytest.approx(expected_yaw, abs=0.06)
        assert abs(sim_yaw) < 0.70
    finally:
        runner.close()


@pytest.mark.parametrize("yaw", [0.0, 0.4])
def test_stage3_corridor_guard_clamps_outward_turn_at_edge(yaw):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=3,
        terrain_mode="curriculum",
        use_nav_planner=True,
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
        num_envs=1,
        num_threads=1,
    )
    try:
        command = _command_at_pose(
            runner,
            0.90,
            0.35,
            yaw,
            lidar=np.array([0.30, 0.30, 0.30, 2.0, 2.0], dtype=np.float32),
        )
        assert command[2] <= 0.0
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("stage", "terrain_mode", "expected_wz"),
    [
        (0, "curriculum", -0.502348423),
        (1, "curriculum", 0.35),
        (2, "curriculum", -0.502348423),
        (3, "flat", -0.55),
    ],
)
def test_other_stages_and_flat_mode_keep_prior_command_behavior(stage, terrain_mode, expected_wz):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=stage,
        terrain_mode=terrain_mode,
        use_nav_planner=True,
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
        num_envs=1,
        num_threads=1,
    )
    try:
        command = _command_at_pose(runner, 1.653, -0.276, 0.8)
        assert command[2] == pytest.approx(expected_wz, abs=1e-6)
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("y", "lidar", "sign"),
    [
        (0.35, [0.30, 0.30, 0.30, 2.0, 2.0], -1),
        (-0.35, [2.0, 2.0, 0.30, 0.30, 0.30], 1),
    ],
)
def test_parallel_edge_guard_handles_both_sides(y, lidar, sign):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        command = _command_at_pose(runner, 0.90, y, 0.0, lidar=np.asarray(lidar, dtype=np.float32))
        assert command[2] * sign >= 0.0
    finally:
        runner.close()


@pytest.mark.parametrize("y", [0.28, -0.28])
@pytest.mark.parametrize("yaw", [0.0, -0.0])
def test_zero_yaw_outward_command_is_clamped(y, yaw):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        wz = 0.502 if y > 0 else -0.502
        command = _command_at_pose(runner, 0.6, y, yaw,
                                   planner_command=[0.2, 0.03, wz])
        assert command[2] == pytest.approx(-0.35 if y > 0 else 0.35, abs=1e-7)
    finally:
        runner.close()


@pytest.mark.parametrize("y", [0.28, -0.28])
@pytest.mark.parametrize("yaw", [1e-6, -1e-6, np.pi - 1e-6, -np.pi + 1e-6])
def test_near_parallel_headings_follow_sine_classification(y, yaw):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        wz = 0.502 if y > 0 else -0.502
        outward = y * np.sin(yaw) >= 0.0
        expected = (-0.35 if y > 0 else 0.35) if outward else wz
        command = _command_at_pose(runner, 0.6, y, yaw,
                                   planner_command=[0.2, 0.03, wz])
        assert command[2] == pytest.approx(expected, abs=1e-7)
    finally:
        runner.close()


@pytest.mark.parametrize("y", [0.20, -0.20])
def test_secondary_guard_clamps_matching_outward_turn(y):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        yaw = 0.8 if y > 0 else -0.8
        wz = 0.5 if y > 0 else -0.5
        command = _command_at_pose(runner, 0.6, y, yaw,
                                   planner_command=[0.2, 0.03, wz])
        assert command[2] == pytest.approx(-0.45 if y > 0 else 0.45, abs=1e-7)
    finally:
        runner.close()


@pytest.mark.parametrize("y,yaw,wz", [
    (0.28, 0.0, 0.0), (0.28, -0.2, -0.2),
    (-0.28, 0.0, 0.0), (-0.28, 0.2, 0.2),
])
def test_zero_and_inward_commands_are_preserved(y, yaw, wz):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        command = _command_at_pose(runner, 0.6, y, yaw,
                                   planner_command=[0.2, 0.03, wz])
        assert command[2] == pytest.approx(wz, abs=1e-7)
    finally:
        runner.close()


@pytest.mark.parametrize("boundary,inside,expected", [
    ("entry", True, -0.35), ("exit", True, -0.35),
    ("entry", False, 0.502), ("exit", False, 0.502),
])
def test_corridor_float32_entry_and_exit_x_boundaries(boundary, inside, expected):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        edge = np.float32(0.35 if boundary == "entry" else runner.stair_max_x)
        direction = np.float32(np.inf if (boundary == "entry") == inside else -np.inf)
        x = float(edge if not inside and boundary == "entry" else
                  np.nextafter(edge, direction))
        if boundary == "exit" and not inside:
            x = float(np.nextafter(edge, np.float32(np.inf)))
        command = _command_at_pose(runner, x, 0.28, 0.0,
                                   planner_command=[0.2, 0.03, 0.502])
        assert command[2] == pytest.approx(expected, abs=1e-7)
    finally:
        runner.close()


@pytest.mark.parametrize("boundary", ["entry", "exit"])
@pytest.mark.parametrize("offset", [-1, 0, 1], ids=["before", "exact", "after"])
def test_corridor_exact_entry_and_exit_x_boundaries(monkeypatch, boundary, offset):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", use_nav_planner=True,
                               randomize_pillars=False, num_envs=1, num_threads=1)
    try:
        edge = 0.35 if boundary == "entry" else runner.stair_max_x
        x = edge if offset == 0 else math.nextafter(edge, math.inf if offset > 0 else -math.inf)
        original_asarray = np.asarray
        observed_x = []

        def preserve_exact_position(values, *args, **kwargs):
            # Neither edge is float32-exact; even float64 nextafter neighbors
            # collapse across it. Preserve only qpos[:2] to test <= itself.
            if (isinstance(values, np.ndarray) and values.shape == (2,)
                    and np.shares_memory(values, runner.datas[0].qpos)):
                position = original_asarray(values, dtype=np.float64)
                observed_x.append(float(position[0]))
                return position
            return original_asarray(values, *args, **kwargs)

        monkeypatch.setattr(np, "asarray", preserve_exact_position)
        command = _command_at_pose(runner, x, 0.28, 0.0,
                                   planner_command=[0.2, 0.03, 0.502])
        assert observed_x == [x]
        outside = (boundary == "entry" and offset < 0) or (boundary == "exit" and offset > 0)
        assert command[2] == pytest.approx(0.502 if outside else -0.35, abs=1e-7)
    finally:
        runner.close()


@pytest.mark.parametrize("stage,mode,stairs_active", [
    (0, "curriculum", True), (1, "curriculum", True), (2, "curriculum", True),
    (1, "stairs", True), (3, "flat", False), (3, "stairs", True),
    (3, "curriculum", False),
])
def test_full_command_array_matches_legacy_guard(stage, mode, stairs_active):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=stage, terrain_mode=mode, use_nav_planner=True,
                               randomize_pillars=False, nav_goal_xy=(4.5, 0.0),
                               num_envs=1, num_threads=1)
    try:
        if mode == "curriculum" and stage == 3 and not stairs_active:
            runner._has_active_stairs = lambda: False
        elif mode == "curriculum" and stage == 1 and stairs_active:
            assert runner._has_active_stairs()

        guarded = _command_at_pose(runner, 0.6, 0.28, 0.0).copy()
        original_stage = runner.curriculum_stage
        runner.curriculum_stage = 0  # The prior guard applied its corridor rules at every stage.
        baseline = _command_at_pose(runner, 0.6, 0.28, 0.0).copy()
        runner.curriculum_stage = original_stage
        assert np.array_equal(guarded, baseline)
        assert guarded.tobytes() == baseline.tobytes()
    finally:
        runner.close()
