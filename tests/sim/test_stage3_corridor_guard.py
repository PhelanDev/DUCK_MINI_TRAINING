import math

import mujoco
import numpy as np
import pytest

from sim.behaviors.nav_planner import curriculum_lookahead
from sim.env.run_parallel_sim import ParallelSimRunner


@pytest.fixture
def runner():
    sim = ParallelSimRunner(
        stage=3,
        terrain_mode="curriculum",
        use_nav_planner=True,
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
        num_envs=1,
        num_threads=1,
    )
    try:
        yield sim
    finally:
        sim.close()


def _place(runner, x, y, yaw):
    data = runner.datas[0]
    data.qpos[:3] = [x, y, 0.202]
    data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    data.qvel[:] = 0.0
    mujoco.mj_forward(runner.model, data)


def test_lookahead_is_continuous_at_former_lateral_threshold(runner):
    before = curriculum_lookahead(0.219)
    after = curriculum_lookahead(0.221)
    assert abs(after - before) < 0.01

    commands = []
    for y in (0.219, 0.221):
        _place(runner, 0.8, y, 0.0)
        runner.update_nav_commands([0], lidar_obs=np.full(5, 2.0, dtype=np.float32))
        commands.append(float(runner.commands[0, 0]))
    assert abs(commands[1] - commands[0]) <= 0.03 + 1e-6


def test_stage3_lane_controller_does_not_reverse_obstacle_turn_at_yaw_boundary(runner):
    rays = np.array([0.3, 0.3, 0.3, 0.3, 2.0], dtype=np.float32)
    runner.last_stage3_commands[0] = [0.12, 0.0, 0.55]
    outputs = []
    for yaw in (0.249, 0.251):
        _place(runner, 1.71, 0.0, yaw)
        runner.update_nav_commands([0], lidar_obs=rays)
        outputs.append(runner.commands[0].copy())
    assert outputs[0][2] > 0.0 and outputs[1][2] > 0.0
    assert abs(float(outputs[1][2] - outputs[0][2])) <= 0.12 + 1e-6


def test_stage3_commands_are_rate_limited_and_reset_per_environment(runner, monkeypatch):
    monkeypatch.setattr(
        runner.nav_planner,
        "compute_command_from_quat",
        lambda **kwargs: np.array([0.20, 0.0, 0.55], dtype=np.float32),
    )
    _place(runner, 0.6, 0.0, 0.0)
    runner.last_stage3_commands[0] = 0.0
    previous = np.zeros(3, dtype=np.float32)
    for _ in range(8):
        runner.update_nav_commands([0], lidar_obs=np.full(5, 2.0, dtype=np.float32))
        command = runner.commands[0].copy()
        assert abs(float(command[0] - previous[0])) <= 0.03 + 1e-6
        assert abs(float(command[2] - previous[2])) <= 0.12 + 1e-6
        previous = command

    runner.reset_env(0)
    assert abs(float(runner.last_stage3_commands[0, 0])) <= 0.03 + 1e-6
    assert abs(float(runner.last_stage3_commands[0, 2])) <= 0.12 + 1e-6


def test_stage3_edge_braking_is_smooth_and_heading_sensitive(runner):
    base = np.array([0.2, 0.0, 0.0], dtype=np.float32)
    outward = [
        runner._stage3_lane_command(base, np.array([1.8, y]), math.pi / 2)
        for y in (0.38, 0.41, 0.44)
    ]
    inward = runner._stage3_lane_command(base, np.array([1.8, 0.44]), -math.pi / 2)
    assert outward[0][0] > outward[1][0] > outward[2][0] >= 0.0
    assert inward[0] == pytest.approx(base[0])


@pytest.mark.parametrize(
    "stage,terrain_mode",
    [(0, "curriculum"), (1, "curriculum"), (2, "curriculum"), (3, "flat"), (3, "stairs")],
)
def test_other_stages_and_terrain_modes_do_not_use_stage3_command_slew(stage, terrain_mode):
    sim = ParallelSimRunner(
        stage=stage,
        terrain_mode=terrain_mode,
        use_nav_planner=True,
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
        num_envs=1,
        num_threads=1,
    )
    try:
        _place(sim, 1.653, -0.276, 0.8)
        lookahead = 0.55 if terrain_mode == "curriculum" and abs(-0.276) > 0.22 else 0.85
        goal_x = min(4.5, 1.653 + lookahead) if terrain_mode == "curriculum" else 4.5
        planned = sim.nav_planner.compute_command_from_quat(
            pos_xy=np.array([1.653, -0.276], dtype=np.float32),
            quat_wxyz=sim.datas[0].qpos[3:7].copy(),
            goal_xy=np.array([goal_x, 0.0], dtype=np.float32),
            lidar_ranges=np.full(5, 2.0, dtype=np.float32),
        )
        sim.update_nav_commands([0], lidar_obs=np.full(5, 2.0, dtype=np.float32))
        if stage == 1 and terrain_mode == "curriculum":
            assert sim.commands[0, 2] == pytest.approx(0.35)
        else:
            np.testing.assert_array_equal(sim.commands[0], planned)
    finally:
        sim.close()
