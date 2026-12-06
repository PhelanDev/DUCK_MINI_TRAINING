"""Stage 3 planner continuity and physical reset contracts."""

import math

import mujoco
import numpy as np
import pytest

from sim.env.run_parallel_sim import ParallelSimRunner


def _place(runner, x, y, yaw, env_idx=0):
    data = runner.datas[env_idx]
    data.qpos[:3] = [x, y, 0.202]
    data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    data.qvel[:] = 0.0
    mujoco.mj_forward(runner.model, data)


def test_yaw_boundary_preserves_smooth_obstacle_avoidance_direction():
    runner = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", use_nav_planner=True,
        randomize_pillars=False, nav_goal_xy=(4.5, 0.0), num_envs=1, num_threads=1,
    )
    try:
        rays = np.array([0.3, 0.3, 0.3, 0.3, 2.0], dtype=np.float32)
        outputs = []
        for yaw in (0.249, 0.251):
            _place(runner, 1.71, 0.0, yaw)
            runner.last_stage3_commands[0] = [0.12, 0.0, 0.55]
            runner.update_nav_commands([0], lidar_obs=rays)
            outputs.append(runner.commands[0].copy())
        assert all(output[2] > 0.0 for output in outputs)
        assert abs(float(outputs[1][2] - outputs[0][2])) <= 0.12 + 1e-6
    finally:
        runner.close()


def test_stage3_lane_guidance_does_not_apply_heading_speed_cap():
    runner = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", use_nav_planner=True,
        randomize_pillars=False, nav_goal_xy=(4.5, 0.0), num_envs=1, num_threads=1,
    )
    try:
        _place(runner, 1.71, 0.10, 0.60)
        rays = np.full(5, 2.0, dtype=np.float32)
        planned = runner.nav_planner.compute_command_from_quat(
            pos_xy=np.array([1.71, 0.10], dtype=np.float32),
            quat_wxyz=runner.datas[0].qpos[3:7].copy(),
            goal_xy=np.array([2.56, 0.0], dtype=np.float32),
            lidar_ranges=rays,
            continuous_steering=True,
        )
        target = runner._stage3_lane_command(planned, np.array([1.71, 0.10]), 0.60)
        runner.last_stage3_commands[0] = target
        runner.update_nav_commands([0], lidar_obs=rays)
        assert runner.commands[0, 0] == pytest.approx(target[0], abs=1e-6)
        assert runner.commands[0, 0] > 0.15
    finally:
        runner.close()


@pytest.mark.parametrize("width", [5, 42])
def test_scalar_and_batch_rays_produce_matching_slewed_commands(width):
    runner = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", nav_goal_xy=(4.5, 0.0),
        num_envs=2, num_threads=1,
    )
    try:
        runner.reset()
        for idx in range(2):
            _place(runner, 1.653, -0.276, 0.80, idx)
            runner.last_stage3_commands[idx] = 0.0
        rays = np.full(width, 2.0, dtype=np.float32)
        runner.update_nav_commands([0], lidar_obs=rays)
        single = runner.commands[0].copy()
        runner.last_stage3_commands[1] = 0.0
        runner.update_nav_commands([1], lidar_obs=np.tile(rays, (1, 1)))
        np.testing.assert_allclose(runner.commands[1], single, atol=1e-6)
        assert abs(float(single[2])) <= 0.12 + 1e-6
    finally:
        runner.close()
