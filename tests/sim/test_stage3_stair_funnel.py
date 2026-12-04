"""Stage 3 stair-entry heading alignment and planner safety contracts."""

import math

import mujoco
import numpy as np
import pytest

from sim.env.env_config import quat_to_yaw
from sim.env.run_parallel_sim import ParallelSimRunner


CLEAR_RAYS = np.full(5, 2.0, dtype=np.float32)
ENTRY_POSES = [
    (1.4001, -0.32, -0.81),
    (1.550, -0.065, -0.81),
    (1.653, -0.276, 0.80),
    (1.653, -0.276, 0.51),
    (1.700, 0.32, 0.80),
    (2.100, -0.20, -0.81),
]


@pytest.fixture
def runner():
    sim = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0), num_envs=1, num_threads=1,
    )
    try:
        sim.reset()
        yield sim
    finally:
        sim.close()


def _place(runner, x, y, yaw, env_idx=0):
    data = runner.datas[env_idx]
    data.qpos[:3] = [x, y, 0.202]
    data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
    data.qvel[:] = 0.0
    mujoco.mj_forward(runner.model, data)


def _planner_command(runner, rays=CLEAR_RAYS, env_idx=0):
    data = runner.datas[env_idx]
    pos = np.asarray(data.qpos[:2], dtype=np.float32)
    goal = np.asarray(runner.nav_goal_xy, dtype=np.float32).copy()
    if runner.terrain_mode == "curriculum" and goal[0] > pos[0]:
        lookahead = 0.55 if abs(float(pos[1])) > 0.22 else 0.85
        goal[0] = min(float(goal[0]), float(pos[0]) + lookahead)
    return runner.nav_planner.compute_command_from_quat(
        pos_xy=pos, quat_wxyz=np.asarray(data.qpos[3:7], dtype=np.float32),
        goal_xy=goal, lidar_ranges=rays,
    )


def _target_and_error(runner):
    x, y = map(float, np.asarray(runner.datas[0].qpos[:2], dtype=np.float32))
    yaw = float(quat_to_yaw(runner.datas[0].qpos[3:7]))
    dx = max(0.25, runner.stair_min_x + 0.25 - x) if x < runner.stair_min_x else 0.50
    target = float(np.clip(math.atan2(-y, dx), -0.25, 0.25))
    error = math.atan2(math.sin(target - yaw), math.cos(target - yaw))
    return target, error


@pytest.mark.parametrize("pose", ENTRY_POSES)
@pytest.mark.parametrize("blocked", [False, True], ids=["clear", "front-hard-stop"])
def test_inner_lane_straightens_heading_and_preserves_planner_stop(runner, pose, blocked):
    _place(runner, *pose)
    rays = np.array([2.0, 2.0, 0.10, 2.0, 2.0], dtype=np.float32) if blocked else CLEAR_RAYS
    planned = _planner_command(runner, rays)
    target, error = _target_and_error(runner)
    runner.update_nav_commands([0], lidar_obs=rays)
    command = runner.commands[0]

    assert -0.25 <= target <= 0.25
    assert abs(error) > 0.25
    assert command.dtype == np.float32
    assert command[2] == pytest.approx(np.clip(2.0 * error, -0.55, 0.55))
    assert command[2] * error > 0.0
    assert command[1] == planned[1]
    assert command[0] <= planned[0]
    max_vx = float(runner.nav_planner.cfg.max_vx)
    cap = max_vx - (max_vx - 0.12) * min(1.0, (abs(error) - 0.25) / 0.55)
    assert command[0] == pytest.approx(min(float(planned[0]), cap))
    if blocked:
        assert planned[0] == command[0] == 0.0
    else:
        assert command[0] > 0.0


def test_aligned_centerline_keeps_real_planner_speed(runner):
    _place(runner, 1.55, 0.0, 0.0)
    planned = _planner_command(runner)
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    np.testing.assert_array_equal(runner.commands[0], planned)
    assert runner.commands[0, 0] > 0.18


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_real_planner_forward_speed_is_continuous_across_heading_threshold(runner, sign):
    speeds = []
    for magnitude in [0.249999, 0.250001]:
        _place(runner, 1.55, 0.0, sign * magnitude)
        planned = _planner_command(runner)
        runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
        speeds.append(float(runner.commands[0, 0]))
        assert runner.commands[0, 0] == planned[0]
    assert abs(speeds[1] - speeds[0]) < 1e-4


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("max_vx", [0.17, 0.25, 0.40])
@pytest.mark.parametrize("magnitude,fraction", [(0.250001, 1e-6 / 0.55), (0.525, 0.5), (0.80, 1.0), (1.0, 1.0)])
def test_heading_speed_cap_tapers_from_configured_limit(runner, monkeypatch, sign, max_vx, magnitude, fraction):
    _place(runner, 1.55, 0.0, sign * magnitude)
    runner.nav_planner.cfg.max_vx = max_vx
    planned = np.array([max_vx, 0.013, 0.17], dtype=np.float32)
    monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", lambda **kwargs: planned.copy())
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    expected = max_vx * (1.0 - fraction) + 0.12 * fraction
    assert runner.commands[0, 0] == pytest.approx(expected, abs=1e-7)
    assert runner.commands[0, 0] <= planned[0]
    assert runner.commands[0, 1] == planned[1]
    assert runner.commands[0, 2] == pytest.approx(np.clip(-2.0 * sign * magnitude, -0.55, 0.55))


@pytest.mark.parametrize("yaw", [-0.81, 0.80])
@pytest.mark.parametrize("blocked", [False, True], ids=["clear", "front-hard-stop"])
def test_large_heading_error_caps_speed_and_preserves_real_planner_stop(runner, yaw, blocked):
    _place(runner, 1.55, 0.0, yaw)
    rays = np.array([2.0, 2.0, 0.10, 2.0, 2.0], dtype=np.float32) if blocked else CLEAR_RAYS
    planned = _planner_command(runner, rays)
    runner.update_nav_commands([0], lidar_obs=rays)
    assert runner.commands[0, 0] == min(planned[0], np.float32(0.12))
    if blocked:
        assert runner.commands[0, 0] == planned[0] == 0.0


@pytest.mark.parametrize("side", [-1.0, 1.0])
@pytest.mark.parametrize("blocked", [False, True], ids=["clear", "front-hard-stop"])
def test_aligned_corridor_overlap_preserves_real_planner_command(runner, side, blocked):
    _place(runner, 1.653, side * 0.276, -side * 0.49)
    rays = np.array([2.0, 2.0, 0.10, 2.0, 2.0], dtype=np.float32) if blocked else CLEAR_RAYS
    planned = _planner_command(runner, rays)
    _, error = _target_and_error(runner)
    assert abs(error) < 0.25
    if not blocked:
        assert side * planned[2] > 0.0
    runner.update_nav_commands([0], lidar_obs=rays)
    np.testing.assert_array_equal(runner.commands[0], planned)
    if blocked:
        assert runner.commands[0, 0] == planned[0] == 0.0


@pytest.mark.parametrize("side", [-1.0, 1.0])
@pytest.mark.parametrize("magnitude", [0.0, 0.49], ids=["at-threshold", "aligned"])
@pytest.mark.parametrize("speed", [0.0, 0.23])
def test_aligned_corridor_overlap_preserves_stop_and_lateral_speed(runner, monkeypatch, side, magnitude, speed):
    _place(runner, 1.653, side * 0.276, -side * magnitude)
    planned = np.array([speed, 0.013, side * 0.17], dtype=np.float32)
    monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", lambda **kwargs: planned.copy())
    _, error = _target_and_error(runner)
    assert abs(error) <= 0.25
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    expected = planned.copy()
    if magnitude == 0.0:
        expected[2] = np.float32(-side * 0.35)
    np.testing.assert_array_equal(runner.commands[0], expected)
    assert runner.commands[0, 0] == planned[0]
    assert runner.commands[0, 1] == planned[1]


@pytest.mark.parametrize("side", [-1.0, 1.0])
@pytest.mark.parametrize("planner_kind", ["synthetic", "real"])
def test_corridor_guard_survives_inner_lane_funnel_restore(runner, monkeypatch, side, planner_kind):
    _place(runner, 1.55, side * 0.28, 0.0)
    if planner_kind == "synthetic":
        planned = np.array([0.20, 0.20, side * 0.502], dtype=np.float32)
        monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", lambda **kwargs: planned.copy())
        rays = CLEAR_RAYS
    else:
        rays = np.array(
            [0.20, 0.20, 0.20, 2.0, 2.0] if side > 0 else [2.0, 2.0, 0.20, 0.20, 0.20],
            dtype=np.float32,
        )
        planned = _planner_command(runner, rays)

    runner.update_nav_commands([0], lidar_obs=rays)
    command = runner.commands[0]
    np.testing.assert_array_equal(command[:2], planned[:2])
    assert command[2] == pytest.approx(-side * 0.35, abs=1e-7)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_clamped_centerline_target_leaves_gently_aligned_heading_alone(runner, monkeypatch, side):
    _place(runner, 1.653, side * 0.276, -side * 0.10)
    planned = np.array([0.23, 0.0, -side * 0.17], dtype=np.float32)
    monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", lambda **kwargs: planned.copy())
    target, error = _target_and_error(runner)
    assert target == -side * 0.25
    assert abs(error) < 0.25
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    np.testing.assert_array_equal(runner.commands[0], planned)


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_heading_error_wraps_across_pi_and_respects_turn_limit(runner, side):
    _place(runner, 1.55, side * 0.065, side * (math.pi - 0.01))
    runner.nav_planner.cfg.max_wz = 0.37
    planned = _planner_command(runner)
    _, error = _target_and_error(runner)
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    assert math.copysign(1.0, error) == side
    assert runner.commands[0, 2] == pytest.approx(side * 0.37)
    assert runner.commands[0, 0] == planned[0] == 0.0


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("above", [False, True], ids=["at-threshold", "above-threshold"])
def test_heading_threshold_preserves_commands_until_strictly_exceeded(runner, monkeypatch, sign, above):
    yaw = sign * (np.nextafter(0.25, np.inf) if above else 0.25)
    _place(runner, 1.55, 0.0, yaw)
    planned = np.array([0.23, 0.013, 0.17], dtype=np.float32)
    monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", lambda **kwargs: planned.copy())
    # Isolate the exact guard threshold from quaternion conversion roundoff.
    monkeypatch.setattr("sim.env.run_parallel_sim.quat_to_yaw", lambda quat: yaw)
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    if above:
        assert runner.commands[0, 0] == planned[0]
        assert runner.commands[0, 2] == pytest.approx(-2.0 * yaw)
        assert runner.commands[0, 1] == planned[1]
    else:
        np.testing.assert_array_equal(runner.commands[0], planned)


@pytest.mark.parametrize("speed", [0.0, 0.06, 0.12])
def test_funnel_never_raises_a_slower_planner_speed(runner, monkeypatch, speed):
    _place(runner, 1.55, -0.065, -0.81)
    planned = np.array([speed, 0.0, -0.17], dtype=np.float32)
    monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", lambda **kwargs: planned.copy())
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    assert runner.commands[0, 0] == planned[0]
    assert runner.commands[0, 2] > 0.45


def test_outer_lane_cliff_brake_and_inward_release_remain_intact(runner):
    _place(runner, 1.55, 0.44, 0.0)
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    assert runner.commands[0, 0] == 0.0
    assert runner.commands[0, 2] < -0.45

    _place(runner, 1.55, 0.44, -0.50)
    runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
    assert 0.0 < runner.commands[0, 0] <= np.float32(0.16)
    assert runner.commands[0, 2] < 0.0


def test_inner_funnel_steering_applies_after_corridor_guard(runner):
    for yaw, expected_wz in [(0.80, -0.55), (-0.80, 0.55)]:
        _place(runner, 1.653, -0.276, yaw)
        planned = _planner_command(runner)
        runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
        assert runner.commands[0, 2] == pytest.approx(expected_wz)
        assert runner.commands[0, 0] <= planned[0]
        assert runner.commands[0, 1] == planned[1]


@pytest.mark.parametrize("stage,terrain", [(1, "curriculum"), (2, "curriculum"), (3, "flat"), (3, "stairs")])
@pytest.mark.parametrize("blocked", [False, True])
def test_other_stages_and_terrain_modes_keep_planner_commands(stage, terrain, blocked):
    sim = ParallelSimRunner(
        stage=stage, terrain_mode=terrain, use_nav_planner=True,
        nav_goal_xy=(4.5, 0.0), num_envs=1, num_threads=1,
    )
    try:
        sim.reset()
        _place(sim, 1.55, -0.065, -0.81)
        rays = np.array([2.0, 2.0, 0.10, 2.0, 2.0], dtype=np.float32) if blocked else CLEAR_RAYS
        planned = _planner_command(sim, rays)
        sim.update_nav_commands([0], lidar_obs=rays)
        np.testing.assert_array_equal(sim.commands[0], planned)
    finally:
        sim.close()


@pytest.mark.parametrize("boundary", ["entry", "exit"])
def test_inner_funnel_x_range_respects_adjacent_float32_positions(runner, boundary):
    limit = runner.stair_min_x - 0.30 if boundary == "entry" else runner.stair_max_x
    below = np.float32(limit)
    if float(below) >= limit:
        below = np.nextafter(below, np.float32(-np.inf))
    above = np.nextafter(below, np.float32(np.inf))
    for x in [below, above]:
        _place(runner, float(x), -0.065, -0.81)
        planned = _planner_command(runner)
        runner.update_nav_commands([0], lidar_obs=CLEAR_RAYS)
        inside = runner.stair_min_x - 0.30 <= float(x) <= runner.stair_max_x
        if inside:
            assert runner.commands[0, 0] <= np.float32(0.12)
        else:
            np.testing.assert_array_equal(runner.commands[0], planned)


@pytest.mark.parametrize("width", [5, 42])
def test_scalar_and_batched_lidar_inputs_produce_identical_commands(width):
    sim = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", nav_goal_xy=(4.5, 0.0),
        num_envs=2, num_threads=1,
    )
    try:
        sim.reset()
        for idx in range(2):
            _place(sim, 1.653, -0.276, 0.80, env_idx=idx)
        rays = np.full(width, 2.0, dtype=np.float32)
        sim.update_nav_commands([0], lidar_obs=rays)
        scalar = sim.commands[0].copy()
        sim.update_nav_commands([0, 1], lidar_obs=np.tile(rays, (2, 1)))
        np.testing.assert_array_equal(sim.commands, np.tile(scalar, (2, 1)))
        assert sim.commands.dtype == np.float32
        assert scalar[0] == _planner_command(sim)[0]
        assert scalar[2] < -0.45
    finally:
        sim.close()


def _kinematics_sweep(seed=None):
    sim = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", randomize_pillars=seed is not None,
        nav_goal_xy=(4.5, 0.0), num_envs=1, num_threads=1,
    )
    try:
        if seed is not None:
            sim.rng = np.random.default_rng(seed)
        sim.reset()
        active = [g for g in sim.obstacle_geom_ids if sim.model.geom_pos[g, 2] > 0.0]
        x = y = yaw = 0.0
        dt = sim.control_dt
        pillar_hits = 0
        edge_fall = False
        max_stair_abs_y = 0.0
        for step in range(900):
            hy, hp = sim.head_scanners[0].desired_head_angles("SCAN_NAV", step * dt)
            _place(sim, x, y, yaw)
            sim.datas[0].qpos[7:9] = [hy, hp]
            mujoco.mj_forward(sim.model, sim.datas[0])
            sim.episode_steps[0] = step
            sim.update_nav_commands([0])
            vx, _, wz = map(float, sim.commands[0])
            nx = x + vx * 0.85 * math.cos(yaw) * dt
            ny = y + vx * 0.85 * math.sin(yaw) * dt
            next_yaw = yaw + wz * 0.55 * dt
            yaw = math.atan2(math.sin(next_yaw), math.cos(next_yaw))
            if any(
                np.hypot(nx - sim.model.geom_pos[g, 0], ny - sim.model.geom_pos[g, 1])
                < sim.model.geom_size[g, 0] + 0.088 for g in active
            ):
                pillar_hits += 1
            else:
                x, y = nx, ny
            if sim.stair_min_x <= x <= sim.stair_max_x:
                max_stair_abs_y = max(max_stair_abs_y, abs(y))
                if abs(y) > sim.stair_half_w + 0.04:
                    edge_fall = True
                    break
        return dict(
            x=x, y=y, yaw=yaw, pillar_hits=pillar_hits, edge_fall=edge_fall,
            max_stair_abs_y=max_stair_abs_y, steps=step + 1,
        )
    finally:
        sim.close()


@pytest.mark.parametrize("seed", [None, 123], ids=["nominal", "seed-123"])
def test_stage3_scanner_kinematics_reach_stairs_without_collision_or_edge_fall(seed):
    result = _kinematics_sweep(seed)
    assert result["x"] >= 1.80, result
    assert result["pillar_hits"] == 0, result
    assert not result["edge_fall"], result
