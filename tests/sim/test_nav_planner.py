import math

import numpy as np
import pytest

from sim.behaviors.nav_planner import LidarWaypointPlanner, NavPlannerConfig, RAY_ANGLES


@pytest.mark.parametrize("distance", [0.151, 0.20, 0.35, 0.549, 0.55, 0.75, 2.0])
def test_planner_maintains_approach_speed_outside_goal_tolerance(distance):
    planner = LidarWaypointPlanner(NavPlannerConfig(max_vx=0.30, goal_tol=0.15))
    command = planner.compute_command(np.zeros(2), 0.0, np.array([distance, 0]))
    assert command[0] == pytest.approx(0.30 * min(1.0, max(0.55, distance)))
    assert command[0] >= 0.30 * 0.55 - 1e-7
    np.testing.assert_array_equal(planner.compute_command(np.zeros(2), 0.0, np.array([0.14, 0])), 0)


def test_nav_planner_steers_toward_goal_and_avoids_blocked_front():
    planner = LidarWaypointPlanner(NavPlannerConfig())
    # Clear front -> move forward toward goal at (2.0, 0.0)
    cmd_clear = planner.compute_command(
        pos_xy=np.array([0.0, 0.0]),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float32),
    )
    assert cmd_clear[0] > 0.15 and abs(cmd_clear[2]) < 0.05

    # Blocked center & right, wide left (+15/+30 deg = indices 3,4) -> yaw left (wz > 0) and slow vx
    cmd_left = planner.compute_command(
        pos_xy=np.array([0.0, 0.0]),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([0.25, 0.25, 0.25, 1.80, 1.90], dtype=np.float32),
    )
    assert cmd_left[2] > 0.15
    assert cmd_left[0] < cmd_clear[0]


def test_nav_planner_steers_right_when_left_blocked():
    planner = LidarWaypointPlanner(NavPlannerConfig())
    cmd_clear = planner.compute_command(
        pos_xy=np.array([0.0, 0.0]),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([2.0, 2.0, 2.0, 2.0, 2.0], dtype=np.float32),
    )
    # Blocked center & left (indices 2, 3, 4), wide right (indices 0, 1: -30, -15 deg)
    cmd_right = planner.compute_command(
        pos_xy=np.array([0.0, 0.0]),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([1.80, 1.90, 0.25, 0.25, 0.25], dtype=np.float32),
    )
    assert cmd_right[2] < -0.15  # wz < 0 steers right
    assert cmd_right[0] < cmd_clear[0]


def test_nav_planner_stops_at_goal():
    planner = LidarWaypointPlanner(NavPlannerConfig(goal_tol=0.15))
    pos = np.array([1.95, 0.02])
    goal = np.array([2.0, 0.0])
    assert planner.is_goal_reached(pos, goal)
    cmd = planner.compute_command(pos, yaw=0.0, goal_xy=goal)
    assert np.allclose(cmd, 0.0)

    # Away from goal
    assert not planner.is_goal_reached(np.array([0.0, 0.0]), goal)


def test_nav_planner_handles_none_short_lidar_and_quat_wraparound():
    planner = LidarWaypointPlanner()
    pos = np.array([0.0, 0.0])
    goal = np.array([0.0, 2.0])  # +90 deg left

    # 1. lidar_ranges=None steers toward bearing (+pi/2 -> wz > 0)
    cmd_none = planner.compute_command(pos, yaw=0.0, goal_xy=goal, lidar_ranges=None)
    assert cmd_none.shape == (3,)
    assert cmd_none.dtype == np.float32
    assert cmd_none[2] > 0.2

    # 2. Fewer than 5 rays does not crash
    cmd_short = planner.compute_command(pos, yaw=0.0, goal_xy=goal, lidar_ranges=np.array([1.0, 1.0]))
    assert cmd_short.shape == (3,)
    assert cmd_short.dtype == np.float32
    assert cmd_short[2] > 0.2

    # 3. Negative / zero distance handling
    cmd_neg = planner.compute_command(
        pos,
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([-1.0, 0.0, 2.0, 2.0, 2.0], dtype=np.float32),
    )
    assert not np.isnan(cmd_neg).any()
    assert not np.isinf(cmd_neg).any()

    # 4. compute_command_from_quat with identity quat [1, 0, 0, 0]
    cmd_quat = planner.compute_command_from_quat(
        pos_xy=pos,
        quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        goal_xy=np.array([2.0, 0.0]),
    )
    assert cmd_quat[0] > 0.15
    assert abs(cmd_quat[2]) < 0.05

    # 5. compute_command_from_quat with 90-deg yaw quat (cos(pi/4), 0, 0, sin(pi/4))
    # Facing +Y, goal at (2, 0) is to the robot's right (-90 deg -> wz < 0)
    q_90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float32)
    cmd_turn_right = planner.compute_command_from_quat(
        pos_xy=pos,
        quat_wxyz=q_90,
        goal_xy=np.array([2.0, 0.0]),
    )
    assert cmd_turn_right[2] < -0.15


def test_parallel_sim_runner_nav_planner_integration():
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        num_threads=1,
        max_episode_steps=20,
        stage=1,
        use_nav_planner=True,
        nav_goal_xy=(2.0, 0.0),
    )
    try:
        assert runner.use_nav_planner is True
        assert isinstance(runner.nav_planner, LidarWaypointPlanner)
        assert np.allclose(runner.nav_goal_xy, [2.0, 0.0])

        obs = runner.reset()
        # Env 0 starts at (0, 0) facing +X, goal at (2, 0) -> positive forward velocity cmd
        assert runner.commands[0, 0] > 0.1
        # Observation channel 6:9 matches runner.commands
        assert np.allclose(obs[0, 6:9], runner.commands[0, :3], atol=1e-5)

        # Place robot close to pillar_l1_left (located around x=0.55, y=0.10)
        pillar_gid = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l1_left")
        p_pos = runner.model.geom_pos[pillar_gid]
        runner.datas[0].qpos[0] = p_pos[0] - 0.25  # 25cm in front of pillar
        runner.datas[0].qpos[1] = p_pos[1]
        runner.datas[0].qpos[2] = 0.202
        runner.datas[0].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        runner.datas[0].qvel[:] = 0.0
        mujoco.mj_forward(runner.model, runner.datas[0])

        runner.update_nav_commands(env_indices=[0])
        # Front ray is blocked by pillar -> robot steers away (wz != 0)
        assert abs(runner.commands[0, 2]) > 0.05

        # Place robot at goal position -> commands zeroed
        runner.datas[0].qpos[0] = 2.0
        runner.datas[0].qpos[1] = 0.0
        runner.datas[0].qpos[2] = 0.202
        runner.datas[0].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        runner.datas[0].qvel[:] = 0.0
        mujoco.mj_forward(runner.model, runner.datas[0])

        runner.update_nav_commands(env_indices=[0])
        assert np.allclose(runner.commands[0, :3], 0.0, atol=1e-5)

        # Take one step and verify next_obs contains updated nav commands
        actions = np.zeros((runner.num_envs, runner.action_dim), dtype=np.float32)
        next_obs, rewards, dones, infos = runner.step(actions)
        assert np.allclose(next_obs[0, 6:9], runner.commands[0, :3], atol=1e-5)
    finally:
        runner.close()


@pytest.mark.parametrize("goal_xy,yaw", [((0.0, 2.0), np.pi / 2), ((0.0, -2.0), -np.pi / 2), ((2.0, 0.0), 0.0)])
def test_nav_planner_stage0_bearing_heading_and_yaw_termination(goal_xy, yaw):
    """F5: Stage 0 navigation must align target_yaw to waypoint bearing rather than world-X."""
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        num_threads=1,
        max_episode_steps=50,
        stage=0,
        terrain_mode="flat",
        use_nav_planner=True,
        nav_goal_xy=goal_xy,
    )
    try:
        runner.reset()
        d = runner.datas[0]
        d.qpos[0:3] = [0.0, 0.0, 0.202]
        d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.model, d)
        runner.update_nav_commands(env_indices=[0])

        # Facing goal -> straight forward command (|wz| < 0.05) and no heading penalty or yaw_fallen
        assert abs(runner.commands[0, 2]) < 0.05
        assert runner.commands[0, 0] > 0.1
        _, _, dones, infos = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert not dones[0], f"Aligned navigation goal={goal_xy} yaw={yaw:.2f} triggered false fall"
        assert infos[0]["heading_penalty"] == pytest.approx(0.0, abs=1e-3)

        # Slightly off bearing within straight-command deadband (|wz| < 0.05) -> negative heading_penalty
        slight_off_yaw = yaw + 0.03
        d.qpos[3:7] = [np.cos(slight_off_yaw / 2.0), 0.0, 0.0, np.sin(slight_off_yaw / 2.0)]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.model, d)
        _, _, dones_slight, infos_slight = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert not dones_slight[0]
        assert infos_slight[0]["heading_penalty"] < -1e-4

        # Standing at goal within goal_tol at arbitrary yaw must NOT falsely yaw-fall or penalize heading
        d.qpos[0:2] = [goal_xy[0], goal_xy[1]]
        off_yaw = yaw + np.pi / 2.0
        d.qpos[3:7] = [np.cos(off_yaw / 2.0), 0.0, 0.0, np.sin(off_yaw / 2.0)]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.model, d)
        _, _, dones_at_goal, infos_at_goal = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert not dones_at_goal[0], "Standing at goal within goal_tol must not falsely yaw-fall"
        assert infos_at_goal[0]["heading_penalty"] == pytest.approx(0.0, abs=1e-5)

        # Large bearing error (> 1.0 rad) when commanding straight walk triggers bearing-relative yaw_fallen
        runner.reset()
        d = runner.datas[0]
        d.qpos[0:3] = [0.0, 0.0, 0.202]
        far_off_yaw = yaw + 1.2
        d.qpos[3:7] = [np.cos(far_off_yaw / 2.0), 0.0, 0.0, np.sin(far_off_yaw / 2.0)]
        d.qvel[:] = 0.0
        mujoco.mj_forward(runner.model, d)
        runner.commands[0] = [0.2, 0.0, 0.0]
        runner.update_nav_commands = lambda *a, **kw: None
        _, _, dones_far, infos_far = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert dones_far[0], "Large bearing error > 1.0 rad under straight command must terminate"
        assert infos_far[0]["heading_penalty"] < -1.0
    finally:
        runner.close()


def test_nav_planner_halts_forward_velocity_on_blocked_rays():
    """F04: Blocked front clearance (<= stop_dist) or all-blocked rays must clamp vx == 0.0."""
    planner = LidarWaypointPlanner(NavPlannerConfig())
    assert planner.cfg.stop_dist == pytest.approx(0.18)

    cmd_all_blocked = planner.compute_command(
        pos_xy=np.array([0.0, 0.0]),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    assert cmd_all_blocked[0] == 0.0
    assert abs(cmd_all_blocked[2]) > 0.0

    cmd_front_blocked = planner.compute_command(
        pos_xy=np.array([0.0, 0.0]),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0]),
        lidar_ranges=np.array([0.5, 0.5, 0.12, 0.5, 0.5], dtype=np.float32),
    )
    assert cmd_front_blocked[0] == 0.0


@pytest.mark.parametrize(
    "ranges,turn_sign",
    [
        ([2.0, 2.0, 2.0, 0.17, 2.0], -1),
        ([2.0, 0.17, 2.0, 2.0, 2.0], 1),
        ([0.8, 0.7, 0.17, 1.5, 1.8], 1),
        ([1.8, 1.5, 0.17, 0.7, 0.8], -1),
        ([2.0, 2.0, 0.17, 2.0, 2.0], 1),
        ([2.0, 0.1, 2.0, 0.17, 2.0], 1),
        ([2.0, 0.17, 2.0, 0.1, 2.0], -1),
        ([0.0, 0.0, 0.0, 0.0, 0.0], 1),
        ([0.4, 0.4, 0.4, 0.4, 0.4], 1),
    ],
)
@pytest.mark.parametrize("goal_xy", [(2.0, 0.0), (2.0, 1.0), (2.0, -1.0)])
def test_nav_planner_stop_clearance_escapes_without_deadlock(ranges, turn_sign, goal_xy):
    planner = LidarWaypointPlanner()
    cmd = planner.compute_command(
        np.zeros(2, dtype=np.float32),
        yaw=0.0,
        goal_xy=np.array(goal_xy, dtype=np.float32),
        lidar_ranges=np.array(ranges, dtype=np.float32),
    )
    np.testing.assert_array_equal(cmd[:2], np.zeros(2, dtype=np.float32))
    assert cmd.dtype == np.float32
    assert np.all(np.isfinite(cmd))
    assert 0.0 < turn_sign * float(cmd[2]) <= float(np.float32(planner.cfg.max_wz))


@pytest.mark.parametrize(
    "distance,should_stop",
    [
        (np.nextafter(np.float32(0.18), np.float32(-np.inf)), True),
        (np.float32(0.18), True),
        (np.nextafter(np.float32(0.18), np.float32(np.inf)), False),
    ],
)
def test_nav_planner_stop_clearance_boundary_has_escape_turn(distance, should_stop):
    # The planner normalizes LiDAR to float32 before comparing with its stop distance.
    planner = LidarWaypointPlanner(NavPlannerConfig(stop_dist=float(np.float32(0.18))))
    ranges = np.full(5, 2.0, dtype=np.float32)
    ranges[3] = distance
    cmd = planner.compute_command(np.zeros(2), 0.0, np.array([2.0, 0.0]), ranges)
    if should_stop:
        np.testing.assert_array_equal(cmd[:2], [0.0, 0.0])
        assert cmd[2] < 0.0
    else:
        assert cmd[0] > 0.0


@pytest.mark.parametrize("lidar_ranges", [None, np.array([0.1, 0.1], dtype=np.float32)])
def test_nav_planner_stop_clearance_without_full_lidar_uses_positive_escape(lidar_ranges):
    planner = LidarWaypointPlanner(NavPlannerConfig(max_range=0.1))
    cmd = planner.compute_command(np.zeros(2), 0.0, np.array([2.0, 0.0]), lidar_ranges)
    np.testing.assert_array_equal(cmd[:2], [0.0, 0.0])
    assert cmd[2] > 0.0


def test_curriculum_stage2_auto_engages_head_scan_and_detects_tall_pillars():
    """Stage 2 (16-pillar map) in curriculum mode must sweep brow ToF and detect 0.56m tall pillars."""
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        num_threads=1,
        stage=2,
        terrain_mode="curriculum",
        nav_goal_xy=(4.5, 0.0),
    )
    try:
        assert runner._nav_active() is True
        runner.reset()
        tof_readings = []
        actions = np.zeros((1, runner.action_dim), dtype=np.float32)
        for _ in range(35):
            runner.step(actions)
            tof_readings.append(runner.get_head_tof_range(0))
        assert min(tof_readings) < 1.99, f"Expected brow head_tof to detect Stage 2 pillars, min={min(tof_readings)}"
        assert np.all(np.isfinite(runner.commands[0, :3]))
    finally:
        runner.close()


def test_curriculum_stage3_nav_planner_uses_expected_safe_distance():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(stage=3, terrain_mode="curriculum", num_envs=1, num_threads=1)
    try:
        assert runner.nav_planner.cfg.safe_dist == pytest.approx(0.45)
        assert runner.nav_planner.cfg.robot_radius == pytest.approx(0.14)
    finally:
        runner.close()


def test_nav_planner_inflates_adjacent_ray_for_robot_footprint():
    planner = LidarWaypointPlanner(NavPlannerConfig(safe_dist=0.55, max_vx=0.25, max_wz=0.55, robot_radius=0.16))
    cmd = planner.compute_command(
        pos_xy=np.zeros(2, dtype=np.float32),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0], dtype=np.float32),
        lidar_ranges=np.array([2.0, 2.0, 2.0, 0.25, 2.0], dtype=np.float32),
    )
    assert cmd[2] < -0.15
    assert cmd[0] > 0.05


def test_stage3_scanner_and_planner_clear_pillars_without_deadlock():
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=3,
        terrain_mode="curriculum",
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
        num_envs=1,
        num_threads=1,
    )
    try:
        runner.reset()
        d = runner.datas[0]
        x, y, yaw = 0.0, 0.0, 0.0
        dt = runner.control_dt
        active_gids = [g for g in runner.obstacle_geom_ids if runner.model.geom_pos[g, 2] > 0.0]
        pillar_hit = False
        edge_fall = False
        for step in range(900):
            t = step * dt
            hy, hp = runner.head_scanners[0].desired_head_angles("SCAN_NAV", t)
            d.qpos[0], d.qpos[1], d.qpos[2] = x, y, 0.202
            d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            d.qpos[7], d.qpos[8] = hy, hp
            mujoco.mj_forward(runner.model, d)
            runner.episode_steps[0] = step
            runner.update_nav_commands([0])
            vx, _, wz = runner.commands[0]
            nx = x + float(vx) * 0.85 * float(np.cos(yaw)) * dt
            ny = y + float(vx) * 0.85 * float(np.sin(yaw)) * dt
            nyaw = float(np.arctan2(np.sin(yaw + float(wz) * 0.55 * dt), np.cos(yaw + float(wz) * 0.55 * dt)))
            if any(
                np.hypot(nx - runner.model.geom_pos[g, 0], ny - runner.model.geom_pos[g, 1])
                < runner.model.geom_size[g, 0] + 0.088
                for g in active_gids
            ):
                pillar_hit = True
                yaw = nyaw
            else:
                x, y, yaw = nx, ny, nyaw
            if runner.stair_min_x <= x <= runner.stair_max_x and abs(y) > (runner.stair_half_w + 0.04):
                edge_fall = True
                break
        assert x >= 1.80
        assert not pillar_hit
        assert not edge_fall
    finally:
        runner.close()


def test_stage3_curriculum_lookahead_recenters_but_flat_keeps_goal_bearing():
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    def command_at_position(terrain_mode):
        runner = ParallelSimRunner(
            stage=3,
            terrain_mode=terrain_mode,
            use_nav_planner=True,
            num_envs=1,
            num_threads=1,
            nav_goal_xy=(4.5, 0.0),
        )
        try:
            runner.reset()
            d = runner.datas[0]
            d.qpos[0:3] = [1.25, 0.45, 0.202]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[:] = 0.0
            mujoco.mj_forward(runner.model, d)
            runner.update_nav_commands([0], lidar_obs=np.array([2.0] * 5, dtype=np.float32))
            return runner.commands[0, :3].copy()
        finally:
            runner.close()

    curriculum_cmd = command_at_position("curriculum")
    assert -0.12 - 1e-6 <= curriculum_cmd[2] < 0.0
    assert curriculum_cmd[1] == pytest.approx(0.0)

    flat_cmd = command_at_position("flat")
    expected_bearing = np.arctan2(-0.45, 4.5 - 1.25)
    assert flat_cmd[2] == pytest.approx(np.clip(expected_bearing * 1.5, -0.55, 0.55))


def test_stage3_stair_edge_braking_depends_smoothly_on_outward_heading():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", randomize_pillars=False, nav_goal_xy=(4.5, 0.0),
        num_envs=1, num_threads=1,
    )
    try:
        base = np.array([0.2, 0.0, 0.0], dtype=np.float32)
        parallel = runner._stage3_lane_command(base, np.array([1.55, 0.38]), 0.0)
        outward = runner._stage3_lane_command(base, np.array([1.55, 0.44]), math.pi / 2)
        inward = runner._stage3_lane_command(base, np.array([1.55, 0.44]), -math.pi / 2)
        assert parallel[0] == pytest.approx(base[0])
        assert 0.0 < outward[0] < parallel[0]
        assert inward[0] == pytest.approx(base[0])
        assert abs(float(outward[0] - parallel[0])) < 0.20
    finally:
        runner.close()


def test_stage3_lane_command_is_rate_limited_near_obstacle_and_stair_approach():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", randomize_pillars=False, nav_goal_xy=(4.5, 0.0),
        num_envs=1, num_threads=1,
    )
    try:
        runner.last_stage3_commands[0] = 0.0
        runner.datas[0].qpos[:2] = [0.90, 0.35]
        runner.update_nav_commands([0], lidar_obs=np.array([0.30, 0.30, 0.30, 2.0, 2.0], dtype=np.float32))
        assert abs(float(runner.commands[0, 0])) <= 0.03 + 1e-6
        assert abs(float(runner.commands[0, 2])) <= 0.12 + 1e-6
    finally:
        runner.close()


