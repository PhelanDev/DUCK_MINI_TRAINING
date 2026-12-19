"""Regression contracts for curriculum Stage 2 (map2_slalom_16) fixes."""

import math
from types import SimpleNamespace
from unittest.mock import Mock

import mujoco
import numpy as np
import pytest

from sim.behaviors.active_head_scanner import ActiveHeadScanner, rangefinder_world_hit_kwargs
from sim.behaviors.nav_planner import (
    LidarWaypointPlanner,
    NavPlannerConfig,
    curriculum_lookahead,
    slew_limit_stage3_command,
)
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.env.terrain_curriculum import get_stage_config, stage_max_episode_steps
from tools.train import train_ppo as ppo


@pytest.mark.parametrize("distance", [0.16, 0.35, 0.55, 0.70, 0.85, 1.50])
def test_planner_unthrottled_cruise_keeps_full_speed_on_lookahead_distances(distance):
    planner = LidarWaypointPlanner(NavPlannerConfig.curriculum())
    clear = np.full(5, 2.0, dtype=np.float32)

    default_cmd = planner.compute_command(np.zeros(2), 0.0, np.array([distance, 0.0]), clear)
    cruise_cmd = planner.compute_command(
        np.zeros(2), 0.0, np.array([distance, 0.0]), clear, throttle_near_goal=False,
    )
    assert default_cmd[0] == pytest.approx(0.25 * min(1.0, max(0.55, distance)))
    assert cruise_cmd[0] == pytest.approx(0.25)

    # Beyond stop_dist + transition (0.23m), tight clearance with an open side stays > 0.05 m/s.
    tight_cmd = planner.compute_command(
        np.zeros(2), 0.0, np.array([distance, 0.0]),
        np.array([0.24, 0.24, 0.24, 0.24, 2.0], dtype=np.float32),
        continuous_steering=True,
        throttle_near_goal=False,
    )
    assert tight_cmd[0] > 0.05

    # Stop distance, all-blocked scans, and goal arrival still force vx == 0.0.
    assert planner.compute_command(
        np.zeros(2), 0.0, np.array([distance, 0.0]),
        np.array([2.0, 2.0, 0.18, 2.0, 2.0], dtype=np.float32),
        continuous_steering=True, throttle_near_goal=False,
    )[0] == 0.0
    assert planner.compute_command(
        np.zeros(2), 0.0, np.array([distance, 0.0]),
        np.full(5, 0.30, dtype=np.float32),
        continuous_steering=True, throttle_near_goal=False,
    )[0] == 0.0
    np.testing.assert_array_equal(
        planner.compute_command(
            np.zeros(2), 0.0, np.array([0.14, 0.0]), clear,
            continuous_steering=True, throttle_near_goal=False,
        ),
        0.0,
    )


def test_stage2_unthrottled_clearance_scale_stays_above_walk_threshold():
    planner = LidarWaypointPlanner(NavPlannerConfig.curriculum())
    # Near goal entry (0.55m lookahead), clearance=0.185m (> stop_dist=0.18m) with open side.
    scan = np.array([0.185, 0.185, 0.185, 0.185, 2.0], dtype=np.float32)
    throttled = planner.compute_command(
        np.array([3.05, 0.0]), 0.0, np.array([3.60, 0.0]), scan,
        continuous_steering=False, throttle_near_goal=True,
    )
    unthrottled = planner.compute_command(
        np.array([3.05, 0.0]), 0.0, np.array([3.60, 0.0]), scan,
        continuous_steering=False, throttle_near_goal=False,
    )
    assert throttled[0] <= 0.05
    assert unthrottled[0] > 0.05


def test_stage2_runner_uses_site_tof_world_hit_projection():
    diagonal = math.sqrt(0.5)
    data = SimpleNamespace(
        qpos=np.array([1.2, -0.3, 0.2, 1.0, 0.0, 0.0, 0.0]),
        sensordata=np.zeros(29),
        site_xpos=np.array([[1.25, -0.2885, 0.3]]),
        site_xmat=np.array([[diagonal, 0.0, diagonal, diagonal, 0.0, -diagonal, 0.0, 1.0, 0.0]]),
    )
    data.sensordata[[12, 13, 28]] = [0.1, 0.25, 0.6]
    scanner = ActiveHeadScanner()
    runner = SimpleNamespace(
        model=None, cfg=SimpleNamespace(LIDAR_MAX_RANGE=2.0), datas=[data],
        terrain_mode="curriculum", curriculum_stage=2, head_tof_site_id=0,
        head_tof_sensor_adr=28, episode_steps=[10], control_dt=0.02,
        head_scanners=[scanner],
    )
    expected = rangefinder_world_hit_kwargs(0.6, 2.0, data.site_xpos[0], data.site_xmat[0], 0.1)["hit_world_xy"]
    assert ParallelSimRunner.get_head_tof_range(runner, 0) == 0.6
    np.testing.assert_allclose(scanner._world_hits[2], expected, atol=1e-6)


def test_stage2_runner_smooth_nav_skips_lane_guidance_and_single_slews_on_reset(monkeypatch):
    runner = ParallelSimRunner(
        stage=2, terrain_mode="curriculum", num_envs=1, num_threads=1,
        max_episode_steps=stage_max_episode_steps(2),
    )
    try:
        assert stage_max_episode_steps(2) == 1500
        assert runner.max_episode_steps == 1500
        runner.reset()
        # Tick 0 after reset() must only apply one slew step (not double-slew).
        assert runner.commands[0, 0] == pytest.approx(1.49 * runner.control_dt, abs=1e-6)

        monkeypatch.setattr(
            runner,
            "_stage3_lane_command",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Stage 2 must not apply Stage 3 lane guidance")),
        )
        planner = Mock(cfg=NavPlannerConfig.curriculum())
        raw_cmd = np.array([0.25, 0.0, 0.20], dtype=np.float32)
        planner.compute_command_from_quat.return_value = raw_cmd.copy()
        runner.nav_planner = planner
        runner.last_stage3_commands[0] = 0.0
        runner.stage3_escape_yaw[0] = 0.35
        runner.datas[0].qpos[:2] = [2.75, 0.25]
        runner.datas[0].qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        runner.update_nav_commands([0], lidar_obs=np.full(5, 2.0, dtype=np.float32))

        kwargs = planner.compute_command_from_quat.call_args.kwargs
        expected_goal = np.array([2.75 + curriculum_lookahead(0.25), 0.0], dtype=np.float32)
        assert kwargs["continuous_steering"] is True
        assert kwargs["escape_hint"] == pytest.approx(0.35)
        assert kwargs["throttle_near_goal"] is False
        np.testing.assert_array_equal(kwargs["goal_xy"], expected_goal)
        expected = slew_limit_stage3_command(raw_cmd, np.zeros(3, dtype=np.float32), runner.control_dt)
        np.testing.assert_allclose(runner.commands[0, :3], expected, atol=1e-7)
        np.testing.assert_allclose(runner.last_stage3_commands[0], expected, atol=1e-7)

        # set_stage clears stale slew command history when switching stages.
        runner.last_stage3_commands[0] = [0.2, 0.0, 0.4]
        runner.set_stage(3)
        np.testing.assert_array_equal(runner.last_stage3_commands[0], 0.0)
    finally:
        runner.close()


def test_stage2_kinematic_slalom_completes_fixed_course_at_realistic_speed():
    runner = ParallelSimRunner(
        stage=2, terrain_mode="curriculum", randomize_pillars=False, num_envs=1, num_threads=1,
    )
    try:
        runner.reset()
        d = runner.datas[0]
        x, y, yaw = 0.0, 0.0, 0.0
        dt = runner.control_dt
        cfg = get_stage_config(2)
        active_gids = [g for g in runner.obstacle_geom_ids if runner.model.geom_pos[g, 2] > 0.0]
        g_hold = 0
        oob = False
        vx_gain = 0.72
        for step in range(cfg.max_episode_steps):
            t = step * dt
            hy, hp = runner.head_scanners[0].desired_head_angles("SCAN_NAV", t)
            d.qpos[0], d.qpos[1], d.qpos[2] = x, y, 0.202
            d.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
            d.qpos[7], d.qpos[8] = hy, hp
            mujoco.mj_forward(runner.model, d)
            runner.episode_steps[0] = step
            runner.update_nav_commands([0])
            vx, _, wz = runner.commands[0]
            nx = x + float(vx) * vx_gain * math.cos(yaw) * dt
            ny = y + float(vx) * vx_gain * math.sin(yaw) * dt
            nyaw = float(math.atan2(math.sin(yaw + float(wz) * 0.55 * dt), math.cos(yaw + float(wz) * 0.55 * dt)))
            if any(
                math.hypot(nx - runner.model.geom_pos[g, 0], ny - runner.model.geom_pos[g, 1])
                < runner.model.geom_size[g, 0] + 0.088
                for g in active_gids
            ):
                yaw = nyaw
            else:
                x, y, yaw = nx, ny, nyaw
            if abs(y) > cfg.corridor_half_y or x < cfg.track_min_x or x > cfg.track_max_x:
                oob = True
                break
            if abs(x - cfg.goal_x) <= cfg.goal_half_x and abs(y - cfg.goal_y) <= cfg.goal_half_y:
                g_hold += 1
                if g_hold >= 50:
                    break
            else:
                g_hold = 0
        assert not oob
        assert g_hold >= 50, f"Failed to complete Stage 2 goal hold within {cfg.max_episode_steps} steps (final x={x:.2f}, y={y:.2f})"
    finally:
        runner.close()


def test_stage2_training_refresh_preserves_late_starting_traversal(monkeypatch, tmp_path):
    resets, goals = [], []
    original = ppo.ParallelSimRunner

    class Runner(original):
        def __init__(self, *args, **kwargs):
            self.ticks = self.age = 0
            self.recording = False
            super().__init__(*args, **kwargs)
            self.recording = True

        def reset(self, *args, **kwargs):
            if self.recording:
                resets.append(self.ticks)
            self.age = 0
            return super().reset(*args, **kwargs)

        def step_arrays(self, actions):
            self.ticks += 1
            self.age += 1
            first_fall = self.ticks == 300
            goal = self.age == 1300
            if goal:
                goals.append(self.ticks)
            done = first_fall or goal
            if done:
                self.age = 0
            obs = self.get_observations()
            terminal = self.get_privileged_obs(raw_obs=obs, env_indices=[0])
            return obs, np.zeros(1, np.float32), np.array([done]), dict(
                tracking_lin_vel=0.4, time_outs=np.array([goal]),
                terminal_critic_obs=terminal if goal else terminal[:0],
            )

    monkeypatch.setattr(ppo, "ParallelSimRunner", Runner)
    monkeypatch.setattr(ppo, "evaluate_deterministic_rollout", lambda **kw: (1.8, 2.0))
    result = ppo.train_ppo(
        num_envs=1, rollout_steps=256, max_iterations=7, num_epochs=0,
        start_stage=2, pillar_refresh_interval=5, randomize_pillars=True,
        save_path=tmp_path / "stage2_refresh.pt", symmetry_coef=0,
        device="cpu", verbose=False,
    )
    assert result["success"]
    assert resets == [0]
    assert goals == [1600]


def test_stage2_protocol_v17_migration_and_rejection():
    current = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=2)
    assert current["version"] == 17
    assert current["max_steps"] == 1500

    old_v13 = {**current, "version": 13, "max_steps": 1200}
    previous = dict(stage=2, protocol=old_v13, det_distance_x=3.2, det_reward=10.0)
    candidate = dict(stage=2, protocol=current, det_distance_x=3.4, det_reward=5.0)
    assert ppo.select_deterministic_candidate(candidate, previous) == (True, "upgraded_curriculum_selection_protocol")
    assert ppo.select_deterministic_candidate(previous, candidate) == (False, "incompatible_evaluation_protocol")

    bad_horizon = dict(stage=2, protocol={**current, "version": 13, "max_steps": 900}, det_distance_x=3.2, det_reward=10.0)
    assert ppo.select_deterministic_candidate(candidate, bad_horizon) == (False, "incompatible_evaluation_protocol")
