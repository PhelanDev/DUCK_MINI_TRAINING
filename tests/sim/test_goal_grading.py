"""Contracts linking stage bounds, goal holds, terminal bootstrap, and evaluation."""

import math

import mujoco
import numpy as np
import pytest

from sim.env.run_parallel_sim import ParallelSimRunner
from sim.env.terrain_curriculum import get_stage_config, stage_goal_xy


def place(runner, x, y=0.0, yaw=0.0, z=0.202):
    data = runner.datas[0]
    data.qpos[:3] = [x, y, z]
    data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    data.qvel[:] = 0
    mujoco.mj_forward(runner.model, data)


@pytest.mark.parametrize("fast", [False, True])
def test_interrupted_goal_holds_pay_nothing_until_completion(monkeypatch, fast):
    runner = ParallelSimRunner(num_envs=1, stage=3, terrain_mode="curriculum", max_episode_steps=200)
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        actions = np.zeros((1, 8), dtype=np.float32)
        cfg = get_stage_config(3)
        edge = cfg.goal_x - cfg.goal_half_x
        paid = []
        for i in range(151):
            place(runner, edge - 0.0002 if i in (49, 99) else edge + 0.0002)
            _, _, done, info = runner.step(actions, fast=fast)
            terms = info["reward_components"] if fast else info[0]["reward_components"]
            paid.append(terms["goal_hold_reward"])
            assert bool(done[0]) == (i == 149)
            assert terms["goal_reached_bonus"] == (100 if i == 149 else 0)
        np.testing.assert_array_equal(paid[:149], 0)
        assert paid[149] == pytest.approx(24 * runner.goal_hold_required_steps)
        assert paid[150] == 0
    finally:
        runner.close()


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize("fast", [False, True])
def test_goal_entry_holds_stop_for_one_second_and_bootstraps(monkeypatch, stage, fast):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage,
                               terrain_mode="curriculum", max_episode_steps=100)
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        place(runner, *stage_goal_xy(stage), yaw=1.55)
        actions = np.zeros((1, 8), dtype=np.float32)
        assert runner.ep_goal_task[0]
        assert runner.goal_hold_required_steps == 50
        for tick in range(1, 51):
            obs, rewards, dones, info = runner.step(actions, fast=fast)
            assert np.isfinite(rewards).all()
            assert bool(dones[0]) is (tick == 50)
            if tick < 50:
                assert runner.in_goal_zone[0]
                assert runner.goal_hold_steps[0] == tick
                np.testing.assert_array_equal(runner.commands[0], 0)
                np.testing.assert_array_equal(obs[0, 6:9], 0)
                np.testing.assert_array_equal(runner.last_stage3_commands[0], 0)
            terms = info["reward_components"] if fast else info[0]["reward_components"]
            assert terms["heading_penalty"] == 0
            assert terms["goal_hold_reward"] == pytest.approx(
                24 * runner.goal_hold_required_steps if tick == 50 else 0
            )
            assert terms["goal_reached_bonus"] == (100 if tick == 50 else 0)
            assert terms["miss_goal_penalty"] == 0
        if fast:
            assert info["goal_reached"].tolist() == [True]
            assert info["missed_goal"].tolist() == [False]
            assert info["time_outs"].tolist() == [True]
            assert info["terminal_reason_counts"]["goal"] == 1
            assert info["terminal_reason_counts"]["timeout"] == 0
            np.testing.assert_array_equal(info["terminal_obs"][0, 6:9], 0)
        else:
            assert info[0]["goal_reached"] and info[0]["time_outs"]
            assert not info[0]["timeout"] and not info[0]["fallen"]
            assert not info[0]["yaw_fallen"] and not info[0]["out_of_bounds"]
            assert info[0]["goal_hold_steps"] == 50
            np.testing.assert_array_equal(info[0]["terminal_obs"][6:9], 0)
        assert runner.completed_episode_outcomes[-1][2:] == (False, True)
        assert runner.get_success_rate() == 1
        assert not runner.in_goal_zone[0] and runner.goal_hold_steps[0] == 0
    finally:
        runner.close()


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize("fast", [False, True])
def test_goal_timeout_is_a_failure_without_bootstrap(monkeypatch, stage, fast):
    runner = ParallelSimRunner(num_envs=1, stage=stage, terrain_mode="curriculum",
                               max_episode_steps=1, num_threads=1)
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        _, _, dones, info = runner.step(np.zeros((1, 8)), fast=fast)
        assert dones[0]
        if fast:
            assert info["missed_goal"].tolist() == [True]
            assert info["goal_reached"].tolist() == [False]
            assert info["time_outs"].tolist() == [False]
            assert info["terminal_obs"].shape[0] == 0
            assert info["terminal_reason_counts"]["miss"] == 1
            terms = info["reward_components"]
        else:
            assert info[0]["missed_goal"] and info[0]["timeout"]
            assert not info[0]["time_outs"] and not info[0]["fallen"]
            terms = info[0]["reward_components"]
        assert terms["miss_goal_penalty"] == -15
        assert terms["goal_reached_bonus"] == 0
        assert runner.get_success_rate() == 0
    finally:
        runner.close()


@pytest.mark.parametrize("stage", range(4))
def test_leaving_pad_resets_hold_and_resumes_guidance_or_navigation(monkeypatch, stage):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode="curriculum")
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        cfg = get_stage_config(stage)
        base_vx = runner.ep_base_walk_vx[0]
        place(runner, cfg.goal_x)
        actions = np.zeros((1, 8))
        runner.step(actions)
        assert runner.in_goal_zone[0]
        place(runner, cfg.goal_x - cfg.goal_half_x - 0.02)
        obs, _, dones, _ = runner.step(actions)
        assert not dones[0] and not runner.in_goal_zone[0]
        assert runner.goal_hold_steps[0] == 0
        assert runner.commands[0, 0] > 0
        if stage < 2:
            assert runner.commands[0, 0] == base_vx
        np.testing.assert_array_equal(obs[0, 6:9], runner.commands[0])
        place(runner, cfg.goal_x)
        runner.step(actions)
        assert runner.goal_hold_steps[0] == 1
    finally:
        runner.close()


@pytest.mark.parametrize("stage,x,y,reason", [
    (0, -0.51, 0, "corridor"), (0, 2.61, 0, "corridor"), (0, 0, 0.51, "corridor"),
    (1, 0, 0.51, "corridor"), (1, 0.8, 0.495, "edge"), (1, 3.11, 0, "corridor"),
    (2, 0, 1.06, "corridor"), (2, -1.11, 0, "corridor"), (2, 4.21, 0, "corridor"),
    (3, 0.4, 0.96, "corridor"), (3, 2.0, 0.50, "edge"),
    (3, 4.1, 0.56, "corridor"), (3, 4.26, 0, "corridor"),
])
@pytest.mark.parametrize("fast", [False, True])
def test_curriculum_out_of_bounds_terminates(monkeypatch, stage, x, y, reason, fast):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode="curriculum")
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        place(runner, x, y)
        _, _, dones, info = runner.step(np.zeros((1, 8)), fast=fast)
        assert dones[0]
        if fast:
            assert info["terminal_reason_counts"][reason] == 1
            assert not info["time_outs"][0]
        else:
            assert info[0]["fallen"] and info[0]["out_of_bounds"]
            assert info[0][reason + "_fallen"]
            assert not info[0]["goal_reached"] and not info[0]["missed_goal"]
        assert runner.completed_episode_outcomes[-1][2:] == (True, False)
    finally:
        runner.close()


@pytest.mark.parametrize("stage", range(4))
def test_success_uses_goal_flag_and_supports_legacy_records(stage):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode="curriculum")
    try:
        cfg = get_stage_config(stage)
        assert runner.get_success_rate() == 0
        runner.completed_episode_outcomes.extend([
            (0.0, cfg.goal_x, False, True),
            (0.0, cfg.goal_x + 0.3, False, False),
            (0.0, cfg.goal_x, True, True),
            (0.0, cfg.goal_x, False),
            (0.0, cfg.goal_x - cfg.goal_half_x - 0.01, False),
        ])
        assert runner.get_success_rate(min_dist=1.5) == pytest.approx(2 / 5)
        if stage == 3:
            runner.completed_episode_outcomes.append((1.4, cfg.goal_x, False, True))
            assert runner.get_success_rate() == pytest.approx(2 / 5)
    finally:
        runner.close()


@pytest.mark.parametrize("decimation", [5, 10, 20])
def test_hold_duration_scales_with_control_dt(decimation):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, decimation=decimation)
    try:
        assert runner.goal_hold_required_steps * runner.control_dt == pytest.approx(1)
    finally:
        runner.close()


def test_stage_changes_resolve_default_goal_and_clear_goal_buffers():
    for custom_goal in (None, (4.5, 0.1)):
        runner = ParallelSimRunner(num_envs=2, num_threads=1, terrain_mode="curriculum", nav_goal_xy=custom_goal)
        try:
            runner.in_goal_zone[:] = True
            runner.goal_hold_steps[:] = 10
            runner.goal_hold_reward_progress[:] = 10.0
            runner.set_stage(2)
            assert runner.nav_goal_xy == (custom_goal or stage_goal_xy(2))
            np.testing.assert_array_equal(runner.in_goal_zone, False)
            np.testing.assert_array_equal(runner.goal_hold_steps, 0)
            np.testing.assert_array_equal(runner.goal_hold_reward_progress, 0)
            np.testing.assert_array_equal(runner.ep_goal_task, False)
            np.testing.assert_array_equal(runner.ep_base_walk_vx, 0)
            runner.reset()
            assert runner.ep_goal_task.all()
        finally:
            runner.close()


def test_falling_on_final_goal_hold_tick_cannot_pass(monkeypatch):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, terrain_mode="curriculum")
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *a: None)
        runner.goal_hold_steps[0] = runner.goal_hold_required_steps - 1
        runner.in_goal_zone[0] = True
        place(runner, 2.0, z=0.05)
        _, _, dones, info = runner.step(np.zeros((1, 8)))
        assert dones[0] and info[0]["fallen"]
        assert not info[0]["goal_reached"] and not info[0]["time_outs"]
        assert info[0]["reward_components"]["goal_reached_bonus"] == 0
    finally:
        runner.close()


def test_goal_task_excludes_stationary_turn_posture_and_retention_episodes():
    for kwargs in ({"stand_still": True}, {"zero_cmd_prob": 1.0}, {"turn_in_place_prob": 1.0},
                   {"stage": 3, "stage3_flat_retention_prob": 1.0}, {"terrain_mode": "flat"}):
        options = dict(num_envs=1, num_threads=1, terrain_mode="curriculum")
        options.update(kwargs)
        runner = ParallelSimRunner(**options)
        try:
            assert not runner.ep_goal_task[0]
        finally:
            runner.close()
    runner = ParallelSimRunner(num_envs=1, terrain_mode="curriculum", num_threads=1)
    try:
        runner.set_cmd_modes(1)
        runner.reset_env(0)
        assert not runner.ep_goal_task[0]
    finally:
        runner.close()


def test_retention_stops_before_east_wall_and_stays_exempt(monkeypatch):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
                               stage3_flat_retention_prob=1.0)
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        runner.commands[0] = [0.22, 0, 0]
        runner.ep_guided_straight[0] = True
        place(runner, 5.20)
        obs, _, dones, info = runner.step(np.zeros((1, 8)))
        assert not dones[0] and not info[0]["out_of_bounds"]
        assert not runner.ep_goal_task[0] and not runner.ep_guided_straight[0]
        np.testing.assert_array_equal(runner.commands[0], 0)
        np.testing.assert_array_equal(obs[0, 6:9], 0)
        runner.step(np.zeros((1, 8)))
        np.testing.assert_array_equal(runner.commands[0], 0)
    finally:
        runner.close()


@pytest.mark.parametrize("stage", range(4))
def test_deterministic_evaluation_preserves_goal_stop_and_grades_completion(monkeypatch, stage):
    from tools.train.train_ppo import ActorCritic, RunningMeanStd, evaluate_deterministic_rollout

    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode="curriculum")
    try:
        reset = runner.reset

        def reset_at_goal():
            reset()
            place(runner, *stage_goal_xy(stage))
            return runner.get_observations()

        monkeypatch.setattr(runner, "reset", reset_at_goal)
        monkeypatch.setattr(runner, "_step_subrange", lambda *args: None)
        step = runner.step_arrays
        stopped_ticks = []

        def checked_step(actions):
            if runner.in_goal_zone[0]:
                np.testing.assert_array_equal(runner.commands[0], 0)
                stopped_ticks.append(True)
            return step(actions)

        monkeypatch.setattr(runner, "step_arrays", checked_step)
        model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=8)
        _, _, details = evaluate_deterministic_rollout(
            model, RunningMeanStd(37), runner.model_path, stage, eval_runner=runner,
            num_episodes=1, commands=[0.22], max_steps=80, return_details=True,
        )
        assert len(stopped_ticks) == 49
        assert details["det_success_rate"] == 1
        assert details["det_survival_rate"] == 1
    finally:
        runner.close()
