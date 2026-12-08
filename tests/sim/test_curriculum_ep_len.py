"""Tests for completed episode length tracking in ParallelSimRunner and curriculum advancement."""

from collections import deque
from pathlib import Path
import sys
import numpy as np
import pytest
import mujoco

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sim.env.run_parallel_sim import ParallelSimRunner
from sim.env.terrain_curriculum import next_stage


@pytest.mark.parametrize("prob", [-0.01, 1.01, float("nan"), float("inf")])
def test_stage3_flat_retention_rejects_invalid_probability(prob):
    with pytest.raises(ValueError, match="stage3_flat_retention_prob"):
        ParallelSimRunner(num_envs=1, stage3_flat_retention_prob=prob)


def test_stage3_flat_retention_spawns_both_buckets_and_skips_nav(monkeypatch):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, terrain_mode="curriculum", stage=3,
                               stage3_mixed_spawn=True, stage3_flat_retention_prob=1.0)
    try:
        monkeypatch.setattr(runner, "update_nav_commands", lambda *a, **k: pytest.fail("retention ran navigation"))
        runner.rng = np.random.default_rng(0)
        buckets = set()
        for _ in range(30):
            runner.reset_env(0)
            assert runner.ep_flat_retention.dtype == np.bool_
            assert runner.ep_flat_retention[0] and not runner.ep_promo_eligible[0]
            np.testing.assert_allclose(runner.datas[0].qpos[:2], [4.10, 0.0], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(runner.datas[0].qpos[3:7], [1, 0, 0, 0])
            assert runner.episode_start_x[0] == pytest.approx(4.10)
            if runner.ep_guided_straight[0]:
                buckets.add("walk")
                assert 0.18 <= runner.commands[0, 0] <= 0.25
                np.testing.assert_array_equal(runner.commands[0, 1:], 0.0)
            else:
                buckets.add("stand")
                np.testing.assert_array_equal(runner.commands[0], 0.0)
        assert buckets == {"walk", "stand"}
        runner.stage3_flat_retention_prob = 0.0
        monkeypatch.setattr(runner, "update_nav_commands", lambda *a, **k: None)
        runner.reset_env(0)
        assert not runner.ep_flat_retention[0] and runner.ep_promo_eligible[0]
    finally:
        runner.close()


@pytest.mark.parametrize("stage,terrain,stand", [(2, "curriculum", False), (3, "stairs", False),
                                                (3, "curriculum", True)])
def test_flat_retention_only_applies_to_stage3_walking_curriculum(stage, terrain, stand):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode=terrain,
                               stand_still=stand, stage3_flat_retention_prob=1.0)
    try:
        assert not runner.ep_flat_retention[0]
        assert runner.ep_promo_eligible[0]
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [False, True])
def test_mixed_retention_step_masks_scanning_guidance_rewards_and_promotion(monkeypatch, fast):
    from unittest.mock import Mock
    import sim.env.run_parallel_sim as sim

    runner = ParallelSimRunner(num_envs=3, num_threads=1, terrain_mode="curriculum", stage=3,
                               max_episode_steps=1, stage3_flat_retention_prob=0.0)
    try:
        runner.ep_flat_retention[:] = [False, True, True]
        runner.ep_promo_eligible[:] = [True, False, False]
        runner.ep_guided_straight[:] = [False, False, True]
        runner.commands[:] = [[0.20, 0, 0.1], [0, 0, 0], [0.20, 0, 0]]
        nav, guidance = Mock(), Mock()
        monkeypatch.setattr(runner, "update_nav_commands", nav)
        monkeypatch.setattr(runner, "update_straight_guidance_commands", guidance)
        targets_seen = []
        monkeypatch.setattr(runner, "_step_subrange", lambda indices, targets: targets_seen.append(targets.copy()))
        for scanner in runner.head_scanners:
            monkeypatch.setattr(scanner, "desired_head_angles", lambda *a: (0.10, 0.08))
        kwargs_seen = []
        original_rewards = sim.compute_rewards

        def reward_spy(**kwargs):
            kwargs_seen.append(kwargs)
            return original_rewards(**kwargs)

        monkeypatch.setattr(sim, "compute_rewards", reward_spy)
        monkeypatch.setattr(runner, "reset_env", lambda i: runner._extract_obs(i))
        _, _, dones, infos = runner.step(np.zeros((3, runner.action_dim), dtype=np.float32), fast=fast)
        assert dones.all()
        nav.assert_called_once_with(env_indices=[0])
        guidance.assert_called_once_with([2])
        np.testing.assert_array_equal(kwargs_seen[0]["head_scan_active"], [True, False, False])
        np.testing.assert_array_equal(kwargs_seen[0]["curriculum_stairs_active"], [True, False, False])
        assert kwargs_seen[0]["foot_pitch"].shape == (3, 2)
        np.testing.assert_allclose(targets_seen[0][1:, :2], runner.cfg.nominal_qpos[:2][None, :] + np.zeros((2, 2)))
        assert not np.array_equal(targets_seen[0][0, :2], targets_seen[0][1, :2])
        assert len(runner.completed_ep_lens) == 1
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("reason", ["edge", "corridor", "yaw"])
def test_retention_termination_uses_flat_limits(monkeypatch, fast, reason):
    import math

    runner = ParallelSimRunner(num_envs=1, num_threads=1, terrain_mode="curriculum", stage=3,
                               stage3_flat_retention_prob=1.0, max_episode_steps=100)
    try:
        d = runner.datas[0]
        x, y, yaw = {"edge": (2.0, 0.60, 0.0), "corridor": (0.5, 1.60, 0.0), "yaw": (4.10, 0.0, 1.1)}[reason]
        d.qpos[:2] = [x, y]
        d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(runner.model, d)
        runner.ep_guided_straight[:] = True
        runner.commands[:] = [0.20, 0, 0]
        monkeypatch.setattr(runner, "_step_subrange", lambda indices, targets: None)
        _, _, dones, info = runner.step(np.zeros((1, runner.action_dim), dtype=np.float32), fast=fast)
        assert bool(dones[0]) is (reason == "yaw")
        if fast:
            assert info["terminal_reason_counts"][reason] == int(reason == "yaw")
        else:
            assert info[0][reason + "_fallen"] is (reason == "yaw")
    finally:
        runner.close()


def test_retention_straight_guidance_updates_while_nav_is_active():
    from sim.env.run_parallel_sim import compute_straight_path_wz

    runner = ParallelSimRunner(num_envs=2, num_threads=1, terrain_mode="curriculum", stage=3,
                               stage3_flat_retention_prob=1.0)
    try:
        assert runner._nav_active()
        runner.ep_flat_retention[:] = [True, False]
        runner.ep_guided_straight[:] = True
        runner.commands[:] = [0.20, 0, 0]
        for data in runner.datas:
            data.qpos[1] = 0.10
        runner.update_straight_guidance_commands([0, 1])
        assert runner.commands[0, 2] == np.float32(compute_straight_path_wz(0.0, 0.10))
        np.testing.assert_array_equal(runner.commands[1], [np.float32(0.20), 0, 0])
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [False, True])
def test_stance_heel_metric_counts_feet_active_walks_and_retention_history(monkeypatch, fast):
    import math

    runner = ParallelSimRunner(num_envs=4, num_threads=1, terrain_mode="curriculum", stage=3,
                               max_episode_steps=2)
    try:
        runner.ep_promo_eligible[:] = [True, False, False, True]
        runner.ep_flat_retention[:] = [False, True, False, False]
        runner.commands[:] = [[0.20, 0, 0], [0.20, 0, 0], [0.20, 0, 0], [0, 0, 0]]
        monkeypatch.setattr(runner, "_step_subrange", lambda indices, targets: None)
        monkeypatch.setattr(runner, "update_nav_commands", lambda *a, **k: None)
        threshold = np.float32(-math.radians(5.0))
        pitches = np.array([[threshold, np.nextafter(threshold, np.float32(-np.inf))],
                            [-0.20, 0.0], [-0.20, -0.20], [-0.20, -0.20]], dtype=np.float32)
        forces = np.zeros((4, 2, 3), dtype=np.float32)
        forces[..., 2] = [[2.0, -2.0], [2.0, 1.0], [2.0, 2.0], [2.0, 2.0]]
        monkeypatch.setattr(runner, "_extract_foot_pitches", lambda: pitches.copy())
        monkeypatch.setattr(runner, "_extract_foot_dynamics", lambda: (
            np.zeros((4, 2), dtype=np.float32), np.zeros((4, 2, 2), dtype=np.float32), forces.copy(),
        ))
        actions = np.zeros((4, runner.action_dim), dtype=np.float32)
        _, _, dones, _ = runner.step(actions, fast=fast)
        assert not dones.any()
        np.testing.assert_array_equal(runner.ep_stance_samples, [2, 1, 2, 0])
        np.testing.assert_array_equal(runner.ep_stance_heel_steps, [1, 1, 2, 0])
        _, _, dones, _ = runner.step(actions, fast=fast)
        assert dones.all()
        assert list(runner.completed_heel_rates) == [0.5, 1.0]
        np.testing.assert_array_equal(runner.ep_stance_samples, 0)
        np.testing.assert_array_equal(runner.ep_stance_heel_steps, 0)
    finally:
        runner.close()


def test_completed_ep_lens_records_on_done():
    """Verify that when an environment terminates (timeout or fall),
    completed_ep_lens records the step count and infos[i]['episode_length'] is set."""
    runner = ParallelSimRunner(num_envs=2, max_episode_steps=5, num_threads=1)
    assert hasattr(runner, "completed_ep_lens")
    assert isinstance(runner.completed_ep_lens, deque)
    assert len(runner.completed_ep_lens) == 0

    # Step for up to 10 steps with zero actions until timeout/fall occurs
    zero_actions = np.zeros((2, runner.action_dim), dtype=np.float32)
    done_occurred = False
    for step_idx in range(10):
        _, _, dones, infos = runner.step(zero_actions)
        if np.any(dones):
            done_occurred = True
            for i in np.where(dones)[0]:
                assert "episode_length" in infos[i]
                assert infos[i]["episode_length"] >= 1
            break

    assert done_occurred
    assert len(runner.completed_ep_lens) > 0
    assert all(isinstance(l, int) for l in runner.completed_ep_lens)


def test_get_mean_episode_length_fallback_and_history():
    """Verify that get_mean_episode_length falls back to episode_steps.mean()
    when no episodes have completed, and uses completed_ep_lens average once populated."""
    runner = ParallelSimRunner(num_envs=4, max_episode_steps=100, num_threads=1)

    # Initially no completed episodes, fallback to episode_steps.mean()
    assert len(runner.completed_ep_lens) == 0
    runner.episode_steps[:] = np.array([10, 20, 30, 40], dtype=np.int32)
    assert pytest.approx(runner.get_mean_episode_length()) == 25.0

    # Manually append to completed_ep_lens
    runner.completed_ep_lens.extend([100, 200, 300])
    # Now runner.get_mean_episode_length() should return 200.0 regardless of runner.episode_steps
    assert pytest.approx(runner.get_mean_episode_length()) == 200.0


def test_curriculum_advancement_with_completed_ep_lens():
    """Simulate rollout iterations where envs complete 500 steps and reset to 0.
    Verify that get_mean_episode_length maintains >= 400 across iterations,
    allowing next_stage to accumulate hold_iters and advance stage."""
    runner = ParallelSimRunner(num_envs=4, max_episode_steps=500, num_threads=1)

    # Simulate envs completing 500 steps
    for _ in range(4):
        runner.completed_ep_lens.append(500)

    # After reset, episode_steps are reset to 0
    runner.episode_steps[:] = 0

    # episode_steps.mean() would be 0, but get_mean_episode_length() is 500.0
    assert float(runner.episode_steps.mean()) == 0.0
    assert runner.get_mean_episode_length() == 500.0

    stage = 0
    hold = 0
    hold_iters = 5
    # Over 5 iterations, runner steps from 0 to 10, mean_ep_len from completed window remains >= 400
    for it in range(hold_iters):
        mean_ep_len = runner.get_mean_episode_length()
        assert mean_ep_len >= 400.0
        rew_lin_vel_ratio = 0.85
        stage, hold = next_stage(
            stage=stage,
            ep_len_mean=mean_ep_len,
            rew_lin_vel_ratio=rew_lin_vel_ratio,
            hold_count=hold,
            hold_iters=hold_iters,
            mean_distance_x=1.8,
        )

    # After hold_iters consecutive iterations meeting the condition, stage must advance to 1
    assert stage == 1
    assert hold == 0


def test_episode_promotion_eligibility_is_boolean_and_reset_per_environment():
    runner = ParallelSimRunner(num_envs=2, terrain_mode="curriculum", num_threads=1)
    try:
        assert runner.max_episode_steps == 500
        assert runner.ep_promo_eligible.dtype == np.bool_
        np.testing.assert_array_equal(runner.ep_promo_eligible, [True, True])
        runner.set_command_bucket_probs(1.0, 0.0)
        runner.reset_env(1)
        np.testing.assert_array_equal(runner.ep_promo_eligible, [True, False])
        runner.set_command_bucket_probs(0.0, 1.0)
        runner.reset_env(0)
        np.testing.assert_array_equal(runner.ep_promo_eligible, [False, False])
        runner.set_command_bucket_probs(0.0, 0.0)
        runner.reset_env(1)
        np.testing.assert_array_equal(runner.ep_promo_eligible, [False, True])
        runner.set_stand_still(True)
        runner.set_command_bucket_probs(1.0, 0.0)
        runner.reset_env(0)
        np.testing.assert_array_equal(runner.ep_promo_eligible, [True, True])
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [False, True])
def test_promotion_histories_only_include_eligible_completed_episodes(monkeypatch, fast):
    runner = ParallelSimRunner(num_envs=3, terrain_mode="curriculum", max_episode_steps=7, num_threads=1)
    try:
        runner.set_command_bucket_probs(1.0, 0.0)
        runner.reset_env(1)
        runner.set_command_bucket_probs(0.0, 1.0)
        runner.reset_env(2)
        runner.set_command_bucket_probs(0.0, 0.0)
        monkeypatch.setattr(runner, "_step_subrange", lambda indices, targets: None)
        runner.episode_steps[:] = [2, 4, 6]
        runner.ep_swing_clr_sum[:] = [0.04, 0.20, 0.30]
        runner.ep_swing_clr_count[:] = 2
        for i, d in enumerate(runner.datas):
            d.qpos[:3] = [0.4 + 0.1 * i, 0.02 + 0.01 * i, 0.05]
            mujoco.mj_forward(runner.model, d)
        _, _, dones, infos = runner.step(np.zeros((3, runner.action_dim), dtype=np.float32), fast=fast)
        assert dones.all()
        assert list(runner.completed_ep_lens) == [3]
        assert list(runner.completed_distances_x) == pytest.approx([0.4])
        assert list(runner.completed_distances_y) == pytest.approx([0.02])
        assert list(runner.completed_swing_clearances) == pytest.approx([0.02])
        np.testing.assert_array_equal(runner.episode_steps, 0)
        np.testing.assert_array_equal(runner.ep_promo_eligible, True)
        if not fast:
            assert [info["episode_length"] for info in infos] == [3, 5, 7]
            assert all("terminal_obs" in info and "terminal_critic_obs" in info for info in infos)
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("case", ["stand_still", "explicit_nav_zero", "explicit_nav_turn", "auto_nav_zero", "auto_nav_turn"])
def test_standing_and_all_navigation_episodes_remain_promotion_eligible(monkeypatch, fast, case):
    def pivot_command(self, env_indices=None, lidar_obs=None):
        indices = list(range(self.num_envs) if env_indices is None else env_indices)
        self.commands[indices] = [0.0, 0.0, 0.3]

    monkeypatch.setattr(ParallelSimRunner, "update_nav_commands", pivot_command)
    runner = ParallelSimRunner(
        num_envs=2, terrain_mode="curriculum", stage=2 if case.startswith("auto_nav") else 0,
        stand_still=case == "stand_still", use_nav_planner=case.startswith("explicit_nav"),
        zero_cmd_prob=0.0 if case.endswith("turn") else 1.0,
        turn_in_place_prob=1.0 if case.endswith("turn") else 0.0,
        max_episode_steps=1, num_threads=1,
    )
    try:
        np.testing.assert_array_equal(runner.ep_promo_eligible, True)
        if "nav" in case:
            assert np.all(runner.commands[:, 0] == 0.0) and np.all(runner.commands[:, 2] > 0.05)
        monkeypatch.setattr(runner, "_step_subrange", lambda indices, targets: None)
        _, _, dones, _ = runner.step(np.zeros((2, runner.action_dim), dtype=np.float32), fast=fast)
        assert dones.all()
        for history in (
            runner.completed_ep_lens, runner.completed_distances_x,
            runner.completed_distances_y, runner.completed_swing_clearances,
        ):
            assert len(history) == 2
        np.testing.assert_array_equal(runner.ep_promo_eligible, True)
    finally:
        runner.close()


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("reason", ["z", "tilt", "yaw", "edge", "corridor", "diverged", "z_tilt_yaw"])
def test_fast_terminal_reason_counts_mask_dones_and_separate_timeouts(monkeypatch, recovery, reason):
    mode = "stairs" if reason == "edge" else "hurdles" if reason == "corridor" else "flat"
    runner = ParallelSimRunner(
        num_envs=3, terrain_mode=mode, stage=1 if reason == "edge" else 0,
        max_episode_steps=5, enable_auto_recovery=recovery, num_threads=1,
    )
    try:
        runner.commands[:] = [0.2, 0.0, 0.0]
        runner.episode_steps[:] = [1 if recovery else 4, 4, 1]
        d = runner.datas[0]
        if "z" in reason.split("_"):
            d.qpos[2] = 0.05
        roll = 1.5 if "tilt" in reason else 0.0
        yaw = 1.5 if "yaw" in reason else 0.0
        d.qpos[3:7] = [
            np.cos(roll / 2) * np.cos(yaw / 2), np.sin(roll / 2) * np.cos(yaw / 2),
            np.sin(roll / 2) * np.sin(yaw / 2), np.cos(roll / 2) * np.sin(yaw / 2),
        ]
        if reason == "edge":
            d.qpos[:2] = [runner.stair_min_x + 0.02, runner.stair_half_w + 0.05]
        elif reason == "corridor":
            d.qpos[:2] = [0.5, 0.60]
        mujoco.mj_forward(runner.model, d)
        if reason == "diverged":
            d.qvel[0] = np.nan

        def frozen_physics(indices, targets):
            d.qvel[0] = 0.0  # Preserve the pre-step divergence flag without propagating NaN rewards.

        monkeypatch.setattr(runner, "_step_subrange", frozen_physics)
        _, _, dones, info = runner.step_arrays(np.zeros((3, runner.action_dim), dtype=np.float32))
        is_terminal_fall = not recovery or reason == "diverged"
        assert dones.tolist() == [is_terminal_fall, True, False]
        expected = dict.fromkeys(("z", "tilt", "yaw", "edge", "corridor", "diverged", "timeout", "goal", "miss"), 0)
        for key in reason.split("_"):
            expected[key] = int(is_terminal_fall)
        expected["timeout"] = 1
        assert info["terminal_reason_counts"] == expected
        assert all(type(count) is int for count in info["terminal_reason_counts"].values())
        assert int(info["time_outs"].sum()) == expected["timeout"]
    finally:
        runner.close()
