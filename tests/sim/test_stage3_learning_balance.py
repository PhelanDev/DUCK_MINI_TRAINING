"""Stage 3 must prefer supported stair traversal to the first-riser attractor."""

import math

import mujoco
import numpy as np
import pytest
import torch

from sim.behaviors.nav_planner import apply_stage3_lane_command, slew_limit_stage3_command
from sim.env.env_config import _DEFAULT_CFG, compute_reference_gait_targets, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.isaac.contract import compute_foot_pitch_torch, compute_locomotion_rewards_torch
from tools.train import train_ppo as ppo


def gait(vx, x, *, heel=-0.314, active=True):
    return dict(
        base_lin_vel=np.array([vx, 0, 0], np.float32),
        cmd_lin_vel=np.array([0.20, 0, 0], np.float32),
        base_ang_vel=np.zeros(3, np.float32), cmd_ang_vel=np.float32(0),
        proj_gravity=np.array([0, 0, -1], np.float32),
        joint_torques=np.zeros(8, np.float32), joint_vel=np.zeros(8, np.float32),
        joint_pos=compute_reference_gait_targets(0.8, 0.6),
        foot_contact=np.array([0, 1], np.float32),
        foot_z=np.array([0.022, 0], np.float32),
        foot_vel_xy=np.array([[0.25, 0], [0.06, 0]], np.float32),
        foot_contact_forces=np.array([[0, 0, 0], [0, 0, 12]], np.float32),
        foot_pitch=np.array([0, heel], np.float32),
        root_x=np.float32(x), root_y=np.float32(0), root_z=np.float32(0.222),
        delta_root_x=np.float32(vx * 0.02), double_support_time=np.float32(0),
        standstill_time=np.float32(0.30 if vx == 0 else 0.02),
        swing_valid=np.array([True, False]), clock_sin=np.float32(0.8), clock_cos=np.float32(0.6),
        terrain_mode="curriculum", curriculum_stairs_active=active, stair_start_x=1.55,
    )


@pytest.mark.parametrize("weights", [None, {}])
def test_climbing_with_rigid_ankle_heel_cost_beats_flat_stop_and_rebound(weights):
    flat = gait(0.20, 1.0, heel=-0.04)
    climb = gait(0.16, 1.90)
    stop = gait(0.0, 1.56, heel=0.0)
    rebound = gait(-0.02, 1.60)
    rewards = [compute_rewards(**args, weights=weights, return_components=True)
               for args in (flat, climb, stop, rebound)]
    # An empty weight mapping intentionally disables the elevation term (its
    # legacy fallback is zero); retain a positive margin even without it.
    margin = 1.0 if weights is None else 0.65
    assert rewards[1][0]["total_reward"] >= rewards[0][0]["total_reward"] + margin
    assert rewards[2][0]["total_reward"] <= 0.0
    assert rewards[3][0]["total_reward"] > -4.0
    # The rebound still loses every movement-gated reward and pays the full
    # backward penalty. Only Stage 3's oversized tracking slope is corrected.
    assert rewards[3][1]["tracking_lin_vel"] == pytest.approx(-0.24)
    assert rewards[3][1]["backward_vel_penalty"] == pytest.approx(-2.2)
    assert rewards[3][1]["tracking_ang_vel"] == rewards[3][1]["foot_lift_reward"] == 0
    assert rewards[3][1]["stair_speed_match"] == 0
    assert _DEFAULT_CFG.REWARD_WEIGHTS["stage3_fall_penalty"] <= -30


@pytest.mark.parametrize("weights", [None, {}])
def test_stage3_masks_and_float32_entry_boundary_match_scalar_and_batch(weights):
    threshold = np.float32(1.55)
    xs = [np.nextafter(threshold, np.float32(-np.inf)), threshold,
          np.nextafter(threshold, np.float32(np.inf)), threshold]
    cases = [gait(0.16, x, active=(i != 3)) for i, x in enumerate(xs)]
    scalar = [compute_rewards(**case, weights=weights, return_components=True) for case in cases]
    common = {"terrain_mode", "stair_start_x"}
    batch = {k: np.stack([case[k] for case in cases]) for k in cases[0] if k not in common}
    reward, terms = compute_rewards(**batch, terrain_mode="curriculum", stair_start_x=1.55,
                                    weights=weights, return_components=True)
    np.testing.assert_allclose(reward["total_reward"], [s[0]["total_reward"] for s in scalar], atol=2e-6)
    assert reward["total_reward"].dtype == np.float32
    for key, value in terms.items():
        np.testing.assert_allclose(value, [s[1][key] for s in scalar], atol=2e-6, err_msg=key)
        assert value.dtype == np.float32
    assert terms["foot_flatness_penalty"][1] == pytest.approx(terms["foot_flatness_penalty"][0] * 0.25)
    assert terms["foot_flatness_penalty"][3] == pytest.approx(terms["foot_flatness_penalty"][0])
    np.testing.assert_allclose(terms["tracking_lin_vel"], [0.96, 0.96, 0.96, 3.84], atol=1e-6)


@pytest.mark.parametrize("weights", [None, {}])
@pytest.mark.parametrize("invalid_dx", [None, np.nan, np.inf, -np.inf])
def test_stage3_shared_terms_match_torch_for_mixed_batch(weights, invalid_dx):
    cases = [gait(v, x, active=a) for v, x, a in
             [(0.16, 1.9, True), (-0.02, 1.6, True), (0.20, 1.0, False), (0.0, 1.56, True)]]
    batch = {k: np.stack([case[k] for case in cases]) for k in cases[0]
             if k not in ("terrain_mode", "stair_start_x")}
    if invalid_dx is not None:
        batch["delta_root_x"][0] = invalid_dx
    _, numpy_terms = compute_rewards(**batch, terrain_mode="curriculum", stair_start_x=1.55,
                                     weights=weights, return_components=True)
    t = lambda key: torch.as_tensor(batch[key])
    zeros8 = torch.zeros((4, 8))
    _, terms = compute_locomotion_rewards_torch(
        t("base_lin_vel"), t("base_ang_vel"), t("proj_gravity"), t("cmd_lin_vel"),
        t("joint_pos"), t("joint_vel"), zeros8, t("joint_torques"), zeros8, zeros8,
        t("foot_contact"), t("foot_vel_xy"), torch.zeros((4, 2)), torch.zeros((4, 2)),
        t("delta_root_x"), t("clock_sin"), t("clock_cos"), torch.ones(4, dtype=torch.bool),
        double_support_time=t("double_support_time"), standstill_time=t("standstill_time"),
        sole_clearance=t("foot_z"), foot_contact_forces_z=t("foot_contact_forces")[..., 2],
        foot_pitch=t("foot_pitch"), curriculum_stairs_active=t("curriculum_stairs_active"),
        root_x=t("root_x"), root_z=t("root_z"), stair_start_x=1.55, weights=weights,
    )
    for key in ("tracking_lin_vel", "tracking_ang_vel", "foot_lift_reward", "foot_flatness_penalty",
                "backward_vel_penalty", "stair_speed_match", "stair_ascent"):
        np.testing.assert_allclose(terms[key].numpy(), numpy_terms[key], atol=2e-6, err_msg=key)
    np.testing.assert_array_equal(terms["fall_penalty"].numpy(), [-30, -30, -15, -30])


def test_stage3_mixed_spawns_include_supported_climb_without_riser_overlap():
    runner = ParallelSimRunner(num_envs=96, num_threads=1, stage=3, terrain_mode="curriculum",
                               stage3_mixed_spawn=True, randomize_pillars=False)
    try:
        positions = np.array([d.qpos[:3] for d in runner.datas])
        on_tread = positions[:, 2] > 0.207
        assert on_tread.sum() >= 15
        assert not np.any((positions[:, 0] >= 1.56) & (positions[:, 0] <= 1.64))
        for i in np.flatnonzero(on_tread):
            data = runner.datas[i]
            assert positions[i, 2] == pytest.approx(0.212 if positions[i, 0] < 1.92 else 0.222)
            for foot_idx, gid in enumerate((runner.left_foot_gid, runner.right_foot_gid)):
                corners = data.geom_xpos[gid] + runner._sole_pts_local[foot_idx] @ data.geom_xmat[gid].reshape(3, 3).T
                # Each complete sole is on its support tread, with room for a swing.
                support = "stair_step_1" if positions[i, 0] < 1.92 else "stair_step_2"
                sid = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, support)
                assert corners[:, 0].min() > runner.model.geom_pos[sid, 0] - runner.model.geom_size[sid, 0]
                assert corners[:, 0].max() < runner.model.geom_pos[sid, 0] + runner.model.geom_size[sid, 0]
            assert min((c.dist for c in data.contact), default=0) > -0.002
        _, _, done, _ = runner.step_arrays(np.zeros((96, 8), np.float32))
        assert not done.any()
    finally:
        runner.close()


def test_stage3_runner_enters_stair_reward_region_before_leading_foot_hits(monkeypatch):
    import sim.env.run_parallel_sim as sim
    calls = []
    original = sim.compute_rewards
    monkeypatch.setattr(sim, "compute_rewards", lambda **kw: (calls.append(kw) or original(**kw)))
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum")
    try:
        runner.step_arrays(np.zeros((1, 8), np.float32))
        assert calls[-1]["stair_start_x"] == pytest.approx(1.55)
    finally:
        runner.close()


@pytest.mark.parametrize("stage,retention,expected", [(0, False, -15), (1, False, -15),
                                                     (2, False, -15), (3, False, -30), (3, True, -15)])
def test_actual_runner_fall_penalty_uses_episode_mask(monkeypatch, stage, retention, expected):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode="curriculum")
    try:
        runner.ep_flat_retention[0] = retention

        def tilt(*_args):
            d = runner.datas[0]
            d.qpos[3:7] = [math.cos(0.6), math.sin(0.6), 0, 0]
            mujoco.mj_forward(runner.model, d)

        monkeypatch.setattr(runner, "_step_subrange", tilt)
        _, _, done, info = runner.step_arrays(np.zeros((1, 8), np.float32))
        assert done[0]
        assert info["reward_components"]["fall_penalty"] == expected
    finally:
        runner.close()


def test_isaac_world_sole_pitch_matches_mujoco_geometry():
    runner = ParallelSimRunner(num_envs=3, num_threads=1)
    try:
        for d, angle in zip(runner.datas, [-0.4, 0.0, 0.4]):
            d.qpos[3:7] = [math.cos(angle / 2), 0, math.sin(angle / 2), 0]
            mujoco.mj_forward(runner.model, d)
        body_ids = runner.model.geom_bodyid[[runner.left_foot_gid, runner.right_foot_gid]]
        quats = torch.tensor(np.stack([d.xquat[body_ids] for d in runner.datas]), dtype=torch.float32)
        np.testing.assert_allclose(compute_foot_pitch_torch(quats).numpy(), runner._extract_foot_pitches(), atol=1e-6)
    finally:
        runner.close()


def test_stage3_refresh_leaves_at_least_half_the_layout_for_full_episode():
    from tools.train.train_ppo import effective_pillar_refresh_interval
    assert effective_pillar_refresh_interval(5, 256, 1200, "curriculum", 3) == 10
    assert effective_pillar_refresh_interval(20, 256, 1200, "curriculum", 3) == 20
    assert effective_pillar_refresh_interval(1, 8, 1200, "curriculum", 2) == 1
    assert effective_pillar_refresh_interval(1, 8, 500, "flat", 3) == 1


def test_stage3_training_refresh_preserves_late_starting_traversal(monkeypatch, tmp_path):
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
            # A failure at tick 300 starts a 1109-step successful episode.
            first_fall = self.ticks == 300
            goal = self.age == 1109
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
        num_envs=1, rollout_steps=256, max_iterations=6, num_epochs=0,
        start_stage=3, pillar_refresh_interval=5, randomize_pillars=True,
        save_path=tmp_path / "refresh.pt", symmetry_coef=0,
        device="cpu", verbose=False,
    )
    assert result["success"]
    assert resets == [0]
    assert goals == [1409]


def test_stage3_failed_goal_is_visible_alongside_tilt_count(monkeypatch, tmp_path, capsys):
    original = ppo.ParallelSimRunner.step_arrays

    def missing_goal(self, actions):
        obs, rewards, dones, info = original(self, actions)
        info["terminal_reason_counts"] = dict(tilt=2, miss=7)
        return obs, rewards, dones, info

    monkeypatch.setattr(ppo.ParallelSimRunner, "step_arrays", missing_goal)
    result = ppo.train_ppo(num_envs=1, rollout_steps=1, max_iterations=1,
                           save_path=tmp_path / "miss.pt", dry_run=True, device="cpu", verbose=True)
    assert "Fail(z/t/y/e/c): 0/2/0/0/0 | Miss: 7" in capsys.readouterr().out
    assert result["metrics"]["terminal_reason_counts"] == dict(tilt=2, miss=7)


def test_stage3_planner_has_no_unforced_yaw_and_keeps_slew_bound():
    command = np.array([0.22, 0, 0], np.float32)
    for x in (1.55, 1.65, 1.7, 2.21):
        lane = apply_stage3_lane_command(command, np.array([x, 0]), 0, 1.7, 0.45, 0.55)
        np.testing.assert_array_equal(lane, command)
    slam = apply_stage3_lane_command(command, np.array([1.7, 0]), 0.8, 1.7, 0.45, 0.55)
    assert slam[2] == pytest.approx(-0.55)
    slewed = slew_limit_stage3_command(slam, np.zeros(3, np.float32), 0.02)
    assert abs(slewed[2]) <= 0.119001


@pytest.mark.parametrize("terrain,version", [("curriculum", 10), ("flat", 6)])
def test_stage3_protocol_upgrade_never_compares_reward_scales(terrain, version):
    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, terrain, 37, True, stage=3)
    assert protocol["version"] == version
    old = dict(protocol, version=version - 1, reward_weights={"tracking_lin_vel": 12})
    previous = dict(stage=3, protocol=old, det_distance_x=3.8, det_reward=10000, det_success_rate=1)
    candidate = dict(previous, protocol=protocol, det_distance_x=1.6, det_reward=1, det_success_rate=0)
    assert ppo.select_deterministic_candidate(candidate, previous)[0]
    assert ppo.select_deterministic_candidate(previous, candidate) == (False, "incompatible_evaluation_protocol")
