"""Stage 3 rewards and episode duration must depend on actual progress."""

import math

import mujoco
import numpy as np
import pytest

from sim.env.env_config import _DEFAULT_CFG, compute_reference_gait_targets, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.env.terrain_curriculum import stage_goal_xy


def gait(vx=0.03, dx=0.0, *, active=True, progress=0.0):
    return dict(
        base_lin_vel=np.array([vx, 0, 0], np.float32),
        cmd_lin_vel=np.array([0.20, 0, 0], np.float32),
        base_ang_vel=np.zeros(3, np.float32), cmd_ang_vel=np.float32(0),
        proj_gravity=np.array([0, 0, -1], np.float32),
        joint_torques=np.zeros(8, np.float32), joint_vel=np.zeros(8, np.float32),
        joint_pos=compute_reference_gait_targets(0.8, 0.6),
        foot_contact=np.array([0, 1], np.float32),
        foot_z=np.array([0.022, 0], np.float32),
        foot_vel_xy=np.array([[0.25, 0], [0, 0]], np.float32),
        foot_contact_forces=np.array([[0, 0, 0], [0, 0, 12]], np.float32),
        feet_air_time=np.array([0, 0.20], np.float32),
        feet_touchdown=np.array([False, True]),
        root_x=np.float32(1.60), root_y=np.float32(0), root_z=np.float32(0.222),
        delta_root_x=np.float32(dx), double_support_time=np.float32(0),
        progress_gate=np.float32(progress),
        standstill_time=np.float32(0.02), swing_valid=np.array([True, False]),
        clock_sin=np.float32(0.8), clock_cos=np.float32(0.6),
        terrain_mode="curriculum", curriculum_stairs_active=active, stair_start_x=1.55,
    )


def test_stair_ascent_broadcasts_singleton_mask_with_shared_coordinates():
    sample = gait(0.20, 0.004, progress=1)
    sample["prev_root_z"] = np.float32(0.221)
    shared = {"root_x", "root_z", "prev_root_z", "terrain_mode", "stair_start_x"}
    args = {k: v if k in shared else np.stack([v, v]) for k, v in sample.items()}
    args["progress_gate"] = np.array([0.0, 1.0], np.float32)
    expected = [compute_rewards(**dict(sample, progress_gate=p), return_components=True)
                for p in args["progress_gate"]]
    for mask in (True, [True], [True, True]):
        args["curriculum_stairs_active"] = mask
        reward, terms = compute_rewards(**args, return_components=True)
        assert reward["total_reward"].dtype == terms["stair_ascent"].dtype == np.float32
        np.testing.assert_allclose(
            reward["total_reward"], [row[0]["total_reward"] for row in expected], rtol=1e-5
        )
        np.testing.assert_allclose(terms["stair_ascent"], [row[1]["stair_ascent"] for row in expected])
    for mask in ([True] * 3, [float("nan")], [float("inf")]):
        with pytest.raises(ValueError, match="curriculum_stairs_active"):
            compute_rewards(**dict(args, curriculum_stairs_active=mask))


def components(cases, *, batch):
    common = {"terrain_mode", "stair_start_x"}
    if batch:
        args = {k: np.stack([case[k] for case in cases]) for k in cases[0] if k not in common}
        _, terms = compute_rewards(**args, terrain_mode="curriculum", stair_start_x=1.55,
                                   return_components=True)
        assert all(value.dtype == np.float32 for value in terms.values())
        return terms
    terms = [compute_rewards(**case, return_components=True)[1] for case in cases]
    return {key: np.array([row[key] for row in terms]) for key in terms[0]}


@pytest.mark.parametrize("batch", [False, True], ids=["scalar", "batch"])
@pytest.mark.parametrize("term", ["foot_lift_reward", "gait_sync", "gait_imitation", "feet_air_time"])
def test_stage3_closed_progress_gate_blocks_bouncing_rewards(batch, term):
    terms = components([gait(), gait(0.20, 0.004, progress=1), gait(active=False)], batch=batch)
    # Matching phase, valid swing, and a touchdown alone cannot earn progress rewards.
    assert terms[term][1] > 0, "Supported forward movement must still earn this reward"
    assert terms[term][2] > 0, "Stage 0-2/flat-retention rewards keep their existing behavior"
    assert terms[term][0] == 0, f"{term} pays for vx=0.03 with zero accepted X progress"


@pytest.mark.parametrize("batch", [False, True], ids=["scalar", "batch"])
def test_stair_speed_match_scales_with_achieved_command_displacement(batch):
    cmd_vx, dt = 0.20, _DEFAULT_CFG.DEFAULT_DT
    ratios = np.array([0, 0.00025, 0.25, 0.5, 1], np.float32)
    terms = components([gait(cmd_vx, ratio * cmd_vx * dt, progress=1) for ratio in ratios], batch=batch)
    speed_reward = terms["stair_speed_match"]
    assert speed_reward[-1] > 0
    # Both the speed-match bonus and the existing displacement bonus scale below target.
    np.testing.assert_allclose(speed_reward, ratios * speed_reward[-1], rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("batch", [False, True], ids=["scalar", "batch"])
@pytest.mark.parametrize("delta_z", [-0.002, 0.0, 0.002])
def test_stair_ascent_pays_height_gained_instead_of_absolute_height(batch, delta_z):
    cases = [gait(0.20, 0.004, progress=1) for _ in range(2)]
    for case, initial_z in zip(cases, (0.222, 0.242)):
        case.update(prev_root_z=np.float32(initial_z), root_z=np.float32(initial_z + delta_z))
    ascent = components(cases, batch=batch)["stair_ascent"]
    if delta_z > 0:
        assert min(ascent) > 0
    else:
        np.testing.assert_array_equal(ascent, 0)
    assert ascent[0] == pytest.approx(ascent[1], abs=2e-6)


@pytest.fixture
def runner(monkeypatch):
    sim = ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
                            max_episode_steps=800, enable_auto_recovery=True)
    try:
        monkeypatch.setattr(sim, "_nav_active", lambda: False)
        monkeypatch.setattr(sim, "_step_subrange", lambda *_args: None)
        sim.commands[:] = [0.20, 0, 0]
        place(sim, 1.60)
        yield sim
    finally:
        sim.close()


def place(runner, x, y=0.0, z=0.222, vx=0.0):
    data = runner.datas[0]
    data.qpos[:3] = [x, y, z]
    data.qpos[3:7] = [1, 0, 0, 0]
    data.qvel[:] = 0
    data.qvel[0] = vx
    mujoco.mj_forward(runner.model, data)
    runner.prev_root_x[0] = x


@pytest.mark.parametrize("delta_z", [-0.002, 0.0, 0.002])
def test_runner_supplies_height_history_to_stair_ascent(runner, monkeypatch, delta_z):
    actions = np.zeros((1, 8), np.float32)
    ascent = []
    for initial_z in (0.222, 0.242):
        # Let the runner establish its own height history after repositioning.
        monkeypatch.setattr(runner, "_step_subrange", lambda *_args: None)
        place(runner, 1.90, z=initial_z, vx=0.20)
        runner.step_arrays(actions)
        runner.datas[0].qvel[2] = delta_z / runner.control_dt

        def climb(*_args):
            data = runner.datas[0]
            data.qpos[0] += 0.20 * runner.control_dt
            data.qpos[2] += delta_z
            mujoco.mj_forward(runner.model, data)

        monkeypatch.setattr(runner, "_step_subrange", climb)
        _, _, done, info = runner.step_arrays(actions)
        assert not done[0]
        assert info["invalid_displacement_count"] == 0
        ascent.append(info["reward_components"]["stair_ascent"])
    if delta_z > 0:
        assert min(ascent) > 0
    else:
        np.testing.assert_array_equal(ascent, 0)
    assert ascent[0] == pytest.approx(ascent[1], abs=2e-6)


@pytest.mark.parametrize("motion", ["stationary", "creeping", "oscillating"])
def test_stage3_sustained_negligible_rolling_x_progress_terminates(runner, monkeypatch, motion):
    actions = np.zeros((1, 8), np.float32)
    tick = 0
    amplitude, phase_step = 0.01, math.pi / 10
    initial_vx = amplitude * phase_step / runner.control_dt if motion == "oscillating" else 0.03
    place(runner, 1.60, vx=initial_vx)

    def stalled_step(*_args):
        nonlocal tick
        tick += 1
        data = runner.datas[0]
        if motion == "oscillating":
            # Valid forward/backward displacements repeatedly reset velocity dwell timers.
            data.qpos[0] = 1.60 + amplitude * math.sin(tick * phase_step)
            data.qvel[0] = amplitude * phase_step * math.cos(tick * phase_step) / runner.control_dt
        elif motion == "creeping":
            data.qpos[0] += 1e-6
        mujoco.mj_forward(runner.model, data)

    monkeypatch.setattr(runner, "_step_subrange", stalled_step)
    for _ in range(400):
        _, _, done, info = runner.step_arrays(actions)
        assert info["invalid_displacement_count"] == 0
        if done[0]:
            assert tick > 1, "Stall termination requires sustained lack of progress"
            assert info["stalled"][0]
            assert info["primary_terminal_reason"][0] == "stall"
            assert not info["time_outs"][0]
            assert not info["goal_reached"][0] and not info["missed_goal"][0]
            break
    else:
        pytest.fail(f"Stage 3 {motion} survived eight seconds without rolling X progress")


@pytest.mark.parametrize("exclusion", ["goal_hold", "recovery", "forward_progress"])
def test_stage3_stall_detection_excludes_goal_hold_recovery_and_real_progress(runner, monkeypatch, exclusion):
    actions = np.zeros((1, 8), np.float32)
    if exclusion == "goal_hold":
        place(runner, *stage_goal_xy(3))
        # Keep holding longer than the stall probe, without finishing the task first.
        runner.goal_hold_required_steps = runner.max_episode_steps + 1
    elif exclusion == "recovery":
        ctrl = runner.recovery_controllers[0]
        ctrl.trigger(qpos=runner.datas[0].qpos[7:15])
        monkeypatch.setattr(ctrl, "step", lambda qpos, *_args: (qpos.copy(), False))
    else:
        place(runner, 0.50, vx=0.10)

        def advance(*_args):
            runner.datas[0].qpos[0] += 0.10 * runner.control_dt
            mujoco.mj_forward(runner.model, runner.datas[0])

        monkeypatch.setattr(runner, "_step_subrange", advance)

    for _ in range(400):
        _, _, done, info = runner.step_arrays(actions)
        assert not done[0], f"{exclusion} must not be classified as a Stage 3 stall"
        assert not info["time_outs"][0]
        if exclusion == "goal_hold":
            assert runner.in_goal_zone[0] and info["reward_components"]["goal_hold_reward"] == 0
        elif exclusion == "recovery":
            assert runner.recovery_controllers[0].is_recovering
        else:
            assert info["delta_root_x_mean"] == pytest.approx(0.10 * runner.control_dt)

    if exclusion != "forward_progress":
        # Excluded time must not cause an immediate stall when walking resumes.
        runner.recovery_controllers[0].reset()
        place(runner, 1.60)
        runner.commands[:] = [0.20, 0, 0]
        _, _, done, _ = runner.step_arrays(actions)
        assert not done[0]
