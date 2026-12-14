"""Adversarial contracts for the Stage 3 four-Ultra consensus counterexamples.

Physics is scripted where necessary; reward computation, displacement acceptance,
grace accounting, termination, PPO checkpoint loading, and geometry stay real.
"""

import math
from pathlib import Path
import shutil
import sys
import tempfile

import mujoco
import numpy as np
import pytest
import torch

from sim.behaviors.nav_planner import LidarWaypointPlanner, apply_stage3_lane_command
from sim.env.env_config import compute_reference_gait_targets, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from tools.train import train_ppo as ppo


HEIGHTS = ((0.004, 0.60, 0.006), (0.006, 0.70, 0.008), (0.008, 0.70, 0.010))


def _gait(*, vx=0.0, preparation=True, stage3=True):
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
        root_x=np.float32(1.56), root_y=np.float32(0), root_z=np.float32(0.202),
        delta_root_x=np.float32(0), progress_gate=np.float32(0),
        standstill_time=np.float32(0.30), double_support_time=np.float32(0),
        swing_valid=np.array([True, False]),
        clock_sin=np.float32(0.8), clock_cos=np.float32(0.6),
        terrain_mode="curriculum", curriculum_stairs_active=stage3,
        stair_start_x=1.55, stage3_preparation_grace=preparation,
    )


@pytest.mark.parametrize("vx", [0.0, 0.03])
def test_preparation_preserves_full_lift_at_closed_progress_gate_scalar_and_batch(vx):
    cases = [_gait(vx=vx), _gait(vx=vx, preparation=False),
             _gait(vx=0.0, stage3=False)]
    scalar = [compute_rewards(**case, return_components=True)[1] for case in cases]
    common = {"terrain_mode", "stair_start_x"}
    batch = {key: np.stack([case[key] for case in cases])
             for key in cases[0] if key not in common}
    _, terms = compute_rewards(**batch, terrain_mode="curriculum", stair_start_x=1.55,
                               return_components=True)
    np.testing.assert_allclose(terms["foot_lift_reward"], [8.0, 0.0, 0.0], atol=1e-6)
    for key in ("foot_lift_reward", "stair_speed_match", "stair_ascent", "forward_progress"):
        assert terms[key].dtype == np.float32
        np.testing.assert_allclose(terms[key], [row[key] for row in scalar], atol=1e-6)
    for key in ("stair_speed_match", "stair_ascent", "forward_progress"):
        np.testing.assert_array_equal(terms[key], 0.0)


class _ScriptedStage3:
    """A real runner with deterministic supported swing and accepted root motion."""

    def __init__(self, monkeypatch, decimation):
        self.runner = ParallelSimRunner(
            num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
            decimation=decimation, max_episode_steps=2000,
            stage3_mixed_spawn=True, stage3_flat_retention_prob=0.0,
            enable_auto_recovery=False,
        )
        runner = self.runner
        # Use an actual transfer reset so any new grace anchor is initialized by
        # production reset code, rather than teleporting across an unknown anchor.
        runner.rng = np.random.default_rng(20261212)
        for _ in range(100):
            runner.reset_env(0)
            if 1.55 <= runner.datas[0].qpos[0] <= 1.58:
                break
        else:
            runner.close()
            pytest.fail("Could not create a floor-transfer episode")
        data = runner.datas[0]
        data.qpos[1:3] = [0.0, 0.202]
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qvel[:] = 0.0
        mujoco.mj_forward(runner.model, data)
        runner.prev_root_z[:] = data.qpos[2]
        runner.ep_guided_straight[:] = False
        runner.ep_goal_task[:] = True
        runner.commands[:] = [0.20, 0, 0]
        self.dt = runner.control_dt
        self.elapsed = 0.0
        self.yaw = 0.0
        self.dx = self.wz = 0.0
        self.last_done = False
        self.last_info = None
        original_obs = runner._extract_obs

        def supported_swing(env_idx):
            obs = original_obs(env_idx)
            obs[33:35] = [0, 1]
            return obs

        def physics(*_args):
            data.qpos[0] += self.dx
            self.yaw += self.wz * self.dt
            data.qpos[3:7] = [math.cos(self.yaw / 2), 0, 0, math.sin(self.yaw / 2)]
            data.time += self.dt
            mujoco.mj_forward(runner.model, data)

        monkeypatch.setattr(runner, "_nav_active", lambda: False)
        monkeypatch.setattr(runner, "_extract_obs", supported_swing)
        monkeypatch.setattr(runner, "_step_subrange", physics)
        monkeypatch.setattr(runner, "_compute_sole_clearance",
                            lambda: np.array([[0.022, 0]], np.float32))
        monkeypatch.setattr(runner, "_extract_foot_dynamics", lambda: (
            np.array([[0.022, 0]], np.float32),
            np.array([[[0.25, 0], [0, 0]]], np.float32),
            np.array([[[0, 0, 0], [0, 0, 12]]], np.float32),
        ))

    def step(self, *, dx=0.0, wz=0.0, command=(0.20, 0.0, 0.0)):
        assert not self.last_done, "A probe must never continue after an automatic episode reset"
        self.dx, self.wz = float(dx), float(wz)
        self.runner.commands[:] = command
        self.runner.datas[0].qvel[:] = 0.0
        # Both pre/post velocities agree with displacement, including at reversals.
        self.runner.datas[0].qvel[0] = self.dx / self.dt
        self.runner.datas[0].qvel[5] = self.wz
        mujoco.mj_forward(self.runner.model, self.runner.datas[0])
        _, _, done, info = self.runner.step_arrays(np.zeros((1, 8), np.float32))
        self.elapsed += self.dt
        assert info["invalid_displacement_count"] == 0
        self.last_done, self.last_info = bool(done[0]), info
        return info

    def wait(self, duration):
        for _ in range(int(math.ceil(duration / self.dt - 1e-9))):
            self.step()
            assert not self.last_done, self.last_info["primary_terminal_reason"]


@pytest.fixture
def scripted_stage3(monkeypatch):
    rigs = []

    def make(decimation=10):
        rig = _ScriptedStage3(monkeypatch, decimation)
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        rig.runner.close()


@pytest.mark.parametrize("decimation", [5, 10, 20])
def test_runner_preparation_lift_grace_lasts_800_to_1000_ms(scripted_stage3, decimation):
    rig = scripted_stage3(decimation)
    positive_ticks = 0
    for _ in range(int(math.ceil(1.12 / rig.dt))):
        info = rig.step()
        assert not rig.last_done
        assert info["progress_gate"][0] == 0.0
        assert info["delta_root_x_mean"] == 0.0
        lift = info["reward_components"]["foot_lift_reward"]
        if rig.elapsed <= 0.8 + 1e-9:
            assert lift == pytest.approx(8.0, abs=1e-6), (
                f"Stationary preparation lost lift after only {rig.elapsed:.3f}s"
            )
        if rig.elapsed > 1.0 + 1e-9:
            assert lift == 0.0, "Preparation must expire within one second"
        positive_ticks += lift > 0.0
    assert 0.8 - 1e-9 <= positive_ticks * rig.dt <= 1.0 + 1e-9


def test_bouncing_cannot_rearm_preparation_from_accumulated_positive_dx(scripted_stage3):
    rig = scripted_stage3()
    rig.wait(1.04)
    origin = float(rig.runner.datas[0].qpos[0])
    positive_dx = 0.0
    closed_stationary_probes = 0
    # Two complete +/-10mm excursions accumulate 40mm of positive steps,
    # while never reaching 25mm of new net world-X progress.
    for dx in ([0.001] * 10 + [-0.001] * 20 + [0.001] * 10 + [0.0]) * 2:
        info = rig.step(dx=dx)
        positive_dx += max(dx, 0.0)
        if info["progress_gate"][0] == 0.0:
            assert info["reward_components"]["foot_lift_reward"] == 0.0, (
                "Bouncing rearmed preparation despite less than 25mm net X progress"
            )
            closed_stationary_probes += dx == 0.0
        assert not rig.last_done, info["primary_terminal_reason"]
    assert positive_dx > 0.025
    assert closed_stationary_probes == 2
    assert rig.runner.datas[0].qpos[0] == pytest.approx(origin, abs=1e-12)


@pytest.mark.parametrize("net_dx,rearms", [
    (np.nextafter(np.float32(0.025), np.float32(-np.inf)), False),
    (np.float32(0.025), True),
    (np.nextafter(np.float32(0.025), np.float32(np.inf)), True),
], ids=["just-below-25mm", "25mm", "just-above-25mm"])
def test_preparation_rearm_requires_25mm_net_world_x(scripted_stage3, net_dx, rearms):
    rig = scripted_stage3()
    rig.wait(1.12)
    for _ in range(2):
        rig.step(dx=float(net_dx) / 2)
        assert not rig.last_done
    # Let ordinary rolling progress close. Any lift now must come from grace.
    rig.wait(0.48)
    info = rig.last_info
    assert info["progress_gate"][0] == 0.0
    assert info["delta_root_x_mean"] == 0.0
    expected = 8.0 if rearms else 0.0
    assert info["reward_components"]["foot_lift_reward"] == pytest.approx(expected, abs=1e-6)
    rig.wait(0.62)
    assert rig.last_info["reward_components"]["foot_lift_reward"] == 0.0, (
        "A legitimate rearm still has to expire within one second"
    )


def _assert_stall(info):
    assert info["stalled"][0]
    assert info["failure_termination"][0]
    assert info["primary_terminal_reason"][0] == "stall"
    assert not info["time_outs"][0]
    assert not info["goal_reached"][0]
    assert not info["missed_goal"][0]


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("toggle", [False, True], ids=["continuous", "switching-commands"])
def test_verified_pivot_gets_bounded_grace_but_zero_x_still_stalls(
    scripted_stage3, sign, toggle,
):
    rig = scripted_stage3()
    baseline = rig.runner.stage3_stall_window_steps * rig.dt
    rig.wait(baseline - 0.40)
    pivot_start = rig.elapsed
    for tick in range(int(math.ceil(1.44 / rig.dt))):
        direction = sign if not toggle else sign * (-1 if (tick // 5) % 2 else 1)
        info = rig.step(wz=direction * 0.55, command=(0.0, 0.0, direction * 0.55))
        assert info["progress_gate"][0] == 0.0
        if rig.elapsed - pivot_start <= 0.8 + 1e-9:
            assert not rig.last_done, "A measured commanded pivot lost its 800ms minimum grace"
        if rig.last_done:
            _assert_stall(info)
            assert rig.elapsed >= baseline + 0.8 - rig.dt - 1e-9, (
                "Measured commanded turning received less than 800ms of stall grace"
            )
            assert rig.elapsed <= baseline + 1.0 + rig.dt + 1e-9
            break
    else:
        pytest.fail("Continuous/toggled pivots bought unlimited lifetime without any X progress")


@pytest.mark.parametrize("command,wz", [
    ((0.0, 0.0, 0.55), 0.0),
    ((0.0, 0.0, 0.55), -0.55),
    ((0.0, 0.0, 0.55), 0.04),
    ((0.20, 0.0, 0.0), 0.55),
], ids=["no-rotation", "wrong-direction", "subthreshold-rotation", "uncommanded-spin"])
def test_unverified_pivot_does_not_pause_stall_clock(scripted_stage3, command, wz):
    rig = scripted_stage3()
    baseline = rig.runner.stage3_stall_window_steps * rig.dt
    rig.wait(baseline - 0.40)
    for _ in range(int(math.ceil(0.44 / rig.dt))):
        info = rig.step(wz=wz, command=command)
        if rig.last_done:
            _assert_stall(info)
            assert baseline - rig.dt <= rig.elapsed <= baseline + rig.dt + 1e-9
            break
    else:
        pytest.fail("An unverified pivot extended the Stage 3 stall deadline")


@pytest.mark.parametrize("vx", [0.0, 0.03, 0.20])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_lane_guidance_cannot_reverse_saturated_avoidance_at_debate_position(vx, side):
    command = np.array([vx, 0, side * 0.55], np.float32)
    before = command.copy()
    result = apply_stage3_lane_command(
        command, np.array([1.3416, side * 0.75], np.float32), yaw=0.0,
        stair_min_x=1.70, stair_half_w=0.45, max_wz=0.55,
        lidar_ranges=np.array([0.15, 0.20, 0.25, 1.0, 1.0], np.float32),
    )
    assert side * result[2] > 0.0, f"Lane guidance reversed obstacle avoidance: {result}"
    assert abs(float(result[2])) <= 0.55 + 1e-7
    assert result.dtype == np.float32 and result.shape == (3,)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(command, before)


def test_close_lidar_avoidance_keeps_turn_direction_through_lane_guidance():
    planner = LidarWaypointPlanner()
    position = np.array([1.3416, 0.75], np.float32)
    command = planner.compute_command(
        position, 0.0, np.array([3.7, 0], np.float32),
        np.array([0.10, 0.12, 0.15, 1.0, 1.2], np.float32),
        continuous_steering=True,
    )
    assert command[2] == pytest.approx(0.55)
    result = apply_stage3_lane_command(
        command, position, 0.0, 1.70, 0.45, 0.55,
        lidar_ranges=np.array([0.10, 0.12, 0.15, 1.0, 1.2], np.float32),
    )
    assert result[2] > 0.0, "The real close-obstacle planner's avoidance turn was reversed"


def _cohorts():
    return {name: {"episodes": 100, "success_rate": 1.0}
            for name in ("transfer", "tread_step1", "tread_step2", "tread", "full")}


@pytest.mark.parametrize("height,threshold,next_height", HEIGHTS)
@pytest.mark.parametrize("bad_tread", ["tread_step1", "tread_step2"])
def test_zero_of_forty_tread_cannot_hide_behind_other_treads_hundred_successes(
    height, threshold, next_height, bad_tread,
):
    records = _cohorts()
    records[bad_tread] = dict(episodes=40, success_rate=0.0)
    records["tread"] = dict(episodes=140, success_rate=100 / 140)
    assert records["tread"]["success_rate"] > threshold
    assert ppo.next_stage3_subcurriculum_height(height, records) == height, (
        f"{bad_tread}=0/40 was hidden by pooled tread success"
    )


@pytest.mark.parametrize("height,threshold,next_height", HEIGHTS)
@pytest.mark.parametrize("name", ["transfer", "tread_step1", "tread_step2"])
def test_each_independent_practice_cohort_requires_fifty_and_strict_rate(
    height, threshold, next_height, name,
):
    records = _cohorts()
    records[name].update(episodes=49)
    assert ppo.next_stage3_subcurriculum_height(height, records) == height
    records[name].update(episodes=50, success_rate=threshold)
    assert ppo.next_stage3_subcurriculum_height(height, records) == height
    records[name]["success_rate"] = np.nextafter(np.float64(threshold), np.float64(np.inf))
    assert ppo.next_stage3_subcurriculum_height(height, records) == next_height
    del records[name]
    assert ppo.next_stage3_subcurriculum_height(height, records) == height


@pytest.mark.parametrize("height,threshold,next_height", HEIGHTS)
def test_independent_successes_advance_without_a_legacy_pooled_tread_record(
    height, threshold, next_height,
):
    records = _cohorts()
    del records["tread"]
    assert ppo.next_stage3_subcurriculum_height(height, records) == next_height


@pytest.mark.parametrize("episodes,rate", [
    (49, 1.0), (50, 1 / 50), (50, 0.70),
    (50, np.nextafter(np.float64(0.70), np.float64(-np.inf))),
], ids=["49-full-attempts", "full-1-of-50", "exactly-70-percent", "just-below-70-percent"])
def test_eight_to_ten_mm_requires_fifty_full_attempts_and_more_than_seventy_percent(episodes, rate):
    records = _cohorts()
    records["full"] = dict(episodes=episodes, success_rate=rate)
    assert ppo.next_stage3_subcurriculum_height(0.008, records) == 0.008
    assert ppo.next_stage3_subcurriculum_height(0.004, records) == 0.006
    assert ppo.next_stage3_subcurriculum_height(0.006, records) == 0.008
    records["full"] = dict(episodes=50, success_rate=np.nextafter(0.70, np.inf))
    assert ppo.next_stage3_subcurriculum_height(0.008, records) == 0.010


@pytest.fixture(scope="module")
def checkpoint_dir():
    # Keep every artifact within the tester's authorized tests/sim/ directory.
    root = Path(__file__).resolve().parent
    directory = Path(tempfile.mkdtemp(prefix=".stage3-consensus-", dir=root)).resolve()
    try:
        yield directory
    finally:
        assert directory.parent == root and directory.is_relative_to(root)
        shutil.rmtree(directory)


@pytest.fixture(scope="module")
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _training_options(path):
    return dict(num_envs=1, rollout_steps=2, max_iterations=1, dry_run=True,
                start_stage=3, terrain_mode="curriculum", device="cpu", verbose=False,
                symmetry_coef=0, randomize_pillars=True, save_path=path)


@pytest.fixture(scope="module")
def checkpoint_seed(checkpoint_dir, one_torch_thread):
    path = checkpoint_dir / "seed_ppo.pt"
    ppo.train_ppo(**_training_options(path), stage3_subcurriculum=True)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["stage"] == 3
    assert checkpoint["stage3_stair_height"] == 0.004
    return checkpoint


@pytest.mark.parametrize("height", [0.006, 0.008])
@pytest.mark.parametrize("entrypoint,start_stage", [("api", 3), ("cli", 2)])
def test_flagless_resume_inherits_mid_stage3_height_in_geometry_metrics_and_checkpoint(
    monkeypatch, checkpoint_dir, checkpoint_seed, height, entrypoint, start_stage,
):
    path = checkpoint_dir / f"resume_{entrypoint}_{height:.3f}_ppo.pt"
    checkpoint = dict(checkpoint_seed)
    checkpoint["stage3_stair_height"] = height
    torch.save(checkpoint, path)
    reset_heights = []
    original_runner = ppo.ParallelSimRunner

    class RecordingRunner(original_runner):
        def __init__(self, *args, **kwargs):
            self.ready = False
            super().__init__(*args, **kwargs)
            self.ready = True

        def reset(self, *args, **kwargs):
            obs = super().reset(*args, **kwargs)
            if self.ready:
                tops = []
                for name in ("stair_step_1", "stair_step_2"):
                    gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                    assert gid >= 0
                    tops.append(self.model.geom_pos[gid, 2] + self.model.geom_size[gid, 2])
                reset_heights.append(tops)
            return obs

    monkeypatch.setattr(ppo, "ParallelSimRunner", RecordingRunner)
    if entrypoint == "api":
        options = _training_options(path)
        options["start_stage"] = start_stage
        result = ppo.train_ppo(**options, resume=True)  # Deliberately omit the subcurriculum flag.
    else:
        monkeypatch.setattr(sys, "argv", [
            "train_ppo.py", "--resume", "--save-path", str(path),
            "--device", "cpu", "--num-envs", "1", "--rollout-steps", "2",
            "--max-iterations", "1", "--dry-run", "--start-stage", str(start_stage),
            "--terrain", "curriculum", "--symmetry-coef", "0", "--randomize-pillars",
        ])
        ppo.main()
        result = None
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved["stage3_stair_height"] == height, (
        "Omitting --stage3-subcurriculum silently discarded the checkpoint's intermediate height"
    )
    assert saved["metrics"]["stage3_stair_height"] == height
    assert saved["stage"] == 3 and saved["iterations"] == checkpoint["iterations"] + 1
    assert reset_heights, "Resume must actually reset the training runner at the restored height"
    for tops in reset_heights:
        np.testing.assert_allclose(tops, [height, 2 * height], atol=1e-9, rtol=0)
    latest = torch.load(path.with_name(path.stem[:-4] + "_latest.pt"),
                        map_location="cpu", weights_only=False)
    assert latest["stage3_stair_height"] == height
    if result is not None:
        assert result["metrics"]["stage3_stair_height"] == height


@pytest.mark.parametrize("invalid", [
    dict(stage3_mixed_spawn=False), dict(stage3_flat_retention_prob=1.0),
], ids=["no-mixed-spawns", "all-flat-retention"])
def test_subcurriculum_rejects_configurations_that_cannot_collect_required_cohorts(
    checkpoint_dir, one_torch_thread, invalid,
):
    name = next(iter(invalid))
    options = _training_options(checkpoint_dir / f"invalid_{name}_ppo.pt")
    with pytest.raises(ValueError, match="(?i)sub.?curriculum|mixed.?spawn|retention"):
        ppo.train_ppo(**options, stage3_subcurriculum=True, **invalid)


@pytest.mark.parametrize("step1_successes,step1_episodes,expected", [
    (0, 40, 0.004), (50, 50, 0.006),
], ids=["reject-pooled-counterexample", "advance-when-each-tread-passes"])
def test_training_passes_independent_completed_tread_evidence_to_height_gate(
    monkeypatch, checkpoint_dir, one_torch_thread, step1_successes, step1_episodes, expected,
):
    original_runner = ppo.ParallelSimRunner

    class EvidenceRunner(original_runner):
        def step_arrays(self, actions):
            result = super().step_arrays(actions)
            for name, episodes, successes in (
                ("transfer", 100, 100), ("tread_step1", step1_episodes, step1_successes),
                ("tread_step2", 100, 100), ("full", 100, 100),
            ):
                records = self.completed_stage3_cohorts[name]
                records.clear()
                records.extend(dict(distance_x=3.7, terminal_x=3.7, success=i < successes,
                                    tilt=False, terminal_reason="goal" if i < successes else "stall",
                                    episode_length=200)
                               for i in range(episodes))
            return result

    monkeypatch.setattr(ppo, "ParallelSimRunner", EvidenceRunner)
    path = checkpoint_dir / f"evidence_{step1_successes}_ppo.pt"
    result = ppo.train_ppo(**_training_options(path), stage3_subcurriculum=True)
    assert result["metrics"]["stage3_stair_height"] == expected
    assert torch.load(path, map_location="cpu", weights_only=False)["stage3_stair_height"] == expected


def test_30mm_s_creep_cannot_rearm_full_lift_forever(scripted_stage3):
    rig = scripted_stage3()
    full_lift_ticks = 0
    for tick in range(500):
        info = rig.step(dx=0.03 * rig.dt)
        lift_reward = info["reward_components"]["foot_lift_reward"]
        full_lift_ticks += lift_reward == pytest.approx(8.0, abs=1e-6)
        if (tick + 1) * rig.dt >= 1.0:
            assert lift_reward < 8.0, "30 mm/s creeping must not keep renewing full lift grace"
    assert full_lift_ticks <= math.ceil(0.9 / rig.dt) + 1


@pytest.mark.parametrize("moving_ticks,stopped_ticks", [(20, 25), (21, 21), (14, 28)])
def test_30mm_s_burst_creep_cannot_rearm_full_lift_forever(
    scripted_stage3, moving_ticks, stopped_ticks,
):
    rig = scripted_stage3()
    cycle_ticks = moving_ticks + stopped_ticks
    dx_per_moving_tick = 0.03 * cycle_ticks * rig.dt / moving_ticks
    stopped_lifts = []
    for tick in range(500):
        moving = tick % cycle_ticks < moving_ticks
        info = rig.step(dx=dx_per_moving_tick if moving else 0.0)
        if not moving:
            stopped_lifts.append((
                (tick + 1) * rig.dt,
                info["reward_components"]["foot_lift_reward"],
                rig.runner.stage3_preparation_remaining[0],
            ))
        assert not rig.last_done, info["primary_terminal_reason"]

    assert max(lift for _, lift, _ in stopped_lifts) == pytest.approx(
        8.0, abs=1e-6
    ), "The initial grace should provide full lift while stopped"
    late_stopped = [sample for sample in stopped_lifts if sample[0] >= 2.0]
    assert late_stopped
    assert all(lift < 8.0 and remaining <= 1e-9 for _, lift, remaining in late_stopped), (
        f"30 mm/s average {moving_ticks}/{stopped_ticks} bursts kept renewing full lift"
    )


@pytest.mark.parametrize(
    "moving_ticks,stopped_ticks,phase,decimation",
    [
        (80, 94, 10, 10),
        (54, 126, 12, 10),
        (130, 120, 0, 10),
        (20, 25, 0, 40),
    ],
)
def test_long_cycle_30mm_s_bursts_cannot_rearm_repeatedly(
    moving_ticks, stopped_ticks, phase, decimation,
):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum", decimation=decimation,
    )
    try:
        dt = runner.control_dt
        period = moving_ticks + stopped_ticks
        dx_move = np.float32(0.03 * period * dt / moving_ticks)
        active = np.ones(1, dtype=bool)
        stopped_rearms = []
        for tick in range(500):
            moving = ((tick + phase) % period) < moving_ticks
            runner._update_stage3_progress(
                np.array([dx_move if moving else np.float32(0.0)], dtype=np.float32),
                active,
                preparation_eligible=active,
            )
            if not moving and tick >= period:
                stopped_rearms.append(bool(runner.stage3_preparation_grace[0]))
        assert stopped_rearms
        assert not any(stopped_rearms), (
            f"Long-cycle {moving_ticks}/{stopped_ticks} burst renewed preparation grace in stopped phase"
        )
    finally:
        runner.close()


@pytest.mark.parametrize("decimation", [5, 10, 20])
def test_preparation_recovers_after_prior_rearm_and_creep(decimation):
    runner = ParallelSimRunner(num_envs=3, num_threads=1, stage=3, terrain_mode="curriculum",
                               decimation=decimation)
    try:
        active = np.ones(3, bool)
        dt = runner.control_dt

        def advance(seconds, speeds):
            for _ in range(round(seconds / dt)):
                _, stalled = runner._update_stage3_progress(
                    np.asarray(speeds, np.float32) * dt, active, preparation_eligible=active,
                )
                assert not stalled.any()

        advance(0.4, [0.10] * 3)
        assert (runner.stage3_prep_rearm_count > 0).all()
        advance(3.0, [0.03] * 3)
        assert not runner.stage3_preparation_grace.any()
        advance(2.2, [0.051, 0.055, 0.03])
        advance(0.2, [0.0] * 3)
        assert runner.stage3_preparation_grace.tolist() == [True, True, False]
    finally:
        runner.close()


@pytest.mark.parametrize("decimation", [5, 10, 20])
def test_preparation_rearm_recovers_from_slow_motion_without_rewarding_bursts(decimation):
    # Exercise every phase of each burst alongside genuinely sustained recovery.
    patterns = [(move, move + rest, phase) for move, rest in ((20, 25), (21, 21), (14, 28))
                for phase in range(move + rest)]
    moving, period, phase = np.array(patterns).T
    speeds = np.tile([0.051, 0.055, 0.060, 0.100], 2)
    runner = ParallelSimRunner(num_envs=len(patterns) + len(speeds), num_threads=1,
                               stage=3, terrain_mode="curriculum", decimation=decimation)
    try:
        dt = runner.control_dt
        # Exercise both sub-threshold drift and a sustained 30 mm/s creep that
        # has filled the speed window before the robot starts walking again.
        slow_dx = np.repeat([1e-6, 0.030 * dt], len(speeds) // 2)
        active = np.ones(runner.num_envs, bool)
        recovered = np.zeros(len(speeds), bool)
        for tick in range(math.ceil(7.0 / dt)):
            bursts = np.where((tick + phase) % period < moving, 0.03 * dt * period / moving, 0.0)
            walking = speeds * dt if tick >= math.ceil(1.8 / dt) else slow_dx
            _, stalled = runner._update_stage3_progress(
                np.r_[walking, bursts].astype(np.float32), active, preparation_eligible=active,
            )
            assert not stalled.any()
            if 1.8 <= tick * dt < 4.2:
                recovered |= runner.stage3_preparation_grace[:len(speeds)]
            if tick * dt >= 3.0:
                assert not runner.stage3_preparation_grace[len(speeds):].any()
        assert recovered.all(), f"Late recovery at {speeds[~recovered]} m/s"
    finally:
        runner.close()


def test_stage3_recovery_preserves_stall_budget_and_progress_window():
    runner = ParallelSimRunner(
        num_envs=2, num_threads=1, stage=3, terrain_mode="curriculum",
        max_episode_steps=800, enable_auto_recovery=False,
    )
    try:
        stall_window = runner.stage3_stall_window_steps
        stall_budget = stall_window * runner.control_dt
        runner.stage3_progress_steps[:] = stall_window
        runner.stage3_stall_time[:] = stall_budget - runner.control_dt
        runner.stage3_stall_progress[:] = 0.0
        runner.stage3_progress_history[:] = 0.0
        runner.stage3_rolling_progress[:] = 0.0
        runner.stage3_net_progress[:] = 0.0
        runner.stage3_segment_progress[:] = 0.0
        runner.stage3_progress_index[:] = [7, 0]

        _, stalled = runner._update_stage3_progress(
            np.zeros(2), np.array([False, True]), suspended=np.array([True, False])
        )
        np.testing.assert_array_equal(stalled, [False, True])
        assert runner.stage3_stall_time[0] == pytest.approx(stall_budget - runner.control_dt)
        assert runner.stage3_progress_steps[0] == stall_window
        np.testing.assert_array_equal(runner.stage3_progress_index, [7, 1])

        _, stalled = runner._update_stage3_progress(
            np.zeros(2), np.array([True, False]), suspended=np.zeros(2, dtype=bool)
        )
        np.testing.assert_array_equal(stalled, [True, False])
    finally:
        runner.close()


def test_stage3_stall_budget_rearm_requires_full_progress_gate():
    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
        max_episode_steps=800, enable_auto_recovery=False,
    )
    try:
        threshold = np.float32(0.05)
        cases = (
            (np.nextafter(threshold, np.float32(-np.inf)), False),
            (threshold, True),
            (np.nextafter(threshold, np.float32(np.inf)), True),
        )
        elapsed = runner.stage3_progress_window_steps * runner.control_dt
        for speed, rearms in cases:
            runner.stage3_progress_history[:] = 0.0
            runner.stage3_progress_index[:] = 0
            runner.stage3_progress_steps[:] = runner.stage3_progress_window_steps
            runner.stage3_rolling_progress[:] = float(speed) * elapsed
            runner.stage3_stall_progress[:] = 0.0
            runner.stage3_net_progress[:] = 0.025
            runner.stage3_segment_progress[:] = 0.0
            runner.stage3_stall_time[:] = 0.5

            _, stalled = runner._update_stage3_progress(
                np.zeros(1), np.ones(1, dtype=bool)
            )
            assert not stalled[0]
            expected_stall_time = 0.0 if rearms else 0.5 + runner.control_dt
            assert runner.stage3_stall_time[0] == pytest.approx(expected_stall_time)
    finally:
        runner.close()


def test_stage3_slow_flat_crawl_scales_down_progress_gate_and_beats_no_stair_farming():
    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum", randomize_pillars=False,
    )
    try:
        dt = runner.control_dt
        active = np.ones(1, dtype=bool)

        runner.reset()
        for _ in range(40):
            pg_crawl, stalled = runner._update_stage3_progress(
                np.array([0.055 * dt], dtype=np.float32),
                active,
                cmd_vx=np.array([0.2125], dtype=np.float32),
            )
            assert not stalled[0]
        assert pg_crawl[0] < 0.45

        crawl_reward = compute_rewards(
            base_lin_vel=np.array([0.055, 0.0, 0.0], np.float32),
            cmd_lin_vel=np.array([0.2125, 0.0, 0.0], np.float32),
            base_ang_vel=np.zeros(3, np.float32),
            cmd_ang_vel=np.float32(0.0),
            proj_gravity=np.array([0.0, 0.0, -1.0], np.float32),
            joint_torques=np.zeros(8, np.float32),
            joint_vel=np.zeros(8, np.float32),
            joint_pos=compute_reference_gait_targets(0.8, 0.6),
            foot_contact=np.array([0.0, 1.0], np.float32),
            foot_z=np.array([0.022, 0.0], np.float32),
            feet_air_time=np.array([0.0, 0.16], np.float32),
            feet_touchdown=np.array([False, True]),
            foot_vel_xy=np.array([[0.25, 0.0], [0.0, 0.0]], np.float32),
            foot_contact_forces=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]], np.float32),
            foot_pitch=np.array([0.0, -0.04], np.float32),
            root_x=np.float32(1.0),
            root_y=np.float32(0.0),
            root_z=np.float32(0.222),
            prev_root_z=np.float32(0.222),
            progress_gate=pg_crawl[0],
            stage3_preparation_grace=False,
            control_dt=dt,
            delta_root_x=np.float32(0.055 * dt),
            double_support_time=np.float32(0.0),
            standstill_time=np.float32(0.0),
            swing_valid=np.array([True, False]),
            clock_sin=np.float32(0.8),
            clock_cos=np.float32(0.6),
            terrain_mode="curriculum",
            curriculum_stairs_active=True,
            stair_start_x=1.55,
        )["total_reward"]
        assert crawl_reward < 8.0

        runner.reset()
        for _ in range(40):
            pg_fast, _ = runner._update_stage3_progress(
                np.array([0.15 * dt], dtype=np.float32),
                active,
                cmd_vx=np.array([0.2125], dtype=np.float32),
            )
        assert pg_fast[0] == pytest.approx(1.0, abs=1e-6)

        runner.reset()
        for _ in range(40):
            pg_slalom, _ = runner._update_stage3_progress(
                np.array([0.08 * dt], dtype=np.float32),
                active,
                cmd_vx=np.array([0.10], dtype=np.float32),
            )
        assert pg_slalom[0] == pytest.approx(1.0, abs=1e-6)
    finally:
        runner.close()


@pytest.mark.parametrize(
    "pattern",
    [
        ("100_0.051_45_0.0105", [(100, 0.051), (45, 0.0105)]),
        ("95_0.052_16_0.0_80_0.011", [(95, 0.052), (16, 0.0), (80, 0.011)]),
    ],
    ids=lambda item: item[0],
)
def test_stage3_low_creep_above_zero_gate_cannot_rearm_preparation_grace(pattern):
    _, phases = pattern
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum")
    try:
        dt = runner.control_dt
        active = np.ones(1, dtype=bool)
        seq = []
        for count, speed in phases:
            seq.extend([(speed, count)] * count if False else [(speed, speed < 0.025)] * count)
        period = len(seq)
        slow_grace_after_warmup = []
        for tick in range(1200):
            speed, is_slow = seq[tick % period]
            runner._update_stage3_progress(
                np.array([speed * dt], dtype=np.float32),
                active,
                preparation_eligible=active,
            )
            if tick >= 2 * period and is_slow:
                slow_grace_after_warmup.append(bool(runner.stage3_preparation_grace[0]))
        assert runner.stage3_prep_rearm_count[0] <= 4
        assert slow_grace_after_warmup
        assert not any(slow_grace_after_warmup)
    finally:
        runner.close()


def test_stage3_reverse_yaw_terminates_and_pivot_twitch_cannot_rearm_pivot_grace():
    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum", randomize_pillars=False,
    )
    try:
        runner.reset()
        d = runner.datas[0]
        # Moderate slalom yaw (~1.0 rad) stays alive under nav turning.
        d.qpos[:3] = [0.5, 0.0, 0.222]
        d.qpos[3:7] = [math.cos(0.5), 0.0, 0.0, math.sin(0.5)]
        mujoco.mj_forward(runner.model, d)
        runner.update_nav_commands([0])
        _, _, done_ok, _ = runner.step_arrays(np.zeros((1, 8), dtype=np.float32))
        assert not done_ok[0]

        # Reversed heading (yaw = pi) must terminate with yaw even when nav emits a pivot cmd.
        runner.reset()
        d = runner.datas[0]
        d.qpos[:3] = [0.5, 0.0, 0.222]
        d.qpos[3:7] = [0.0, 0.0, 0.0, 1.0]
        mujoco.mj_forward(runner.model, d)
        runner.update_nav_commands([0])
        _, _, done_rev, info_rev = runner.step_arrays(np.zeros((1, 8), dtype=np.float32))
        assert done_rev[0]
        assert info_rev["primary_terminal_reason"][0] == "yaw"

        # A small twitch after a prior rearm + slow stall cannot re-arm pivot grace.
        runner.reset()
        dt = runner.control_dt
        active = np.ones(1, dtype=bool)
        # Earn one legitimate fast burst first so stage3_prep_rearm_count > 0.
        for _ in range(25):
            runner._update_stage3_progress(
                np.array([0.08 * dt], dtype=np.float32),
                active,
                preparation_eligible=active,
            )
        assert runner.stage3_prep_rearm_count[0] >= 1
        # Pause below 0.025 m/s so pause lockout engages, and burn pivot grace to 0.
        for _ in range(int(math.ceil(1.2 / dt))):
            runner._update_stage3_progress(
                np.array([0.0], dtype=np.float32),
                active,
                verified_pivot=active,
            )
        assert runner.stage3_pivot_remaining[0] == 0.0
        # Brief 25mm twitch at high speed while still paused must not rearm pivot grace.
        for _ in range(15):
            runner._update_stage3_progress(
                np.array([0.15 * dt], dtype=np.float32),
                active,
                preparation_eligible=active,
                verified_pivot=np.zeros(1, dtype=bool),
            )
        assert runner.stage3_pivot_remaining[0] == 0.0
    finally:
        runner.close()
