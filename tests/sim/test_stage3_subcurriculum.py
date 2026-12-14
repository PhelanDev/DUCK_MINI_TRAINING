"""Stage 3 height advances require evidence from each relevant start cohort."""

import sys

import mujoco
import pytest
import torch

from tools.train import train_ppo as ppo


def cohorts(episodes=50, success_rate=0.8):
    return {name: dict(episodes=episodes, success_rate=success_rate)
            for name in ("transfer", "tread_step1", "tread_step2", "full")}


def test_heights_advance_one_level_and_stop_at_ten_mm():
    assert ppo.STAGE3_SUBCURRICULUM_HEIGHTS == (0.004, 0.006, 0.008, 0.010)
    height = 0.004
    for expected in (0.006, 0.008, 0.010, 0.010):
        height = ppo.next_stage3_subcurriculum_height(height, cohorts())
        assert height == expected


@pytest.mark.parametrize("height,threshold,next_height", [(0.004, 0.60, 0.006),
                                                         (0.006, 0.70, 0.008),
                                                         (0.008, 0.70, 0.010)])
@pytest.mark.parametrize("name", ["transfer", "tread_step1", "tread_step2"])
def test_each_practice_cohort_needs_fifty_attempts_and_strict_success(
    height, threshold, next_height, name,
):
    records = cohorts()
    records[name]["episodes"] = 49
    assert ppo.next_stage3_subcurriculum_height(height, records) == height
    records[name].update(episodes=50, success_rate=threshold)
    assert ppo.next_stage3_subcurriculum_height(height, records) == height
    records[name]["success_rate"] = threshold + 0.01
    assert ppo.next_stage3_subcurriculum_height(height, records) == next_height
    del records[name]
    assert ppo.next_stage3_subcurriculum_height(height, records) == height


@pytest.mark.parametrize("full", [{}, dict(episodes=49, success_rate=1.0),
                                  dict(episodes=50, success_rate=0.02),
                                  dict(episodes=50, success_rate=0.70)])
def test_short_drills_cannot_unlock_ten_mm_without_full_course_progress(full):
    records = cohorts()
    records["full"] = full
    assert ppo.next_stage3_subcurriculum_height(0.004, records) == 0.006
    assert ppo.next_stage3_subcurriculum_height(0.006, records) == 0.008
    assert ppo.next_stage3_subcurriculum_height(0.008, records) == 0.008
    records["full"] = dict(episodes=50, success_rate=0.71)
    assert ppo.next_stage3_subcurriculum_height(0.008, records) == 0.010


@pytest.mark.parametrize("height", [0.004, 0.006, 0.008, 0.010])
def test_missing_cohorts_do_not_advance(height):
    assert ppo.next_stage3_subcurriculum_height(height, {}) == height


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_success_rate_cannot_advance(invalid):
    records = cohorts()
    records["transfer"]["success_rate"] = invalid
    assert ppo.next_stage3_subcurriculum_height(0.004, records) == 0.004


@pytest.mark.parametrize("args,enabled", [([], None), (["--stage3-subcurriculum"], True),
                                        (["--no-stage3-subcurriculum"], False)])
def test_cli_preserves_subcurriculum_inheritance(monkeypatch, args, enabled):
    captured = []
    monkeypatch.setattr(ppo, "train_ppo", lambda **kwargs: captured.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["train_ppo.py", *args])
    ppo.main()
    assert captured[-1]["stage3_subcurriculum"] is enabled


def test_training_advances_resets_and_resumes_height(monkeypatch, tmp_path):
    original = ppo.ParallelSimRunner
    runners = []

    class Runner(original):
        def __init__(self, *args, **kwargs):
            self.reset_heights = []
            super().__init__(*args, **kwargs)
            self.reset_heights.clear()
            runners.append(self)

        def reset(self, *args, **kwargs):
            obs = super().reset(*args, **kwargs)
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_1")
            self.reset_heights.append(self.model.geom_pos[gid, 2] + self.model.geom_size[gid, 2])
            assert all(not records for records in self.completed_stage3_cohorts.values())
            assert not self.completed_episode_outcomes
            assert not self.episode_steps.any()
            return obs

        def step_arrays(self, actions):
            result = super().step_arrays(actions)
            # One rollout supplies enough completed attempts at this height.
            for records in self.completed_stage3_cohorts.values():
                records.extend(dict(distance_x=3.7, terminal_x=3.7, success=True, tilt=False)
                               for _ in range(50))
            return result

    monkeypatch.setattr(ppo, "ParallelSimRunner", Runner)
    options = dict(num_envs=1, rollout_steps=1, max_iterations=4, dry_run=True,
                   stage3_subcurriculum=True, start_stage=3, device="cpu", verbose=False,
                   randomize_pillars=True, symmetry_coef=0, save_path=tmp_path / "height.pt")
    result = ppo.train_ppo(**options)
    assert result["metrics"]["stage3_stair_height"] == 0.010
    assert runners[0].reset_heights == pytest.approx([0.004, 0.006, 0.008, 0.010])
    checkpoint = torch.load(options["save_path"], map_location="cpu", weights_only=False)
    assert checkpoint["stage3_stair_height"] == 0.010

    # Resume at an intermediate level with no new evidence: old cohorts cannot
    # immediately advance the restored height.
    checkpoint["stage3_stair_height"] = 0.006
    torch.save(checkpoint, options["save_path"])
    monkeypatch.setattr(Runner, "step_arrays", original.step_arrays)
    result = ppo.train_ppo(**dict(options, max_iterations=1, resume=True,
                                stage3_subcurriculum=None))
    assert result["metrics"]["stage3_stair_height"] == 0.006
    assert runners[-1].reset_heights == pytest.approx([0.006])
    assert all(row["episodes"] == 0 for row in result["metrics"]["stage3_cohorts"].values())

    opt_out = dict(options, max_iterations=1, resume=True, stage3_subcurriculum=False,
                   stage3_mixed_spawn=False)
    for height in (0.004, 0.006, 0.008):
        checkpoint["stage3_stair_height"] = height
        torch.save(checkpoint, options["save_path"])
        with pytest.raises(ValueError, match="would discard the active checkpoint stage3_stair_height"):
            ppo.train_ppo(**opt_out)

    checkpoint["stage3_stair_height"] = 0.010
    torch.save(checkpoint, options["save_path"])
    assert ppo.train_ppo(**opt_out)["success"]
    assert runners[-1].reset_heights == pytest.approx([0.010])
    checkpoint = torch.load(options["save_path"], map_location="cpu", weights_only=False)
    assert checkpoint["stage3_subcurriculum"] is False
    assert checkpoint["stage3_stair_height"] is None


@pytest.mark.parametrize("start_stage,rollout_height,next_height", [(2, None, 0.004), (3, 0.004, 0.006)])
def test_promoted_checkpoint_has_fresh_stage3_cohort_metrics(
    monkeypatch, tmp_path, start_stage, rollout_height, next_height,
):
    original = ppo.ParallelSimRunner

    class Runner(original):
        def step_arrays(self, actions):
            result = super().step_arrays(actions)
            for records in self.completed_stage3_cohorts.values():
                records.extend(
                    dict(distance_x=3.7, terminal_x=3.7, success=i < 40, tilt=False,
                         terminal_reason="goal" if i < 40 else "stall", episode_length=200)
                    for i in range(50)
                )
            return result

    monkeypatch.setattr(ppo, "ParallelSimRunner", Runner)
    monkeypatch.setattr(ppo, "next_stage", lambda **kwargs: (3, 0))
    save_path = tmp_path / "promoted.pt"
    result = ppo.train_ppo(
        num_envs=1, rollout_steps=1, max_iterations=1, dry_run=True,
        stage3_subcurriculum=True, start_stage=start_stage, device="cpu", verbose=False,
        randomize_pillars=True, symmetry_coef=0, save_path=save_path,
    )

    checkpoint = torch.load(save_path, map_location="cpu", weights_only=False)
    latest = torch.load(result["latest_checkpoint_path"], map_location="cpu", weights_only=False)
    assert checkpoint["stage3_stair_height"] == latest["stage3_stair_height"] == next_height
    names = {"full", "approach", "transfer", "tread_step1", "tread_step2"}
    for metrics in (result["metrics"], checkpoint["metrics"], latest["metrics"]):
        assert set(metrics["stage3_cohorts"]) == names | {"tread"}
        assert set(metrics["stage3_cohort_stats"]) == names
        assert metrics["rollout_stair_height"] == rollout_height
        assert metrics["stage3_stair_height"] == next_height
        assert all(record["episodes"] == 0 for record in metrics["stage3_cohorts"].values())
        assert all(stats["episodes"] == 0 for stats in metrics["stage3_cohort_stats"].values())
        assert all(stats["stall_rate"] == 0.0 for stats in metrics["stage3_cohort_stats"].values())
        assert all(
            count == 0
            for stats in metrics["stage3_cohort_stats"].values()
            for count in stats["terminal_reason_counts"].values()
        )


def test_training_height_survives_randomized_pillar_reset(monkeypatch, tmp_path):
    original = ppo.ParallelSimRunner.reset
    heights = []

    def reset(self, *args, **kwargs):
        obs = original(self, *args, **kwargs)
        if self.stair_step_h is not None:
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_1")
            heights.append(self.model.geom_pos[gid, 2] + self.model.geom_size[gid, 2])
        return obs

    monkeypatch.setattr(ppo.ParallelSimRunner, "reset", reset)
    ppo.train_ppo(num_envs=1, rollout_steps=1, max_iterations=1, dry_run=True,
                  stage3_subcurriculum=True, start_stage=3, randomize_pillars=True,
                  device="cpu", verbose=False, symmetry_coef=0, save_path=tmp_path / "pillars.pt")
    assert heights == pytest.approx([0.004, 0.004])


@pytest.mark.parametrize("start_stage,terrain,enabled,expected", [
    (2, "curriculum", True, 0.004), (3, "curriculum", False, 0.010),
    (3, "curriculum", None, 0.010),
    (3, "flat", True, None),
])
def test_subcurriculum_applies_only_to_enabled_curriculum_stage3(
    monkeypatch, tmp_path, start_stage, terrain, enabled, expected,
):
    calls = []
    original = ppo.ParallelSimRunner.set_stage

    def set_stage(self, stage, *args, **kwargs):
        calls.append((stage, kwargs.get("stair_step_h")))
        return original(self, stage, *args, **kwargs)

    monkeypatch.setattr(ppo.ParallelSimRunner, "set_stage", set_stage)
    monkeypatch.setattr(ppo, "next_stage", lambda **kw: (3, 0))
    result = ppo.train_ppo(num_envs=1, rollout_steps=1, max_iterations=1, dry_run=True,
                           start_stage=start_stage, terrain_mode=terrain,
                           stage3_subcurriculum=enabled, device="cpu", verbose=False,
                           symmetry_coef=0, save_path=tmp_path / "stage.pt")
    if expected == 0.004:
        assert (3, expected) in calls
    else:
        assert all(height is None for _, height in calls)
    if enabled and terrain == "curriculum":
        assert result["metrics"]["stage3_stair_height"] == expected


@pytest.mark.parametrize("mode", ["dry_run", "stand_first"])
def test_eval_protocol_tracks_rollout_stage_when_eval_is_skipped(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(ppo, "next_stage", lambda **kw: (3, 0))
    save_path = tmp_path / f"{mode}.pt"
    result = ppo.train_ppo(
        num_envs=1,
        rollout_steps=1,
        max_iterations=2,
        start_stage=2,
        terrain_mode="curriculum",
        dry_run=(mode == "dry_run"),
        stand_first=(mode == "stand_first"),
        device="cpu",
        verbose=False,
        symmetry_coef=0,
        save_path=save_path,
    )
    checkpoint = torch.load(save_path, map_location="cpu", weights_only=False)
    for payload in (result, checkpoint):
        assert payload["metrics"]["evaluation_stage"] == 3
        assert payload["metrics"]["evaluation_protocol"]["version"] == 15
        assert payload["metrics"]["evaluation_protocol"]["max_steps"] == ppo.deterministic_eval_horizon(3, "curriculum")
        assert payload["metrics"]["evaluation_protocol"]["goal_xy"] == list(ppo.stage_goal_xy(3))
        assert payload["metrics"]["evaluation_protocol"]["stair_approach_lead_m"] == ppo.STAGE3_STAIR_APPROACH_LEAD_M
    assert checkpoint["evaluation_protocol"]["version"] == 15
    assert checkpoint["evaluation_protocol"]["max_steps"] == ppo.deterministic_eval_horizon(3, "curriculum")
    assert checkpoint["evaluation_protocol"]["goal_xy"] == list(ppo.stage_goal_xy(3))
    assert checkpoint["best_selection"] is None

