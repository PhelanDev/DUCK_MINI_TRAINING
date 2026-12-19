"""Tests for pillar randomization guaranteeing spawn clearance and passable gaps across 16-pillar maps."""

from pathlib import Path
import sys
import mujoco
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sim.env.terrain_curriculum import ALL_PILLAR_NAMES, apply_stage, randomize_pillars

XML_V2 = Path(__file__).resolve().parents[2] / "src" / "robot" / "cyberduck_v2.xml"


@pytest.mark.parametrize("stage", [2, 3])
@pytest.mark.parametrize("seed", [0, 1, 234])
@pytest.mark.parametrize("num_envs", [1, 2])
def test_randomized_reset_collision_bounds_match_pillar_geometry(stage, seed, num_envs):
    """Batch resets must not miss a real pillar/head overlap until the next iteration."""
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=stage, terrain_mode="curriculum", num_envs=num_envs, num_threads=1,
        randomize_pillars=True, pillar_density=0.90, pillar_jitter=0.06,
    )
    try:
        runner.rng = np.random.default_rng(seed)
        runner.reset()
        model, data = runner.model, runner.datas[0]
        head_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")
        head_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == head_id
                      and (model.geom_contype[g] or model.geom_conaffinity[g])]
        overlaps = 0
        for name in ("pillar_l3_left", "pillar_l3_right"):
            pillar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if model.geom_pos[pillar, 2] <= 0.0:
                continue
            px, py = model.geom_pos[pillar, :2]
            data.qpos[:3] = [px - 0.1215, py - 0.04, 0.202]
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            data.qpos[7:15] = runner.cfg.nominal_qpos
            mujoco.mj_forward(model, data)
            contact_pairs = {frozenset((int(c.geom1), int(c.geom2))) for c in data.contact}
            for head_geom in head_geoms:
                # Direct narrow-phase distance is independent of the cached BVH traversal.
                if mujoco.mj_geomDistance(model, data, pillar, head_geom, 1.0, None) < -1e-4:
                    overlaps += 1
                    assert frozenset((pillar, head_geom)) in contact_pairs
        assert overlaps > 0, "Probe must exercise a genuine collision, not an empty scene"
    finally:
        runner.close()


def test_randomize_pillars_respects_spawn_and_gap_safety():
    model = mujoco.MjModel.from_xml_path(str(XML_V2))
    apply_stage(model, stage=2)
    rng = np.random.default_rng(123)

    active = randomize_pillars(model, stage=2, rng=rng, density_rho=0.7, jitter_xy=0.08)
    assert len(active) >= 1
    for name in active:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        px, py, pz = model.geom_pos[gid]
        assert pz > 0.0
        assert np.hypot(px, py) >= 0.30

    # Paired L1/L3/L5 pillars when both active must preserve passable gap >= 0.22m
    l1_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l1_left")
    l1_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l1_right")
    if model.geom_pos[l1_l, 2] > 0 and model.geom_pos[l1_r, 2] > 0:
        surface_gap = abs(model.geom_pos[l1_l, 1] - model.geom_pos[l1_r, 1]) - (
            model.geom_size[l1_l, 0] + model.geom_size[l1_r, 0]
        )
        assert surface_gap >= 0.22


def test_randomize_pillars_multiple_seeds_and_corridor_bounds():
    """Verify bounds, clearance, and gap across active obstacle stages (Stage 2 and Stage 3)."""
    model = mujoco.MjModel.from_xml_path(str(XML_V2))

    for seed in range(50):
        rng = np.random.default_rng(seed)
        stage = 2 if (seed % 2 == 0) else 3
        active = randomize_pillars(
            model,
            stage=stage,
            rng=rng,
            density_rho=0.6,
            jitter_xy=0.08,
            min_spawn_dist=0.30,
            min_gap_width=0.22,
        )

        max_expected = 16 if stage == 2 else 8
        assert 1 <= len(active) <= max_expected

        for name in active:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            px, py, pz = model.geom_pos[gid]
            assert pz > 0.0
            assert abs(py) <= 1.05 + 1e-6
            assert np.hypot(px, py) >= 0.30 - 1e-6

        for name in ALL_PILLAR_NAMES:
            if name not in active:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                assert model.geom_pos[gid, 2] == -0.60

        for l_name, r_name in [
            ("pillar_l1_left", "pillar_l1_right"),
            ("pillar_l3_left", "pillar_l3_right"),
            ("pillar_l5_left", "pillar_l5_right"),
        ]:
            gid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, l_name)
            gid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, r_name)
            if l_name in active and r_name in active:
                surface_gap = abs(model.geom_pos[gid_l, 1] - model.geom_pos[gid_r, 1]) - (
                    model.geom_size[gid_l, 0] + model.geom_size[gid_r, 0]
                )
                assert surface_gap >= 0.22 - 1e-6


def test_randomize_pillars_stage3_preserves_center_side_clearance():
    model = mujoco.MjModel.from_xml_path(str(XML_V2))
    center_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l2_center")
    left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_left")
    right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_right")

    for seed in range(50):
        active = randomize_pillars(
            model,
            stage=3,
            rng=np.random.default_rng(seed),
            density_rho=0.90,
            jitter_xy=0.06,
        )

        for name in active:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            px, py, pz = model.geom_pos[gid]
            assert pz > 0
            assert abs(py) <= 1.05 + 1e-6
            assert np.hypot(px, py) >= 0.30 - 1e-6

        px_c, py_c, pz_c = model.geom_pos[center_id]
        px_l, py_l, pz_l = model.geom_pos[left_id]
        px_r, py_r, pz_r = model.geom_pos[right_id]
        r_c = model.geom_size[center_id, 0]
        r_l = model.geom_size[left_id, 0]
        r_r = model.geom_size[right_id, 0]

        if pz_c > 0 and pz_l > 0:
            assert abs(py_l - py_c) - (r_l + r_c) >= 0.12 - 1e-6
            assert py_l > py_c
        if pz_c > 0 and pz_r > 0:
            assert abs(py_c - py_r) - (r_c + r_r) >= 0.12 - 1e-6
            assert py_r < py_c


def test_stage3_pillar_l3_preserves_central_stair_gate():
    from sim.env.terrain_curriculum import apply_stage

    model = mujoco.MjModel.from_xml_path(str(XML_V2))
    apply_stage(model, stage=3)
    s1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_1")
    left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_left")
    right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_right")
    assert float(model.geom_pos[s1_id, 0] - model.geom_size[s1_id, 0]) == pytest.approx(1.70, abs=1e-4)
    assert float(model.geom_pos[left_id, 1]) >= 0.36 - 1e-6
    assert float(model.geom_pos[right_id, 1]) <= -0.36 + 1e-6

    for seed in range(50):
        randomize_pillars(model, stage=3, rng=np.random.default_rng(seed), density_rho=0.90, jitter_xy=0.06)
        if float(model.geom_pos[left_id, 2]) > 0.0:
            assert float(model.geom_pos[left_id, 1]) >= 0.36 - 1e-6
        if float(model.geom_pos[right_id, 2]) > 0.0:
            assert float(model.geom_pos[right_id, 1]) <= -0.36 + 1e-6


def test_randomize_pillars_stage0_or_density0_noop():
    """Verify Stage 0 (0 pillars) returns empty and density_rho <= 0 preserves all Stage 2 pillars."""
    model = mujoco.MjModel.from_xml_path(str(XML_V2))
    rng = np.random.default_rng(42)

    active_s0 = randomize_pillars(model, stage=0, rng=rng, density_rho=0.8)
    assert active_s0 == []
    for name in ALL_PILLAR_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert model.geom_pos[gid, 2] == -0.60

    active_d0 = randomize_pillars(model, stage=2, rng=rng, density_rho=0.0)
    assert len(active_d0) == 16
    for name in active_d0:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert model.geom_pos[gid, 2] == 0.28


def test_runner_randomize_pillars_changes_positions_when_enabled():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path=str(XML_V2),
        num_envs=2,
        num_threads=1,
        stage=2,
        terrain_mode="curriculum",
        randomize_pillars=True,
        pillar_density=0.85,
        pillar_jitter_xy=0.06,
    )
    try:
        gid = runner.obstacle_geom_ids[0]
        pos_a = runner.model.geom_pos[gid].copy()
        runner.reset()
        pos_b = runner.model.geom_pos[gid].copy()
        assert not np.allclose(pos_a, pos_b)
    finally:
        runner.close()


def test_runner_randomize_pillars_false_preserves_exact_positions():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path=str(XML_V2),
        num_envs=2,
        num_threads=1,
        stage=2,
        terrain_mode="curriculum",
        randomize_pillars=False,
    )
    try:
        orig_positions = runner.model.geom_pos.copy()
        runner.reset()
        assert np.array_equal(runner.model.geom_pos, orig_positions)
    finally:
        runner.close()


def test_runner_compute_d_min_filters_submerged_pillars():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        num_threads=1,
        stage=2,
        terrain_mode="curriculum",
        randomize_pillars=False,
    )
    try:
        assert runner.obs_dim == 37
        actions = np.zeros((2, runner.action_dim), dtype=np.float32)
        runner.step(actions)
        assert np.all(runner.d_min > 0.0)
        assert np.all(runner.prev_d_min > 0.0)

        d_val = runner._compute_d_min(0)
        assert d_val is not None

        for gid in runner.obstacle_geom_ids:
            runner.model.geom_pos[gid, 2] = -0.60

        assert runner._compute_d_min(0) is None
        assert runner._compute_d_min() is None

        obs2, rewards2, dones2, infos2 = runner.step(actions)
        assert np.all(runner.d_min == 0.0)
        assert np.all(runner.prev_d_min == 0.0)
        assert np.all(runner.d_min_dot == 0.0)
        assert not np.isnan(rewards2).any()

        runner.d_min[:] = 99.0
        runner.prev_d_min[:] = 99.0
        runner.d_min_dot[:] = 99.0

        runner.reset_env(0)
        assert runner.d_min[0] == 0.0
        assert runner.prev_d_min[0] == 0.0
        assert runner.d_min_dot[0] == 0.0
    finally:
        runner.close()


def test_train_ppo_smoke_with_randomize_pillars(tmp_path):
    from tools.train.train_ppo import train_ppo

    res = train_ppo(
        model_path=str(XML_V2),
        num_envs=2,
        rollout_steps=4,
        max_iterations=1,
        dry_run=True,
        save_path=tmp_path / "smoke_ppo.pt",
        start_stage=2,
        terrain_mode="curriculum",
        randomize_pillars=True,
        pillar_density=0.85,
        pillar_jitter=0.06,
        verbose=False,
    )
    assert res["success"] is True


@pytest.fixture
def ppo_reset_probe(monkeypatch, tmp_path):
    """Record full-reset observation handoffs without replacing simulator behavior."""
    from types import SimpleNamespace
    import tools.train.train_ppo as ppo

    events = []
    pillar_calls = []

    class ProbeRunner(ppo.ParallelSimRunner):
        def __init__(self, *args, **kwargs):
            self.recording = False
            self.in_full_reset = False
            self.steps_seen = 0
            super().__init__(*args, **kwargs)
            self.recording = True

        def reset(self, *args, **kwargs):
            self.in_full_reset = True
            try:
                obs = super().reset(*args, **kwargs)
            finally:
                self.in_full_reset = False
            if self.recording:
                events.append(("reset", self.steps_seen, obs.copy()))
            return obs

        def randomize_stage_pillars(self):
            if self.recording:
                pillar_calls.append((self.steps_seen, self.in_full_reset))
            return super().randomize_stage_pillars()

        def get_privileged_obs(self, *args, **kwargs):
            obs = super().get_privileged_obs(*args, **kwargs)
            if self.recording:
                events.append(("critic_raw", None, obs.copy()))
            return obs

        def step_arrays(self, actions):
            self.steps_seen += 1
            return super().step_arrays(actions)

        def set_stage(self, stage):
            super().set_stage(stage)
            if self.recording:
                events.append(("set_stage", stage, None))

    class ProbeRMS(ppo.RunningMeanStd):
        def update(self, obs):
            events.append(("actor_update" if self.shape == (37,) else "critic_update", None, obs.copy()))
            return super().update(obs)

        def normalize(self, obs):
            result = super().normalize(obs)
            events.append(("actor_norm" if self.shape == (37,) else "critic_norm", None, result.copy()))
            return result

    original_action_and_value = ppo.ActorCritic.get_action_and_value

    def record_rollout(self, obs, *args, **kwargs):
        if kwargs.get("return_pre_tanh"):
            events.append(("rollout", obs.detach().cpu().numpy().copy(),
                           kwargs["critic_obs"].detach().cpu().numpy().copy()))
        return original_action_and_value(self, obs, *args, **kwargs)

    monkeypatch.setattr(ppo, "ParallelSimRunner", ProbeRunner)
    monkeypatch.setattr(ppo, "RunningMeanStd", ProbeRMS)
    monkeypatch.setattr(ppo.ActorCritic, "get_action_and_value", record_rollout)
    monkeypatch.setattr(ppo, "next_stage", lambda **kw: (kw["stage"], 0))

    def run(**kwargs):
        options = dict(num_envs=1, rollout_steps=1, max_iterations=1, dry_run=True,
                       save_path=tmp_path / "lifecycle_ppo.pt", start_stage=2,
                       terrain_mode="curriculum", randomize_pillars=True,
                       symmetry_coef=0.0, verbose=False, device="cpu")
        options.update(kwargs)
        return ppo.train_ppo(**options)

    return SimpleNamespace(run=run, events=events, pillar_calls=pillar_calls)


def _assert_reset_observations_rebuilt(events):
    for index, event in enumerate(events):
        if event[0] != "reset":
            continue
        handoff = events[index:index + 6]
        assert [item[0] for item in handoff] == [
            "reset", "critic_raw", "actor_update", "critic_update", "actor_norm", "critic_norm",
        ]
        np.testing.assert_array_equal(handoff[0][2], handoff[2][2])
        np.testing.assert_array_equal(handoff[1][2], handoff[3][2])
        if index + 6 < len(events) and events[index + 6][0] == "rollout":
            np.testing.assert_array_equal(events[index + 6][1], handoff[4][2])
            np.testing.assert_array_equal(events[index + 6][2], handoff[5][2])


@pytest.mark.parametrize("iterations,enabled,stage,expected_resets", [
    (1, True, 2, [0]),
    (20, True, 2, [0]),
    (21, True, 2, [0, 20]),
    (41, True, 2, [0, 20, 40]),
    (21, False, 2, [0]),
    (21, True, 0, [0]),
])
def test_train_ppo_pillar_reset_cadence(ppo_reset_probe, monkeypatch, iterations, enabled, stage, expected_resets):
    import tools.train.train_ppo as ppo

    monkeypatch.setattr(ppo, "effective_pillar_refresh_interval", lambda requested, *_: int(requested))
    probe = ppo_reset_probe
    probe.run(max_iterations=iterations, randomize_pillars=enabled, start_stage=stage)
    assert [event[1] for event in probe.events if event[0] == "reset"] == expected_resets
    assert all(in_reset for _, in_reset in probe.pillar_calls), "Pillars moved outside a full reset"
    _assert_reset_observations_rebuilt(probe.events)


def test_train_ppo_pillar_reset_cadence_is_relative_to_resume(ppo_reset_probe, monkeypatch):
    import tools.train.train_ppo as ppo

    monkeypatch.setattr(ppo, "effective_pillar_refresh_interval", lambda requested, *_: int(requested))
    probe = ppo_reset_probe
    probe.run(max_iterations=6)
    probe.events.clear()
    probe.pillar_calls.clear()
    result = probe.run(max_iterations=21, resume=True)
    assert result["iterations"] == 27
    assert [event[1] for event in probe.events if event[0] == "reset"] == [0, 20]
    assert all(in_reset for _, in_reset in probe.pillar_calls)
    _assert_reset_observations_rebuilt(probe.events)


@pytest.mark.parametrize("interval", [1, 3])
def test_train_ppo_custom_pillar_reset_cadence_survives_resume(ppo_reset_probe, monkeypatch, interval):
    import tools.train.train_ppo as ppo

    monkeypatch.setattr(ppo, "effective_pillar_refresh_interval", lambda requested, *_: int(requested))
    probe = ppo_reset_probe
    probe.run(max_iterations=2)
    probe.events.clear()
    probe.pillar_calls.clear()
    probe.run(max_iterations=7, resume=True, pillar_refresh_interval=interval)
    assert [event[1] for event in probe.events if event[0] == "reset"] == list(range(0, 7, interval))
    assert all(in_reset for _, in_reset in probe.pillar_calls)
    _assert_reset_observations_rebuilt(probe.events)


@pytest.mark.parametrize("fail", [False, True])
def test_deterministic_stage3_pillars_repeat_and_restore_even_on_failure(monkeypatch, fail):
    import tools.train.train_ppo as ppo

    runner = ppo.ParallelSimRunner(model_path=str(XML_V2), num_envs=1, stage=3, terrain_mode="curriculum",
                                   randomize_pillars=True, pillar_density=0.65, pillar_jitter_xy=0.025)
    try:
        ppo.apply_stage(runner.model, 3)
        nominal = runner.model.geom_pos.copy()
        original_rng, original_friction = runner.rng, runner.friction_range
        layouts, enabled = [], []
        original_reset = runner.reset

        def reset():
            obs = original_reset()
            enabled.append(runner.randomize_pillars_enabled)
            layouts.append(runner.model.geom_pos.copy())
            return obs

        def step(actions):
            if fail and len(layouts) == 2:
                raise RuntimeError("evaluation failed on randomized layout")
            return np.zeros((1, 37)), np.ones(1), np.ones(1, dtype=bool), {
                "terminal_distances_x": np.array([ppo.stage_goal_xy(3)[0]]),
                "time_outs": np.ones(1, dtype=bool), "goal_reached": np.ones(1, dtype=bool)}

        monkeypatch.setattr(runner, "reset", reset)
        monkeypatch.setattr(runner, "step_arrays", step)
        model = ppo.ActorCritic(obs_dim=37, action_dim=8, hidden_dim=16)
        options = dict(model=model, obs_rms=ppo.RunningMeanStd(37), model_path=XML_V2,
                       stage=3, max_steps=2, eval_runner=runner, return_details=True,
                       randomize_pillars=True, pillar_density=0.8, pillar_jitter=0.04)
        if fail:
            with pytest.raises(RuntimeError, match="evaluation failed"):
                ppo.evaluate_deterministic_rollout(**options)
            assert enabled == [False, True]
        else:
            first = ppo.evaluate_deterministic_rollout(**options)
            second = ppo.evaluate_deterministic_rollout(**options)
            assert first == second
            assert first[2] == {"det_survival_rate": 1.0, "det_success_rate": 1.0}
            assert enabled == [False, True, True] * 2
            for left, right in zip(layouts[:3], layouts[3:]):
                np.testing.assert_array_equal(left, right)
            np.testing.assert_array_equal(layouts[0], nominal)
            assert not np.array_equal(layouts[1], nominal)
            assert not np.array_equal(layouts[1], layouts[2])
        assert runner.randomize_pillars_enabled is True
        assert runner.pillar_density == 0.65 and runner.pillar_jitter_xy == 0.025
        assert runner.rng is original_rng and runner.friction_range == original_friction and model.training
        np.testing.assert_array_equal(runner.model.geom_pos, nominal)
    finally:
        runner.close()


def test_train_ppo_pillar_stage_promotion_resets_and_rebuilds(ppo_reset_probe, monkeypatch):
    import tools.train.train_ppo as ppo

    probe = ppo_reset_probe
    monkeypatch.setattr(ppo, "next_stage", lambda **kw: (2, 0))
    probe.run(start_stage=1, max_iterations=2)
    promotion_index = next(i for i, event in enumerate(probe.events) if event[0] == "set_stage")
    assert probe.events[promotion_index + 1][0] == "reset"
    assert [event[1] for event in probe.events if event[0] == "reset"] == [0, 1]
    assert all(in_reset for _, in_reset in probe.pillar_calls)
    _assert_reset_observations_rebuilt(probe.events)
