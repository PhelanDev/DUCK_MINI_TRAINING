"""Tests for foot clearance reward and stumble penalty."""

from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sim.env.env_config import compute_foot_clearance_and_stumble, compute_rewards
from sim.env.run_parallel_sim import DuckParallelSim


def test_stance_foot_zero_clearance_penalty():
    """Verify that stance foot (force >= 1.0 N) receives zero clearance penalty even if height is 0."""
    foot_z = np.array([0.0, 0.0], dtype=np.float32)
    foot_vel_xy = np.zeros((2, 2), dtype=np.float32)
    # Stance force: Fz = 3.0 N (> 1.0 N)
    forces = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]], dtype=np.float32)

    rew_clearance, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=foot_vel_xy,
        foot_contact_forces=forces,
        target_height=0.06,
    )
    assert rew_clearance == 0.0
    assert pen_stumble == 0.0


def test_swing_dragging_penalized_more_than_lifted():
    """Verify that dragging foot during swing is penalized more than foot at target height."""
    # Foot 0 is in swing (force = 0), foot 1 is stance (force = 3.0)
    forces = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], dtype=np.float32)
    vel = np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.float32)

    # Case A: foot 0 at target height 0.06 m
    z_lifted = np.array([0.06, 0.0], dtype=np.float32)
    rew_lifted, _ = compute_foot_clearance_and_stumble(
        foot_z=z_lifted,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
        target_height=0.06,
    )

    # Case B: foot 0 dragging on ground (z = 0.0 m)
    z_drag = np.array([0.0, 0.0], dtype=np.float32)
    rew_drag, _ = compute_foot_clearance_and_stumble(
        foot_z=z_drag,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
        target_height=0.06,
    )

    assert pytest.approx(rew_lifted, abs=1e-6) == 0.0
    assert rew_drag < 0.0
    assert rew_drag < rew_lifted  # Dragging is strictly more negative


def test_stumble_triggers_on_lateral_force():
    """Verify stumble penalty triggers on high lateral impact force (f_xy > 2 * |fz| and f_xy > 2.0 N)."""
    foot_z = np.array([0.02, 0.0], dtype=np.float32)
    vel = np.zeros((2, 2), dtype=np.float32)
    # Foot 0 has lateral force Fx = 5.0, Fz = 1.0 (5.0 > 2.0 and 5.0 > 2.0 * 1.0)
    forces = np.array([[5.0, 0.0, 1.0], [0.0, 0.0, 3.0]], dtype=np.float32)

    _, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
    )
    assert pytest.approx(pen_stumble) == -1.0


def test_no_stumble_on_small_noise():
    """Verify stumble penalty does NOT trigger on small noise (f_xy <= 2.0 N)."""
    foot_z = np.array([0.02, 0.0], dtype=np.float32)
    vel = np.zeros((2, 2), dtype=np.float32)
    # Foot 0: Fx = 1.5 N, Fz = 0.1 N (1.5 > 2 * 0.1, but 1.5 <= 2.0 N threshold)
    forces = np.array([[1.5, 0.0, 0.1], [0.0, 0.0, 3.0]], dtype=np.float32)

    _, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
    )
    assert pen_stumble == 0.0


def test_vectorized_shapes():
    """Verify batched inputs of shape (N, 2, ...) produce output tensors of shape (N,)."""
    N = 4
    foot_z = np.zeros((N, 2), dtype=np.float32)
    vel = np.ones((N, 2, 2), dtype=np.float32) * 0.2
    forces = np.zeros((N, 2, 3), dtype=np.float32)
    # Env 0 has stumble on left foot
    forces[0, 0] = [4.0, 0.0, 0.5]

    rew_clearance, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
    )
    assert isinstance(rew_clearance, np.ndarray)
    assert isinstance(pen_stumble, np.ndarray)
    assert rew_clearance.shape == (N,)
    assert pen_stumble.shape == (N,)
    assert pen_stumble[0] == -1.0
    assert pen_stumble[1] == 0.0


def test_parallel_sim_extracts_foot_dynamics():
    """Verify DuckParallelSim extracts foot z, vel, and forces, providing rew_foot_clearance and pen_stumble in infos."""
    sim = DuckParallelSim(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        decimation=1,
    )
    sim.reset()
    actions = np.zeros((2, 8), dtype=np.float32)
    _, _, _, infos = sim.step(actions)

    for info in infos:
        assert "rew_foot_clearance" in info
        assert "pen_stumble" in info


def test_mg996r_sole_clearance_and_reference_gait_contract():
    """Verify MG996R foot clearance uses sole_clearance (not body-origin z) and gait targets lift flat."""
    import mujoco
    from robot.robot_spec import MODEL_PATH
    from sim.env.env_config import MicroDuck8DoFConfig, compute_reference_gait_targets
    from sim.env.run_parallel_sim import ParallelSimRunner
    from sim.env.symmetry import mirror_actions_8

    cfg = MicroDuck8DoFConfig()
    assert cfg.REWARD_WEIGHTS["target_foot_height"] == pytest.approx(0.022)
    assert cfg.REWARD_WEIGHTS["foot_clearance"] == pytest.approx(400.0)
    assert cfg.REWARD_WEIGHTS["fall_penalty"] == pytest.approx(-15.0)
    assert cfg.RESIDUAL_ACTION_SCALE["left_hip_roll"] == pytest.approx(0.38)
    assert cfg.RESIDUAL_ACTION_SCALE["left_hip_pitch"] == pytest.approx(0.55)
    assert cfg.RESIDUAL_ACTION_SCALE["left_knee_pitch"] == pytest.approx(0.65)

    # Reference gait keeps swing foot level (hip_pitch + knee_pitch offset = 0) and is sagittal-symmetric
    q_apex = compute_reference_gait_targets(1.0, 0.0)
    assert q_apex[4] >= 0.50  # 0.15 + >=0.35 knee lift
    assert q_apex[3] + q_apex[4] == pytest.approx(0.0, abs=1e-5)
    np.testing.assert_allclose(mirror_actions_8(q_apex), compute_reference_gait_targets(-1.0, 0.0), atol=1e-6)

    # Kinematics in planted stance-sole frame lift swing sole > 20mm (clears 8mm gate and 12mm stairs)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    l_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_sole_geom")
    r_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_sole_geom")
    data.qpos[7:15] = q_apex
    mujoco.mj_forward(model, data)
    signs = np.array([[sx, sy, -1.0] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)], dtype=np.float64)
    r_mat = data.geom_xmat[r_gid].reshape(3, 3)
    l_corners = data.geom_xpos[l_gid] + (data.geom_xmat[l_gid].reshape(3, 3) @ (signs * model.geom_size[l_gid]).T).T
    r_corners = data.geom_xpos[r_gid] + (r_mat @ (signs * model.geom_size[r_gid]).T).T
    l_min_stance = float(np.min((r_mat.T @ (l_corners - data.geom_xpos[r_gid]).T)[2]))
    r_min_stance = float(np.min((r_mat.T @ (r_corners - data.geom_xpos[r_gid]).T)[2]))
    assert (l_min_stance - r_min_stance) > 0.020

    # ParallelSimRunner passes sole_clearance (not body xpos[2] = 0.010m) into foot_clearance
    runner = ParallelSimRunner(model_path=MODEL_PATH, num_envs=1, terrain_mode="flat", decimation=1)
    try:
        runner.reset()
        # Synthetic swing with left foot lifted 0.022m sole clearance above floor
        runner._extract_foot_dynamics = lambda: (
            np.array([[0.032, 0.010]], dtype=np.float32),
            np.array([[[0.25, 0.0], [0.0, 0.0]]], dtype=np.float32),
            np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 6.0]]], dtype=np.float32),
        )
        runner._compute_sole_clearance = lambda: np.array([[0.022, 0.0]], dtype=np.float32)
        _, _, _, infos = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert infos[0]["reward_components"]["foot_clearance"] == pytest.approx(0.0, abs=1e-6)
    finally:
        runner.close()

