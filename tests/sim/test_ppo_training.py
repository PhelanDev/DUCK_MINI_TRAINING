"""Comprehensive Unit Tests for MicroDuck PPO Training Pipeline and Policy Export.

Covers:
1. tools/train/train_ppo.py:
   - ActorCritic neural network architecture (42 -> 256 ELU -> 256 ELU -> 8 actions / 1 value)
   - Learnable log_std parameter and forward pass distributions
   - Generalized Advantage Estimation (GAE) calculation
   - PPO training loop with --dry-run option and checkpoint saving
   - CLI interface and argument parsing
2. tools/robot/export_policy.py:
   - Float32 ONNX model export for Raspberry Pi 5 (input 'obs' [1, 42], output 'actions' [1, 8], opset 13)
   - onnxruntime validation and numerical parity against PyTorch
   - INT8 quantized weights and INT32 biases C/C++ header generation for ESP32-S3
   - C/C++ syntax validation and compilation test via g++
3. End-to-end CLI integration from PPO dry-run checkpoint to deployment artifacts.
"""

from pathlib import Path
import math
import os
import subprocess
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def test_audit_cross_target_resume_and_overwrite_rejected(tmp_path):
    from tools.train.train_ppo import train_ppo
    path = tmp_path / "policy_ppo.pt"
    kwargs = dict(num_envs=1, rollout_steps=2, max_iterations=1, num_epochs=1,
                  save_path=path, device="cpu", verbose=False, terrain_mode="flat")
    train_ppo(model_path=REPO_ROOT / "src/robot/cyberduck_v2.xml", **kwargs)
    retired = torch.load(path, map_location="cpu", weights_only=False)
    retired["model_name"] = "microduck_rpi5_8dof.xml"
    retired["model_path"] = "pipelines/rpi5_stack/models/mjcf/microduck_rpi5_8dof.xml"
    torch.save(retired, path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}
    for resume in (True, False):
        with pytest.raises(ValueError, match="identity|model"):
            train_ppo(model_path=REPO_ROOT / "src/robot/cyberduck_v2.xml", resume=resume, **kwargs)
        assert before == {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}


@pytest.mark.parametrize("bad", [None, {"mean": [float("nan"), 0], "var": [1, 1], "count": 1},
    {"mean": [0, 0], "var": [-1, 1], "count": 1}, {"mean": [0], "var": [1], "count": 1},
    {"mean": [0, 0], "var": [1, 1], "count": float("inf")}])
def test_audit_rms_load_is_strict_and_atomic(bad):
    from tools.train.train_ppo import RunningMeanStd
    rms = RunningMeanStd(shape=2)
    before = rms.state_dict()
    with pytest.raises(ValueError, match="RMS"):
        rms.load_state_dict(bad)
    for key in before:
        np.testing.assert_equal(rms.state_dict()[key], before[key])


@pytest.mark.parametrize("num_envs,rollout_steps", [(1, 1), (1, 2), (2, 1)])
def test_audit_small_batches_are_finite(tmp_path, num_envs, rollout_steps):
    from tools.train.train_ppo import train_ppo
    path = tmp_path / "tiny_ppo.pt"
    result = train_ppo(num_envs=num_envs, rollout_steps=rollout_steps, max_iterations=1,
        num_epochs=1, save_path=path, device="cpu", verbose=False, terrain_mode="flat")
    assert result["success"]
    state = torch.load(path, weights_only=False)["model_state_dict"]
    assert all(torch.isfinite(t).all() for t in state.values())


def test_audit_nonfinite_checkpoint_preserves_file(tmp_path):
    from tools.train.train_ppo import _atomic_torch_save
    path = tmp_path / "valid.pt"
    _atomic_torch_save({"model_state_dict": {"w": torch.ones(1)}}, path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="finite"):
        _atomic_torch_save({"model_state_dict": {"w": torch.tensor([float("nan")])}}, path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("key,bad", [("obs_rms", None), ("critic_obs_rms", None),
    ("obs_rms", "nan"), ("critic_obs_rms", "shape")])
def test_audit_resume_rejects_malformed_rms_without_writes(tmp_path, key, bad):
    from tools.train.train_ppo import train_ppo
    path = tmp_path / "resume_ppo.pt"
    options = dict(num_envs=1, rollout_steps=2, max_iterations=1, num_epochs=1,
        save_path=path, device="cpu", verbose=False, terrain_mode="flat")
    train_ppo(**options)
    ckpt = torch.load(path, weights_only=False)
    if bad is None:
        ckpt[key] = None
    elif bad == "nan":
        ckpt[key]["mean"][0] = float("nan")
    else:
        ckpt[key]["var"] = np.ones(1)
    torch.save(ckpt, path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}
    with pytest.raises(ValueError, match="RMS|finite"):
        train_ppo(resume=True, **options)
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}


def test_audit_nonfinite_gradient_rejected_before_update(tmp_path, monkeypatch):
    from tools.train.train_ppo import ActorCritic, train_ppo
    original = ActorCritic.__init__
    def bad_gradient(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.actor[0].weight.register_hook(lambda grad: grad * float("nan"))
    monkeypatch.setattr(ActorCritic, "__init__", bad_gradient)
    with pytest.raises(ValueError, match="gradients.*finite"):
        train_ppo(num_envs=1, rollout_steps=2, max_iterations=1, num_epochs=1,
            save_path=tmp_path / "bad.pt", device="cpu", verbose=False, terrain_mode="flat")
    assert not list(tmp_path.glob("*.pt"))


@pytest.mark.parametrize("field,bad", [("observation_schema", None), ("terrain_mode", "stairs"),
    ("obs_dim", 42), ("squash_actions", "yes")])
def test_audit_resume_validates_contract_before_writes(tmp_path, field, bad):
    from tools.train.train_ppo import train_ppo
    path = tmp_path / "contract_ppo.pt"
    options = dict(num_envs=1, rollout_steps=2, max_iterations=1, num_epochs=1,
        save_path=path, device="cpu", verbose=False, terrain_mode="flat")
    train_ppo(**options)
    checkpoint = torch.load(path, weights_only=False)
    checkpoint[field] = bad
    torch.save(checkpoint, path)
    before = {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}
    with pytest.raises(ValueError):
        train_ppo(resume=True, **options)
    assert before == {p.name: p.read_bytes() for p in tmp_path.glob("*.pt")}


def test_actor_critic_architecture_and_forward():
    """Verify ActorCritic neural architecture, dimensions, activations, and parameter gradients."""
    from tools.train.train_ppo import ActorCritic

    obs_dim = 37
    action_dim = 8
    hidden_dim = 256

    model = ActorCritic(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)

    # 1. Check module attributes
    assert model.obs_dim == 37
    assert model.action_dim == 8
    assert isinstance(model.log_std, torch.nn.Parameter)
    assert model.log_std.shape == (8,)
    assert model.log_std.requires_grad is True

    # 2. Check layer dimensions and ELU activations
    # Actor: Linear(37, 256) -> ELU -> Linear(256, 256) -> ELU -> Linear(256, 8)
    assert len(model.actor) == 5
    assert isinstance(model.actor[0], torch.nn.Linear)
    assert model.actor[0].in_features == 37
    assert model.actor[0].out_features == 256
    assert isinstance(model.actor[1], torch.nn.ELU)
    assert isinstance(model.actor[2], torch.nn.Linear)
    assert model.actor[2].in_features == 256
    assert model.actor[2].out_features == 256
    assert isinstance(model.actor[3], torch.nn.ELU)
    assert isinstance(model.actor[4], torch.nn.Linear)
    assert model.actor[4].in_features == 256
    assert model.actor[4].out_features == 8

    # Critic: Linear(37, 256) -> ELU -> Linear(256, 256) -> ELU -> Linear(256, 1)
    assert len(model.critic) == 5
    assert isinstance(model.critic[0], torch.nn.Linear)
    assert model.critic[0].in_features == 37
    assert model.critic[0].out_features == 256
    assert isinstance(model.critic[1], torch.nn.ELU)
    assert isinstance(model.critic[2], torch.nn.Linear)
    assert model.critic[2].in_features == 256
    assert model.critic[2].out_features == 256
    assert isinstance(model.critic[3], torch.nn.ELU)
    assert isinstance(model.critic[4], torch.nn.Linear)
    assert model.critic[4].in_features == 256
    assert model.critic[4].out_features == 1

    # 3. Single observation forward pass
    single_obs = torch.randn(1, 37)
    action_mean = model.forward_actor(single_obs)
    val = model.forward_critic(single_obs)
    assert action_mean.shape == (1, 8)
    assert val.shape == (1,)

    # 4. Batched forward pass and get_action_and_value
    batch_size = 16
    batch_obs = torch.randn(batch_size, 37)
    actions, log_probs, entropy, values = model.get_action_and_value(batch_obs)

    assert actions.shape == (batch_size, 8)
    assert log_probs.shape == (batch_size,)
    assert entropy.shape == (batch_size,)
    assert values.shape == (batch_size,)

    # 5. Evaluate existing actions under distribution
    fixed_actions = torch.clamp(actions, -1.0, 1.0)
    _, eval_log_probs, eval_entropy, eval_values = model.get_action_and_value(
        batch_obs, action=fixed_actions
    )
    assert eval_log_probs.shape == (batch_size,)
    assert eval_entropy.shape == (batch_size,)
    assert eval_values.shape == (batch_size,)

    # 6. Backward pass verifies gradients flow to all components (actor, critic, log_std)
    loss = eval_log_probs.sum() + eval_values.sum() - eval_entropy.sum()
    loss.backward()

    for p in model.actor.parameters():
        assert p.grad is not None and not torch.isnan(p.grad).any()
    for p in model.critic.parameters():
        assert p.grad is not None and not torch.isnan(p.grad).any()
    assert model.log_std.grad is not None


def test_gae_advantages_calculation():
    """Verify Generalized Advantage Estimation (GAE) with discount gamma and lambda."""
    from tools.train.train_ppo import compute_gae

    num_steps = 4
    num_envs = 2
    gamma = 0.99
    gae_lambda = 0.95

    rewards = torch.tensor([[1.0, 0.5], [1.0, 0.5], [1.0, 0.5], [1.0, 0.5]], dtype=torch.float32)
    dones = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    values = torch.tensor([[0.8, 0.4], [0.8, 0.4], [0.8, 0.4], [0.8, 0.4]], dtype=torch.float32)
    next_value = torch.tensor([0.8, 0.4], dtype=torch.float32)

    advantages, returns = compute_gae(
        rewards=rewards,
        dones=dones,
        values=values,
        next_value=next_value,
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    assert advantages.shape == (num_steps, num_envs)
    assert returns.shape == (num_steps, num_envs)
    assert torch.all(returns == advantages + values)
    assert not torch.isnan(advantages).any()
    assert not torch.isinf(advantages).any()


def test_ppo_training_dry_run_api(tmp_path):
    """Test train_ppo function executes 1 dry-run iteration and saves a valid checkpoint."""
    from tools.train.train_ppo import train_ppo, ActorCritic

    checkpoint_path = tmp_path / "microduck_ppo_dryrun.pt"

    result = train_ppo(
        num_envs=4,
        rollout_steps=4,
        max_iterations=1,
        save_path=str(checkpoint_path),
        dry_run=True,
    )

    assert result["success"] is True
    assert result["iterations"] == 1
    assert checkpoint_path.exists()
    assert checkpoint_path.stat().st_size > 0
    best_path = tmp_path / "microduck_ppo_dryrun_best.pt"
    assert not best_path.exists()
    assert result["best_checkpoint_path"] is None

    # Load checkpoint and verify content
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    assert "model_state_dict" in ckpt
    assert "optimizer_state_dict" in ckpt
    assert ckpt["obs_dim"] == 37
    assert ckpt["action_dim"] == 8
    assert ckpt["hidden_dim"] == 256

    # Test restoring model from checkpoint
    restored_model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256, critic_obs_dim=ckpt.get("critic_obs_dim", 37))
    restored_model.load_state_dict(ckpt["model_state_dict"])
    dummy_obs = torch.zeros(1, 37)
    act = restored_model.forward_actor(dummy_obs)
    assert act.shape == (1, 8)


def test_ppo_training_cli_dry_run(tmp_path):
    """Test invoking tools/train/train_ppo.py via CLI with --dry-run flag."""
    script_path = REPO_ROOT / "src" / "tools" / "train" / "train_ppo.py"
    assert script_path.exists(), f"Missing script: {script_path}"

    ckpt_path = tmp_path / "cli_checkpoint.pt"
    cmd = [
        sys.executable,
        str(script_path),
        "--dry-run",
        "--save-path",
        str(ckpt_path),
        "--best-save-path",
        str(tmp_path / "cli_checkpoint_best.pt"),
        "--num-envs",
        "4",
        "--rollout-steps",
        "4",
        "--max-iterations",
        "1",
    ]

    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"train_ppo.py CLI failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "Dry-run mode enabled" in res.stdout or "dry-run" in res.stdout.lower()
    assert ckpt_path.exists()
    assert ckpt_path.stat().st_size > 1000


def test_ppo_training_cli_dry_run_iters_alias(tmp_path):
    """Test train_ppo.py --iters alias and 2-iteration dry-run execution."""
    script_path = REPO_ROOT / "src" / "tools" / "train" / "train_ppo.py"
    ckpt_path = tmp_path / "cli_checkpoint_2iters.pt"
    cmd = [
        sys.executable,
        str(script_path),
        "--dry-run",
        "--save-path",
        str(ckpt_path),
        "--best-save-path",
        str(tmp_path / "cli_checkpoint_2iters_best.pt"),
        "--num-envs",
        "4",
        "--rollout-steps",
        "4",
        "--iters",
        "2",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"train_ppo.py --iters failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
    assert "2 iteration(s)" in res.stdout
    assert "[Iteration 0002/2]" in res.stdout
    assert ckpt_path.exists()


def test_duck_cli_train_dry_run(isolated_cli_env, tmp_path):
    """Test duck.py train CLI with --dry-run and --iters flags."""
    duck_script = REPO_ROOT / "duck.py"
    output1 = tmp_path / "default_ppo.pt"
    cmd1 = [sys.executable, str(duck_script), "train", "--dry-run", "--save-path", str(output1)]
    res1 = subprocess.run(cmd1, capture_output=True, text=True, env=isolated_cli_env)
    assert res1.returncode == 0, f"duck.py train --dry-run failed:\nSTDOUT: {res1.stdout}\nSTDERR: {res1.stderr}"
    assert "1 iteration(s)" in res1.stdout
    assert "DRY-RUN" in res1.stdout
    assert torch.load(output1, map_location="cpu", weights_only=False)["model_name"] == "cyberduck_v2.xml"

    cmd2 = [sys.executable, str(duck_script), "train", "--iters", "2", "--dry-run",
            "--save-path", str(tmp_path / "two_iters_ppo.pt")]
    res2 = subprocess.run(cmd2, capture_output=True, text=True, env=isolated_cli_env)
    assert res2.returncode == 0, f"duck.py train --iters 2 --dry-run failed:\nSTDOUT: {res2.stdout}\nSTDERR: {res2.stderr}"
    assert "2 iteration(s)" in res2.stdout
    assert "[Iteration 0002/2]" in res2.stdout


def test_export_policy_onnx_and_onnxruntime(tmp_path):
    """Verify ONNX model export for Raspberry Pi 5 with input 'obs' [1, 37], output 'actions' [1, 8]."""
    import onnx
    import onnxruntime as ort
    from tools.train.train_ppo import ActorCritic
    from tools.robot.export_policy import export_onnx

    # Create model
    torch.manual_seed(42)
    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256)
    model.eval()

    onnx_path = tmp_path / "microduck_rpi5_policy.onnx"
    export_onnx(model, onnx_path, opset=13)

    assert onnx_path.exists()

    # 1. Validate ONNX structure with onnx.checker
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # 2. Inspect graph input / output names and shapes
    inputs = onnx_model.graph.input
    outputs = onnx_model.graph.output
    assert len(inputs) == 1
    assert inputs[0].name == "obs"
    assert len(outputs) == 1
    assert outputs[0].name == "actions"

    # 3. Execute with onnxruntime
    session = ort.InferenceSession(str(onnx_path))
    test_obs = np.random.randn(1, 37).astype(np.float32)
    ort_outputs = session.run(["actions"], {"obs": test_obs})
    ort_actions = ort_outputs[0]

    assert ort_actions.shape == (1, 8)

    # 4. Compare with PyTorch output
    with torch.no_grad():
        pt_actions = model.forward_actor(torch.from_numpy(test_obs)).numpy()

    np.testing.assert_allclose(ort_actions, pt_actions, atol=1e-5, rtol=1e-5)

    # 5. Batched evaluation test
    batch_obs = np.random.randn(5, 37).astype(np.float32)
    batch_ort_actions = session.run(["actions"], {"obs": batch_obs})[0]
    assert batch_ort_actions.shape == (5, 8)


def test_export_esp32_c_headers_syntax_and_compilation(tmp_path):
    """Verify INT8 quantized weights and INT32 biases header generation and C++ compilation."""
    from tools.train.train_ppo import ActorCritic
    from tools.robot.export_policy import export_esp32_headers
    from sim.env.policy_contract import observation_schema

    torch.manual_seed(42)
    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256)
    model.observation_schema = observation_schema(37, True, 0.02)
    model.model_name = "cyberduck_v2.xml"
    model.model_path = "src/robot/cyberduck_v2.xml"

    weights_header_path = tmp_path / "esp32_policy_weights.h"
    config_header_path = tmp_path / "esp32_quant_config.h"

    export_esp32_headers(
        model=model,
        weights_output_path=weights_header_path,
        config_output_path=config_header_path,
        scale_obs=127.0,
        scale_act=127.0,
    )

    assert weights_header_path.exists()
    assert config_header_path.exists()

    weights_content = weights_header_path.read_text(encoding="utf-8")
    config_content = config_header_path.read_text(encoding="utf-8")

    # Check config content
    assert "#ifndef ESP32_QUANT_CONFIG_H" in config_content
    assert "#define OBS_DIM 37" in config_content
    assert "#define ACTION_DIM 8" in config_content
    assert "OBS_MAX_BOUNDS" in config_content

    # Check weights content
    assert "#ifndef ESP32_POLICY_WEIGHTS_H" in weights_content
    assert "POLICY_W1" in weights_content
    assert "POLICY_B1" in weights_content
    assert "POLICY_W2" in weights_content
    assert "POLICY_B2" in weights_content
    assert "POLICY_W3" in weights_content
    assert "POLICY_B3" in weights_content
    assert "int8_t" in weights_content
    assert "int32_t" in weights_content
    assert "evaluate_policy_int8" in weights_content

    # Validate C++ compilation with g++
    cpp_source = f"""#include <iostream>
#include <cassert>
#include <cmath>
#include "{config_header_path.as_posix()}"
#include "{weights_header_path.as_posix()}"

int main() {{
    assert(OBS_DIM == 37);
    assert(ACTION_DIM == 8);
    assert(POLICY_LAYER1_IN == 37);
    assert(POLICY_LAYER1_OUT == 256);
    assert(POLICY_LAYER2_IN == 256);
    assert(POLICY_LAYER2_OUT == 256);
    assert(POLICY_LAYER3_IN == 256);
    assert(POLICY_LAYER3_OUT == 8);

    // Test zero observation inference
    int8_t zero_obs[37] = {{0}};
    int8_t actions[8] = {{0}};
    evaluate_policy_int8(zero_obs, actions);

    for (int i = 0; i < 8; ++i) {{
        assert(actions[i] >= -128 && actions[i] <= 127);
    }}

    // Test non-zero observation
    int8_t test_obs[37];
    for (int i = 0; i < 37; ++i) {{
        test_obs[i] = (int8_t)((i % 20) - 10);
    }}
    evaluate_policy_int8(test_obs, actions);

    std::cout << "ESP32 policy weights compilation and evaluation verified." << std::endl;
    return 0;
}}
"""
    test_cpp_file = tmp_path / "test_esp32_weights.cpp"
    test_cpp_file.write_text(cpp_source, encoding="utf-8")

    out_exe = tmp_path / "test_esp32_weights.exe"
    compile_cmd = [
        "g++",
        "-O2",
        "-std=c++17",
        str(test_cpp_file),
        "-o",
        str(out_exe),
    ]
    compile_res = subprocess.run(compile_cmd, capture_output=True, text=True)
    assert compile_res.returncode == 0, f"g++ failed: {compile_res.stderr}\nSTDOUT: {compile_res.stdout}"

    run_res = subprocess.run([str(out_exe)], capture_output=True, text=True)
    assert run_res.returncode == 0, f"Running compiled test failed: {run_res.stderr}\nSTDOUT: {run_res.stdout}"
    assert "ESP32 policy weights compilation and evaluation verified." in run_res.stdout


def test_cli_train_and_export_end_to_end(tmp_path):
    """Verify full CLI flow from PPO dry-run checkpoint generation to RPi5 ONNX and ESP32 headers export."""
    train_script = REPO_ROOT / "src" / "tools" / "train" / "train_ppo.py"
    export_script = REPO_ROOT / "src" / "tools" / "robot" / "export_policy.py"

    ckpt_path = tmp_path / "pipeline_test.pt"
    best_path = tmp_path / "pipeline_test_best.pt"
    onnx_path = tmp_path / "exported_pipeline.onnx"
    pizero_onnx_path = tmp_path / "exported_pizero.onnx"
    weights_path = tmp_path / "esp32_weights.h"
    config_path = tmp_path / "esp32_config.h"

    # 1. Run train_ppo with --dry-run
    train_cmd = [
        sys.executable,
        str(train_script),
        "--dry-run",
        "--save-path",
        str(ckpt_path),
        "--best-save-path",
        str(best_path),
        "--num-envs",
        "4",
        "--rollout-steps",
        "4",
    ]
    res_train = subprocess.run(train_cmd, capture_output=True, text=True)
    assert res_train.returncode == 0, f"train_ppo failed:\n{res_train.stderr}"
    assert ckpt_path.exists()

    # Runtime targets share the same V2 checkpoint identity.
    for target, output_flag, output in (
        ("rpi5", "--onnx-output", onnx_path),
        ("pizero2w", "--pizero-onnx-output", pizero_onnx_path),
        ("esp32", "--esp32-weights-output", weights_path),
    ):
        export_cmd = [sys.executable, str(export_script), "--target", target,
            "--checkpoint", str(ckpt_path), output_flag, str(output),
            "--esp32-config-output", str(config_path)]
        res_export = subprocess.run(export_cmd, capture_output=True, text=True)
        assert res_export.returncode == 0, f"export_policy failed:\n{res_export.stderr}"
    assert all(p.exists() for p in (onnx_path, pizero_onnx_path, weights_path, config_path))


def test_best_model_saved_separately_from_latest(tmp_path, monkeypatch):
    """Verify that training maintains separate latest and best model checkpoints."""
    from tools.train.train_ppo import train_ppo
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))

    latest_path = tmp_path / "microduck_ppo.pt"
    best_path = tmp_path / "microduck_best.pt"

    res = train_ppo(
        num_envs=4,
        rollout_steps=4,
        max_iterations=1,
        save_path=str(latest_path),
        best_save_path=str(best_path),
        dry_run=False,
    )

    assert res["success"] is True

    assert latest_path.exists()
    assert best_path.exists()
    assert (tmp_path / "microduck_latest.pt").exists()

    ckpt_latest = torch.load(str(latest_path), map_location="cpu", weights_only=False)
    ckpt_best = torch.load(str(best_path), map_location="cpu", weights_only=False)
    assert "model_state_dict" in ckpt_latest
    assert "model_state_dict" in ckpt_best


def test_train_ppo_resume_preserves_timesteps_iterations_and_target_latest(tmp_path):
    from tools.train.train_ppo import train_ppo
    save_p = tmp_path / "cyberduck_v2_ppo.pt"
    best_p = tmp_path / "cyberduck_v2_best.pt"
    res1 = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, max_iterations=1, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        save_path=str(save_p), best_save_path=str(best_p), device="cpu", log_interval=1, save_interval=1,
    )
    assert res1["total_timesteps"] == 8
    assert (tmp_path / "cyberduck_v2_latest.pt").exists()
    assert not (tmp_path / "microduck_latest.pt").exists()

    res2 = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, max_iterations=1, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        save_path=str(save_p), best_save_path=str(best_p), resume=True, device="cpu", log_interval=1, save_interval=1,
    )
    assert res2["total_timesteps"] == 16
    assert res2["iterations"] == 2


def test_resume_can_restore_minimum_exploration_std_and_reset_adam(tmp_path):
    from tools.train.train_ppo import train_ppo

    path = tmp_path / "rejuvenated_ppo.pt"
    options = dict(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        rollout_steps=2,
        mini_batch_size=2,
        max_iterations=1,
        num_epochs=1,
        save_path=path,
        device="cpu",
        verbose=False,
        terrain_mode="flat",
    )
    train_ppo(**options)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["model_state_dict"]["log_std"].fill_(math.log(0.05))
    torch.save(checkpoint, path)

    train_ppo(
        **options,
        resume=True,
        min_resume_std=0.14,
        reset_optimizer_on_resume=True,
        target_kl=0.0,
    )
    resumed = torch.load(path, map_location="cpu", weights_only=False)
    assert torch.exp(resumed["model_state_dict"]["log_std"]).min().item() >= 0.14 - 1e-6
    optimizer_steps = [int(state["step"].item()) for state in resumed["optimizer_state_dict"]["state"].values()]
    assert optimizer_steps and max(optimizer_steps) == 1


def test_duck_train_v2_resume_prefers_ppo_over_best(monkeypatch):
    """Verify duck.py train --target v2 --resume prefers cyberduck_v2_ppo.pt over _best.pt."""
    import duck
    captured_cmd = []

    def mock_run(cmd):
        captured_cmd.extend(cmd)
        class Dummy:
            returncode = 0
        return Dummy()

    monkeypatch.setattr(duck.subprocess, "run", mock_run)

    # Case 1: cyberduck_v2_ppo.pt exists -> pass --resume
    monkeypatch.setattr(duck.Path, "exists", lambda self: "cyberduck_v2_ppo.pt" in str(self))
    args = duck.argparse.Namespace(
        command="train", target="v2", resume=True, envs=16, iters=10, dry_run=False,
        stand_first=False, device="cpu", rollout_steps=32, save_interval=10,
        log_interval=10, terrain="hurdles",
    )
    duck.cmd_train(args)
    assert "--resume" in captured_cmd
    assert "--load-checkpoint" not in captured_cmd

    # Case 2: only cyberduck_v2_best.pt exists -> pass --load-checkpoint ...cyberduck_v2_best.pt
    captured_cmd.clear()
    monkeypatch.setattr(duck.Path, "exists", lambda self: "cyberduck_v2_best.pt" in str(self))
    duck.cmd_train(args)
    assert "--load-checkpoint" in captured_cmd
    assert any("cyberduck_v2_best.pt" in arg for arg in captured_cmd)


def test_runner_mean_distance_y_and_fast_rollout_parity():
    """Verify runner.get_mean_distance_y() and fast rollout step parity against standard step."""
    from sim.env.run_parallel_sim import ParallelSimRunner
    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        decimation=2,
    )
    try:
        assert hasattr(runner, "get_mean_distance_y")
        mean_y = runner.get_mean_distance_y()
        assert isinstance(mean_y, float)

        actions = np.zeros((4, runner.action_dim), dtype=np.float32)
        # Fast path
        assert hasattr(runner, "step_arrays")
        obs_fast, rew_fast, dones_fast, fast_info = runner.step_arrays(actions)
        assert isinstance(fast_info, dict)
        assert "time_outs" in fast_info
        assert "tracking_lin_vel" in fast_info
        assert isinstance(fast_info["time_outs"], np.ndarray)
        assert fast_info["time_outs"].dtype == bool
        assert obs_fast.shape == (4, runner.obs_dim)
        assert rew_fast.shape == (4,)
        assert dones_fast.shape == (4,)
    finally:
        runner.close()


def test_best_save_path_strips_ppo_suffix_consistently(tmp_path, monkeypatch):
    """Default best_save_path strips trailing _ppo just like _latest.pt."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    from tools.train.train_ppo import train_ppo

    save_p = tmp_path / "cyberduck_v2_ppo.pt"
    res = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        rollout_steps=4,
        max_iterations=1,
        save_path=str(save_p),
        dry_run=False,
        device="cpu",
    )
    assert Path(res["best_checkpoint_path"]) == (tmp_path / "cyberduck_v2_best.pt").resolve()
    assert Path(res["latest_checkpoint_path"]) == (tmp_path / "cyberduck_v2_latest.pt").resolve()
    assert (tmp_path / "cyberduck_v2_best.pt").exists()


def test_actor_critic_clamps_extreme_loaded_log_std_in_forward():
    """Extreme log_std values must clamp std to [exp(min_log_std), exp(max_log_std)] without breaking normal grads."""
    from tools.train.train_ppo import ActorCritic

    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256)
    assert model.min_log_std == pytest.approx(-3.0)
    assert model.max_log_std == pytest.approx(0.0)

    obs = torch.zeros(4, 37)
    with torch.no_grad():
        model.log_std.fill_(5.0)
    _, _, entropy_hi, _ = model.get_action_and_value(obs)
    expected_max_entropy = 8 * 0.5 * math.log(2.0 * math.pi * math.e * (math.exp(0.0) ** 2))
    assert float(entropy_hi.mean().item()) == pytest.approx(expected_max_entropy, rel=1e-4)

    with torch.no_grad():
        model.log_std.fill_(-20.0)
    _, _, entropy_lo, _ = model.get_action_and_value(obs)
    expected_min_entropy = 8 * 0.5 * math.log(2.0 * math.pi * math.e * (math.exp(-3.0) ** 2))
    assert float(entropy_lo.mean().item()) == pytest.approx(expected_min_entropy, rel=1e-4)


def test_critic_value_loss_updates_across_large_return_gap(monkeypatch, tmp_path):
    """Critic must update values even when |mb_ret - mb_val| >> clip_epsilon (no v_clipped zero-grad lock)."""
    from tools.train.train_ppo import ActorCritic, train_ppo
    import sim.env.run_parallel_sim as sim_mod

    orig_step_arrays = sim_mod.ParallelSimRunner.step_arrays

    def high_reward_step(self, actions):
        obs, _, dones, _ = orig_step_arrays(self, actions)
        return obs, np.full(self.num_envs, 5.0, dtype=np.float32), np.zeros(self.num_envs, dtype=bool), {
            "time_outs": np.zeros(self.num_envs, dtype=bool),
            "tracking_lin_vel": 1.0,
        }

    monkeypatch.setattr(sim_mod.ParallelSimRunner, "step_arrays", high_reward_step)
    save_p = tmp_path / "critic_ppo.pt"
    train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        rollout_steps=8,
        mini_batch_size=8,
        num_epochs=4,
        max_iterations=1,
        learning_rate=1e-2,
        dry_run=False,
        device="cpu",
        save_path=str(save_p),
        best_save_path=str(tmp_path / "critic_best.pt"),
    )
    ckpt = torch.load(str(save_p), map_location="cpu", weights_only=False)
    restored = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256, critic_obs_dim=ckpt.get("critic_obs_dim", 37))
    restored.load_state_dict(ckpt["model_state_dict"])
    dummy_crit_obs = torch.zeros(1, ckpt.get("critic_obs_dim", 37))
    assert float(restored.forward_critic(dummy_crit_obs).item()) > 0.5


def test_actor_critic_rejects_inverted_log_std_bounds():
    """ActorCritic must raise ValueError when min_log_std > max_log_std."""
    from tools.train.train_ppo import ActorCritic

    with pytest.raises(ValueError, match="min_log_std .* must be <= max_log_std"):
        ActorCritic(min_log_std=1.0, max_log_std=-1.0)


def test_ppo_adaptive_kl_and_entropy_decay(tmp_path):
    """Strict target_kl lowers learning_rate; entropy_coef linearly reaches effective end."""
    from tools.train.train_ppo import train_ppo

    res = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        rollout_steps=8,
        mini_batch_size=8,
        num_epochs=4,
        max_iterations=2,
        learning_rate=3e-4,
        target_kl=1e-7,  # force KL > 2 * target_kl unless KL == 0
        min_lr=1e-5,
        max_lr=1e-3,
        entropy_coef=0.01,
        entropy_coef_end=0.002,
        dry_run=False,
        device="cpu",
        save_path=str(tmp_path / "kl_ppo.pt"),
    )
    assert res["metrics"]["approx_kl"] >= 0.0
    assert res["metrics"]["learning_rate"] < 3e-4
    assert res["metrics"]["learning_rate"] >= 1e-5
    assert res["metrics"]["entropy_coef"] == pytest.approx(0.002)


def test_ppo_target_kl_zero_disables_adaptive_lr_and_zero_entropy_stays_zero(tmp_path):
    """target_kl=0 disables LR adaptation/early-stop; entropy_coef=0 stays 0 even with entropy_coef_end=None."""
    from tools.train.train_ppo import train_ppo

    res = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        rollout_steps=4,
        mini_batch_size=4,
        num_epochs=2,
        max_iterations=3,
        learning_rate=3e-4,
        target_kl=0.0,
        entropy_coef=0.0,
        entropy_coef_end=None,
        dry_run=False,
        device="cpu",
        save_path=str(tmp_path / "fixed_ppo.pt"),
    )
    assert res["metrics"]["learning_rate"] == pytest.approx(3e-4)
    assert res["metrics"]["entropy_coef"] == pytest.approx(0.0)


def test_resume_restores_lr_and_handles_legacy_checkpoint_without_lr(tmp_path):
    """Resuming restores saved learning_rate and handles older checkpoints missing that key."""
    from tools.train.train_ppo import train_ppo

    save_p = tmp_path / "resume_lr_ppo.pt"
    train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        rollout_steps=4,
        mini_batch_size=4,
        num_epochs=1,
        max_iterations=1,
        learning_rate=1.2e-4,
        target_kl=0.0,
        device="cpu",
        save_path=str(save_p),
    )
    # Verify legacy checkpoint without 'learning_rate' key works cleanly
    ckpt = torch.load(str(save_p), map_location="cpu", weights_only=False)
    assert ckpt["learning_rate"] == pytest.approx(1.2e-4)
    ckpt.pop("learning_rate")
    torch.save(ckpt, str(save_p))

    res_legacy = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        rollout_steps=4,
        mini_batch_size=4,
        num_epochs=1,
        max_iterations=1,
        learning_rate=2.5e-4,
        target_kl=0.0,
        resume=True,
        device="cpu",
        save_path=str(save_p),
    )
    assert res_legacy["metrics"]["learning_rate"] == pytest.approx(2.5e-4)


def test_stage_promotion_best_ckpt_uses_rollout_stage_and_resets_baseline(monkeypatch, tmp_path):
    """Promoting Stage 0->1 after iter 1 must label best_ckpt Stage 0; iter 2 Stage 1 rollout resets baseline."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod
    import sim.env.run_parallel_sim as sim_mod

    orig_step = sim_mod.ParallelSimRunner.step_arrays
    reward_per_iter = {"val": 2.5}
    dist_per_iter = {"val": 0.9}

    def scripted_step(self, actions):
        obs, _, dones, _ = orig_step(self, actions)
        return obs, np.full(self.num_envs, reward_per_iter["val"], dtype=np.float32), dones, {
            "time_outs": np.zeros(self.num_envs, dtype=bool),
            "tracking_lin_vel": 1.0,
        }

    monkeypatch.setattr(sim_mod.ParallelSimRunner, "step_arrays", scripted_step)
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "get_mean_distance_x", lambda self: dist_per_iter["val"])
    monkeypatch.setattr(ppo_mod, "next_stage", lambda **kw: (1, 0))

    save_p = tmp_path / "stage_ppo.pt"
    best_p = tmp_path / "stage_best.pt"
    res1 = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        terrain_mode="hurdles",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    best1 = torch.load(str(best_p), map_location="cpu", weights_only=False)
    ckpt1 = torch.load(str(save_p), map_location="cpu", weights_only=False)
    assert res1["stage"] == 1
    assert ckpt1["stage"] == 1
    assert ckpt1["best_stage"] == 0
    assert best1["stage"] == 0

    reward_per_iter["val"] = 1.1
    dist_per_iter["val"] = 0.7
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        terrain_mode="hurdles",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, resume=True, save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    best2 = torch.load(str(best_p), map_location="cpu", weights_only=False)
    assert best2["stage"] == 1
    assert best2["best_reward"] == pytest.approx(1.1, abs=1e-4)


def test_collapsed_promoted_stage_rollout_does_not_overwrite_best_ckpt(monkeypatch, tmp_path):
    """Negative-distance collapsed Stage 1 rollout must NOT overwrite a valid Stage 0 best checkpoint."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod
    import sim.env.run_parallel_sim as sim_mod

    save_p = tmp_path / "collapse_ppo.pt"
    best_p = tmp_path / "collapse_best.pt"
    orig_step = sim_mod.ParallelSimRunner.step_arrays

    def bad_stage1_step(self, actions):
        obs, _, dones, _ = orig_step(self, actions)
        return obs, np.full(self.num_envs, -1.0, dtype=np.float32), dones, {
            "time_outs": np.zeros(self.num_envs, dtype=bool),
            "tracking_lin_vel": 0.0,
        }

    # Seed valid Stage 0 best and Stage 1 resume ckpt
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    best_seed = torch.load(str(best_p), map_location="cpu", weights_only=False)
    best_seed["stage"] = 0
    best_seed["best_reward"] = 2.0
    torch.save(best_seed, str(best_p))
    ckpt_seed = torch.load(str(save_p), map_location="cpu", weights_only=False)
    ckpt_seed["stage"] = 1
    ckpt_seed["best_stage"] = 0
    torch.save(ckpt_seed, str(save_p))

    monkeypatch.setattr(ppo_mod, "evaluate_deterministic_rollout", lambda **kw: (-0.2, -1.0))
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "step_arrays", bad_stage1_step)
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "get_mean_distance_x", lambda self: -0.2)
    monkeypatch.setattr(ppo_mod, "next_stage", lambda **kw: (1, 0))
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, resume=True, save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    best_after = torch.load(str(best_p), map_location="cpu", weights_only=False)
    assert best_after["stage"] == 0
    assert best_after["best_reward"] == pytest.approx(2.0)


def test_resume_stage1_with_legacy_stage0_best_ckpt_unlocks_stage1_best(monkeypatch, tmp_path):
    """Resuming legacy Stage 1 ppo.pt (missing 'best_stage') + Stage 0 best.pt allows Stage 1 rollout to update best.pt."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod
    import sim.env.run_parallel_sim as sim_mod

    save_p = tmp_path / "legacy_stage_ppo.pt"
    best_p = tmp_path / "legacy_stage_best.pt"
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    best_seed = torch.load(str(best_p), map_location="cpu", weights_only=False)
    best_seed["stage"] = 0
    best_seed["best_reward"] = 2.5
    best_seed.pop("best_stage", None)
    best_seed.pop("best_selection", None)
    best_seed.pop("best_det_distance_x", None)
    torch.save(best_seed, str(best_p))
    ckpt_seed = torch.load(str(save_p), map_location="cpu", weights_only=False)
    ckpt_seed["stage"] = 1
    ckpt_seed.pop("best_stage", None)
    ckpt_seed.pop("learning_rate", None)
    torch.save(ckpt_seed, str(save_p))

    orig_step = sim_mod.ParallelSimRunner.step_arrays

    def good_stage1_step(self, actions):
        obs, _, dones, _ = orig_step(self, actions)
        return obs, np.full(self.num_envs, 1.3, dtype=np.float32), dones, {
            "time_outs": np.zeros(self.num_envs, dtype=bool),
            "tracking_lin_vel": 1.0,
        }

    monkeypatch.setattr(sim_mod.ParallelSimRunner, "step_arrays", good_stage1_step)
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "get_mean_distance_x", lambda self: 0.6)
    monkeypatch.setattr(ppo_mod, "next_stage", lambda **kw: (1, 0))
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, resume=True, save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    best_after = torch.load(str(best_p), map_location="cpu", weights_only=False)
    assert best_after["stage"] == 1
    assert best_after["best_reward"] == pytest.approx(1.3, abs=1e-4)


def test_stage_promotion_caps_learning_rate_to_base_lr(monkeypatch, tmp_path):
    """When adaptive KL boosts LR, advancing stage caps current_lr to base learning_rate."""
    import tools.train.train_ppo as ppo_mod

    monkeypatch.setattr(ppo_mod, "next_stage", lambda **kw: (1, 0))

    save_p = tmp_path / "lr_cap_ppo.pt"
    res = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        terrain_mode="hurdles",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, learning_rate=2e-4, target_kl=0.015,
        save_path=str(save_p), device="cpu",
    )
    assert res["metrics"]["learning_rate"] <= 2e-4
    ckpt = torch.load(str(save_p), map_location="cpu", weights_only=False)
    assert ckpt["learning_rate"] <= 2e-4


def test_stair_stage_promotion_caps_learning_rate_and_labels_best_ckpt(monkeypatch, tmp_path):
    """When terrain_mode='stairs', advancing stair stage caps current_lr and labels best_ckpt correctly."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod

    monkeypatch.setattr(ppo_mod, "next_stair_stage", lambda **kw: (1, 0))

    save_p = tmp_path / "stairs_ppo.pt"
    best_p = tmp_path / "stairs_best.pt"
    res = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, learning_rate=2e-4, terrain_mode="stairs",
        save_path=str(save_p), best_save_path=str(best_p), device="cpu", save_interval=1,
    )
    assert res["stage"] == 1
    best_ckpt = torch.load(str(best_p), map_location="cpu", weights_only=False)
    assert best_ckpt["stage"] == 0
    assert best_ckpt["best_stage"] == 0
    # Best describes the evaluated Stage 0 candidate before curriculum advances.
    assert best_ckpt["learning_rate"] > 0
    latest_ckpt = torch.load(str(save_p), map_location="cpu", weights_only=False)
    assert latest_ckpt["learning_rate"] <= 2e-4
    assert res["metrics"]["learning_rate"] <= 2e-4


def test_stage_promotion_refreshes_collapsed_log_std_and_lr(monkeypatch, tmp_path):
    """Advancing stage refreshes collapsed log_std floor (>= 0.22) and LR into [0.5*base, base]."""
    import tools.train.train_ppo as ppo_mod

    save_p = tmp_path / "refresh_ppo.pt"
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, learning_rate=3e-4, save_path=str(save_p), device="cpu", verbose=False,
    )
    ckpt = torch.load(str(save_p), map_location="cpu", weights_only=False)
    ckpt["model_state_dict"]["log_std"] = torch.full((8,), -2.5, dtype=torch.float32)
    ckpt["learning_rate"] = 2e-5
    torch.save(ckpt, save_p)

    monkeypatch.setattr(ppo_mod, "next_stage", lambda **kw: (1, 0))
    res = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, learning_rate=3e-4, target_kl=0.0,
        resume=True, save_path=str(save_p), device="cpu", verbose=False,
    )
    assert res["stage"] == 1
    assert res["metrics"]["action_std_mean"] >= 0.22 - 1e-3
    assert res["metrics"]["action_std_mean"] <= math.exp(-1.05) + 1e-4
    assert 0.5 * 3e-4 - 1e-9 <= res["metrics"]["learning_rate"] <= 3e-4 + 1e-9


def test_corrupted_best_checkpoint_does_not_crash(tmp_path):
    """Corrupted _best.pt is gracefully handled without crash and training completes."""
    import tools.train.train_ppo as ppo_mod

    save_p = tmp_path / "corrupt_ppo.pt"
    best_p = tmp_path / "corrupt_best.pt"
    best_p.write_text("corrupted non-pickle data")

    res = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2, rollout_steps=4, mini_batch_size=4, num_epochs=1,
        max_iterations=1, save_path=str(save_p), best_save_path=str(best_p), device="cpu",
    )
    assert res["success"] is True


def test_transfer_load_checkpoint_skips_velocity_warmup_and_iter1_best_lockout(monkeypatch, tmp_path):
    """Transfer loading skips early velocity clamping and prevents Iter-1 rollout from locking best_checkpoint."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod
    import sim.env.run_parallel_sim as sim_mod

    seed_save_p = tmp_path / "seed_transfer_ppo.pt"
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        rollout_steps=4,
        mini_batch_size=4,
        num_epochs=1,
        max_iterations=1,
        device="cpu",
        save_path=str(seed_save_p),
    )

    orig_step = sim_mod.ParallelSimRunner.step_arrays
    orig_reset = sim_mod.ParallelSimRunner.reset
    observed_cmd_vx = []
    step_calls = {"count": 0}

    def scripted_reset(self, *args, **kwargs):
        obs = orig_reset(self, *args, **kwargs)
        self.commands[:, 0] = 0.24
        return obs

    def scripted_step(self, actions):
        observed_cmd_vx.append(float(self.commands[0, 0]))
        obs, _, dones, _ = orig_step(self, actions)
        step_calls["count"] += 1
        # Iteration 1 has 4 steps, Iteration 2 has 4 steps
        reward_val = 3.0 if step_calls["count"] <= 4 else 2.0
        return obs, np.full(self.num_envs, reward_val, dtype=np.float32), dones, {
            "time_outs": np.zeros(self.num_envs, dtype=bool),
            "tracking_lin_vel": 1.0,
        }

    def scripted_dist(self):
        return 0.10 if step_calls["count"] <= 4 else 0.80

    monkeypatch.setattr(sim_mod.ParallelSimRunner, "reset", scripted_reset)
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "step_arrays", scripted_step)
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "get_mean_distance_x", scripted_dist)

    transfer_save_p = tmp_path / "transfer_ppo.pt"
    transfer_best_p = tmp_path / "transfer_best.pt"

    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        load_checkpoint=str(seed_save_p),
        num_envs=2,
        rollout_steps=4,
        mini_batch_size=4,
        num_epochs=1,
        max_iterations=2,
        save_interval=1,
        save_path=str(transfer_save_p),
        best_save_path=str(transfer_best_p),
        device="cpu",
    )

    # 1. Early velocity warmup clamp was skipped (commands[:, 0] stayed 0.24 > 0.174)
    assert len(observed_cmd_vx) > 0
    assert any(cmd > 0.174 for cmd in observed_cmd_vx)

    # 2. Iteration 1 (dist=0.10, reward=3.0) did not lock best.pt; Iteration 2 (dist=0.80, reward=2.0) took it
    assert transfer_best_p.exists()
    best_ckpt = torch.load(str(transfer_best_p), map_location="cpu", weights_only=False)
    assert best_ckpt["best_distance_x"] == pytest.approx(0.80, abs=1e-3)
    assert best_ckpt["best_reward"] == pytest.approx(2.0, abs=1e-3)


def test_transfer_load_checkpoint_warms_up_initial_lr_without_adam_shock(monkeypatch, tmp_path):
    """Transfer loading caps initial Adam lr to <= 1e-4 on Iter 1 update, bounds from ckpt lr, and an eligible deterministic candidate creates best.pt."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod

    seed_p = tmp_path / "seed_no_lr_ppo.pt"
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        rollout_steps=4,
        mini_batch_size=4,
        num_epochs=1,
        max_iterations=1,
        device="cpu",
        save_path=str(seed_p),
    )
    # Strip learning_rate and optimizer_state_dict to simulate pure policy weight transfer without prior lr
    ckpt = torch.load(str(seed_p), map_location="cpu", weights_only=False)
    ckpt.pop("learning_rate", None)
    ckpt.pop("optimizer_state_dict", None)
    torch.save(ckpt, str(seed_p))

    captured_step_lrs = []
    orig_adam_step = torch.optim.Adam.step

    def capture_adam_step(self, *args, **kwargs):
        captured_step_lrs.append(float(self.param_groups[0]["lr"]))
        return orig_adam_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", capture_adam_step)

    save_p = tmp_path / "warmup_ppo.pt"
    best_p = tmp_path / "warmup_best.pt"

    res = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        load_checkpoint=str(seed_p),
        learning_rate=3e-4,
        target_kl=0.015,
        max_iterations=1,
        rollout_steps=8,
        num_envs=4,
        mini_batch_size=8,
        num_epochs=2,
        device="cpu",
        save_path=str(save_p),
        best_save_path=str(best_p),
    )

    assert len(captured_step_lrs) > 0
    # Adam step should have been capped to <= 1e-4
    assert all(lr <= 1e-4 + 1e-12 for lr in captured_step_lrs)
    # Qualified deterministic evaluation creates best_save_path even for one iteration
    assert best_p.exists()


def test_missing_load_checkpoint_falls_back_to_scratch_warmup(monkeypatch, tmp_path):
    """When load_checkpoint does not exist, training falls back to scratch with velocity warmup applied."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    import tools.train.train_ppo as ppo_mod
    import sim.env.run_parallel_sim as sim_mod

    missing_ckpt = tmp_path / "does_not_exist.pt"
    save_p = tmp_path / "scratch_missing_ppo.pt"
    best_p = tmp_path / "scratch_missing_best.pt"

    observed_cmd_vx = []
    orig_step = sim_mod.ParallelSimRunner.step_arrays
    orig_reset = sim_mod.ParallelSimRunner.reset

    def scripted_reset(self, *args, **kwargs):
        obs = orig_reset(self, *args, **kwargs)
        self.commands[:, 0] = 0.25
        return obs

    def scripted_step(self, actions):
        observed_cmd_vx.append(float(self.commands[0, 0]))
        return orig_step(self, actions)

    monkeypatch.setattr(sim_mod.ParallelSimRunner, "reset", scripted_reset)
    monkeypatch.setattr(sim_mod.ParallelSimRunner, "step_arrays", scripted_step)

    res = ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        load_checkpoint=str(missing_ckpt),
        learning_rate=3e-4,
        target_kl=0.015,
        max_iterations=1,
        rollout_steps=4,
        num_envs=2,
        mini_batch_size=4,
        num_epochs=1,
        device="cpu",
        save_path=str(save_p),
        best_save_path=str(best_p),
    )

    assert len(observed_cmd_vx) > 0
    # Velocity warmup clamp applies: max_cmd_vx = 0.15 + 0.35*(1/15) = 0.17333 <= 0.175
    assert all(cmd <= 0.175 for cmd in observed_cmd_vx)
    assert best_p.exists()


def test_running_mean_std_statistics_no_nan_and_clipping():
    """RunningMeanStd online Welford updates, variance convergence, no NaN, and clipping bounds."""
    from tools.train.train_ppo import RunningMeanStd

    rms = RunningMeanStd(shape=37, clip=5.0)
    rng = np.random.default_rng(123)

    # 1. Update with distinct non-standard distribution
    true_mean = np.linspace(-3.0, 5.0, 37)
    true_std = np.linspace(0.5, 3.0, 37)
    for _ in range(50):
        batch = rng.normal(loc=true_mean, scale=true_std, size=(64, 37))
        rms.update(batch)

    assert np.allclose(rms.mean, true_mean, atol=0.25)
    assert np.allclose(rms.var, true_std ** 2, atol=0.5)

    # 2. Check normalization shifts to ~0 mean and ~1 variance
    test_batch = rng.normal(loc=true_mean, scale=true_std, size=(256, 37))
    norm_np = rms.normalize(test_batch)
    assert np.all(np.isfinite(norm_np))
    assert np.all(norm_np >= -5.0) and np.all(norm_np <= 5.0)
    assert np.allclose(np.mean(norm_np, axis=0), 0.0, atol=0.25)
    assert np.allclose(np.var(norm_np, axis=0), 1.0, atol=0.35)

    # 3. Check PyTorch tensor normalization and extreme value clipping
    test_tensor = torch.full((10, 37), 1000.0, dtype=torch.float32)
    norm_tensor = rms.normalize(test_tensor)
    assert isinstance(norm_tensor, torch.Tensor)
    assert torch.all(norm_tensor == 5.0)

    # 4. State dict roundtrip
    sd = rms.state_dict()
    rms_loaded = RunningMeanStd(shape=37, clip=5.0)
    rms_loaded.load_state_dict(sd)
    assert np.allclose(rms_loaded.mean, rms.mean)
    assert np.allclose(rms_loaded.var, rms.var)
    assert rms_loaded.count == rms.count


def test_parallel_sim_runner_privileged_obs_and_terminal_critic_obs():
    """ParallelSimRunner privileged_obs_dim is obs_dim + 11, get_privileged_obs() is finite,
    and step() includes terminal_critic_obs before resetting envs."""
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        decimation=10,
        stage=1,
    )
    try:
        assert hasattr(runner, "privileged_obs_dim")
        assert runner.privileged_obs_dim == runner.obs_dim + 11

        priv_obs = runner.get_privileged_obs()
        assert isinstance(priv_obs, np.ndarray)
        assert priv_obs.shape == (4, runner.privileged_obs_dim)
        assert np.all(np.isfinite(priv_obs))

        # Check subset extraction
        subset_priv = runner.get_privileged_obs(env_indices=[0, 2])
        assert subset_priv.shape == (2, runner.privileged_obs_dim)
        assert np.allclose(subset_priv[0], priv_obs[0])
        assert np.allclose(subset_priv[1], priv_obs[2])

        # Step with fast=True and check terminal_critic_obs key exists in step_info
        actions = np.zeros((4, runner.action_dim), dtype=np.float32)
        _, _, _, fast_info = runner.step(actions, fast=True)
        assert "terminal_critic_obs" in fast_info
        assert isinstance(fast_info["terminal_critic_obs"], np.ndarray)
        assert fast_info["terminal_critic_obs"].shape[-1] == runner.privileged_obs_dim

        # Step with fast=False and check infos
        _, _, _, infos = runner.step(actions, fast=False)
        assert isinstance(infos, list)
        assert len(infos) == 4
    finally:
        runner.close()


def test_asymmetric_critic_actor_critic_forward_and_checkpoint():
    """ActorCritic supports asymmetric critic_obs_dim != obs_dim with clean forward and state_dict."""
    from tools.train.train_ppo import ActorCritic

    obs_dim = 37
    critic_obs_dim = 48
    ac = ActorCritic(obs_dim=obs_dim, action_dim=8, hidden_dim=256, critic_obs_dim=critic_obs_dim)
    assert ac.obs_dim == obs_dim
    assert ac.critic_obs_dim == critic_obs_dim
    assert ac.critic[0].in_features == critic_obs_dim
    assert ac.actor[0].in_features == obs_dim

    # Forward with explicit critic_obs
    dummy_actor_obs = torch.randn(8, obs_dim)
    dummy_critic_obs = torch.randn(8, critic_obs_dim)

    act, logp, ent, val = ac.get_action_and_value(dummy_actor_obs, critic_obs=dummy_critic_obs)
    assert act.shape == (8, 8)
    assert logp.shape == (8,)
    assert ent.shape == (8,)
    assert val.shape == (8,)

    crit_val = ac.forward_critic(dummy_critic_obs)
    assert crit_val.shape == (8,)
    assert np.all(np.isfinite(crit_val.detach().numpy()))

    # Checkpoint state_dict roundtrip
    sd = ac.state_dict()
    restored = ActorCritic(obs_dim=obs_dim, action_dim=8, hidden_dim=256, critic_obs_dim=critic_obs_dim)
    restored.load_state_dict(sd)
    assert restored.critic[0].in_features == critic_obs_dim
    assert torch.allclose(restored.forward_critic(dummy_critic_obs), crit_val)


def test_legacy_42dim_checkpoint_transfer_to_asymmetric_critic(tmp_path):
    """Symmetric 37-dim critic checkpoint transfers cleanly into 48-dim asymmetric critic model."""
    from tools.train.train_ppo import ActorCritic, train_ppo

    # 1. Create a legacy checkpoint where both actor and critic have obs_dim=37
    legacy_model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256, critic_obs_dim=37)
    legacy_ckpt_path = tmp_path / "legacy_37dim_sym_ckpt.pt"
    legacy_payload = {
        "model_name": "cyberduck_v2.xml",
        "model_path": "src/robot/cyberduck_v2.xml",
        "model_state_dict": legacy_model.state_dict(),
        "actor_state_dict": legacy_model.actor.state_dict(),
        "critic_state_dict": legacy_model.critic.state_dict(),
        "obs_dim": 37,
        "action_dim": 8,
        "hidden_dim": 256,
        "stage": 0,
        "iterations": 5,
        "total_timesteps": 200,
    }
    torch.save(legacy_payload, str(legacy_ckpt_path))

    # 2. Load legacy checkpoint into train_ppo with cyberduck_v2 runner (privileged_obs_dim=48)
    save_path = tmp_path / "asym_trained.pt"
    best_save_path = tmp_path / "asym_best.pt"
    res = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        rollout_steps=4,
        max_iterations=1,
        dry_run=True,
        load_checkpoint=str(legacy_ckpt_path),
        save_path=str(save_path),
        best_save_path=str(best_save_path),
        squash_actions=False,
        verbose=False,
    )

    assert res["success"] is True
    assert save_path.exists()
    saved_ckpt = torch.load(str(save_path), map_location="cpu", weights_only=False)
    assert saved_ckpt["obs_dim"] == 37
    assert saved_ckpt["critic_obs_dim"] == 48
    assert "obs_rms" in saved_ckpt
    assert "critic_obs_rms" in saved_ckpt


def test_scratch_run_ignores_stale_higher_stage_best_checkpoint(tmp_path, monkeypatch):
    """A fresh scratch run (resume=False) must overwrite a stale higher-stage _best.pt rather than being locked out."""
    monkeypatch.setattr("tools.train.train_ppo.evaluate_deterministic_rollout", lambda **kw: (0.3, 1.0))
    from tools.train.train_ppo import train_ppo

    best_path = tmp_path / "scratch_best.pt"
    save_path = tmp_path / "scratch_ppo.pt"
    stale_best = {
        "stage": 1,
        "best_stage": 1,
        "best_reward": 9.9,
        "best_distance_x": 2.0,
        "metrics": {"mean_reward": 9.9, "mean_distance_x": 2.0},
    }
    torch.save(stale_best, str(best_path))

    res = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        start_stage=0,
        num_envs=2,
        rollout_steps=8,
        max_iterations=1,
        dry_run=False,
        resume=False,
        save_path=str(save_path),
        best_save_path=str(best_path),
        verbose=False,
    )

    assert res["success"] is True
    assert best_path.exists()
    overwritten = torch.load(str(best_path), map_location="cpu", weights_only=False)
    assert overwritten["stage"] == 0
    assert overwritten["best_stage"] == 0
    assert overwritten["iterations"] == 1


def test_evaluate_deterministic_rollout_returns_metrics_and_logs(tmp_path, capsys):
    """evaluate_deterministic_rollout computes finite metrics and train_ppo logs DetDistX/DetRew for real runs."""
    from tools.train.train_ppo import (
        ActorCritic,
        RunningMeanStd,
        evaluate_deterministic_rollout,
        train_ppo,
    )

    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=64, critic_obs_dim=48)
    obs_rms = RunningMeanStd(shape=37, clip=10.0)
    det_dist_x, det_rew = evaluate_deterministic_rollout(
        model=model,
        obs_rms=obs_rms,
        model_path=str(REPO_ROOT / "src" / "robot" / "cyberduck_v2.xml"),
        stage=0,
        terrain_mode="hurdles",
        max_steps=40,
        device="cpu",
    )
    assert isinstance(det_dist_x, float) and math.isfinite(det_dist_x)
    assert isinstance(det_rew, float) and math.isfinite(det_rew)

    capsys.readouterr()
    res = train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        start_stage=0,
        num_envs=1,
        rollout_steps=64,
        max_iterations=1,
        dry_run=False,
        resume=False,
        save_path=str(tmp_path / "det_log_ppo.pt"),
        best_save_path=str(tmp_path / "det_log_best.pt"),
        log_interval=1,
        verbose=True,
    )
    assert res["success"] is True
    out = capsys.readouterr().out
    assert "DetDistX:" in out
    assert "DetRew:" in out


def test_evaluate_deterministic_rollout_preserves_nav_planner_commands(monkeypatch):
    """On active nav stages (Stage 2/3), deterministic eval preserves ToF planner wz instead of zeroing it."""
    from sim.env.run_parallel_sim import ParallelSimRunner
    from tools.train.train_ppo import ActorCritic, RunningMeanStd, evaluate_deterministic_rollout

    runner = ParallelSimRunner(model_path="src/robot/cyberduck_v2.xml", num_envs=1, stage=2, terrain_mode="curriculum")
    try:
        observed_cmds = []

        def fake_nav(env_indices=None, lidar_obs=None):
            runner.commands[0] = [0.20, 0.0, 0.45]

        monkeypatch.setattr(runner, "update_nav_commands", fake_nav)
        original_reset = runner.reset

        def reset_with_nav_command():
            obs = original_reset()
            fake_nav()
            obs[0] = runner._extract_obs(0)
            return obs

        monkeypatch.setattr(runner, "reset", reset_with_nav_command)
        model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=64, critic_obs_dim=48)
        rms = RunningMeanStd(shape=37, clip=10.0)
        orig_norm = rms.normalize

        def spy_norm(x):
            observed_cmds.append(np.array(x[0, 6:9], dtype=np.float32))
            return orig_norm(x)

        monkeypatch.setattr(rms, "normalize", spy_norm)
        evaluate_deterministic_rollout(
            model=model, obs_rms=rms, model_path=runner.model_path,
            stage=2, terrain_mode="curriculum", max_steps=5, num_episodes=1, eval_runner=runner,
        )
        assert observed_cmds
        assert all(np.allclose(cmd, [0.20, 0.0, 0.45], atol=1e-5) for cmd in observed_cmds), (
            f"Expected planner wz=0.45 preserved in policy input obs, got {observed_cmds}"
        )
    finally:
        runner.close()


def test_atomic_torch_save_replaces_cleanly(tmp_path):
    """Verify that _atomic_torch_save creates an atomic checkpoint, replaces existing cleanly,
    and cleans up temporary files on failure.
    """
    from tools.train.train_ppo import _atomic_torch_save

    ckpt_path = tmp_path / "model_ckpt.pt"
    data1 = {"step": 1, "weights": torch.tensor([1.0, 2.0, 3.0])}

    # 1. Initial write
    _atomic_torch_save(data1, ckpt_path)
    assert ckpt_path.exists()
    loaded1 = torch.load(ckpt_path, weights_only=False)
    assert loaded1["step"] == 1
    assert torch.equal(loaded1["weights"], data1["weights"])

    # Verify no dangling temporary files remain
    tmp_files = list(tmp_path.glob(".*.tmp"))
    assert len(tmp_files) == 0, f"Found unexpected tmp files: {tmp_files}"

    # 2. Overwrite existing checkpoint
    data2 = {"step": 2, "weights": torch.tensor([4.0, 5.0, 6.0])}
    _atomic_torch_save(data2, ckpt_path)
    loaded2 = torch.load(ckpt_path, weights_only=False)
    assert loaded2["step"] == 2
    assert torch.equal(loaded2["weights"], data2["weights"])
    assert len(list(tmp_path.glob(".*.tmp"))) == 0

    # 3. Handle string path argument cleanly
    str_ckpt_path = str(tmp_path / "str_model_ckpt.pt")
    _atomic_torch_save(data1, str_ckpt_path)
    assert Path(str_ckpt_path).exists()
    assert len(list(tmp_path.glob(".*.tmp"))) == 0

    # 4. Cleanup on failure
    class UnpicklableObject:
        def __reduce__(self):
            raise RuntimeError("Cannot pickle this test object")

    bad_data = {"bad": UnpicklableObject()}
    fail_path = tmp_path / "fail_ckpt.pt"
    with pytest.raises(Exception):
        _atomic_torch_save(bad_data, fail_path)

    assert not fail_path.exists()
    assert len(list(tmp_path.glob(".*.tmp"))) == 0


def test_get_privileged_obs_vectorized_subsets_and_eval_runner_reuse(tmp_path):
    """ParallelSimRunner.get_privileged_obs handles empty/arbitrary subsets and eval_runner reuse."""
    from sim.env.run_parallel_sim import ParallelSimRunner
    from tools.train.train_ppo import ActorCritic, RunningMeanStd, evaluate_deterministic_rollout

    # 1. Privileged obs with hurdles
    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=4,
        decimation=10,
        stage=1,
        terrain_mode="hurdles",
    )
    try:
        # Empty subset
        empty_priv = runner.get_privileged_obs(env_indices=[])
        assert isinstance(empty_priv, np.ndarray)
        assert empty_priv.shape == (0, runner.privileged_obs_dim)
        assert empty_priv.dtype == np.float32

        # Arbitrary subset and ordering
        all_priv = runner.get_privileged_obs()
        sub_indices = [3, 0, 2]
        subset_priv = runner.get_privileged_obs(env_indices=sub_indices)
        assert subset_priv.shape == (3, runner.privileged_obs_dim)
        for out_idx, src_idx in enumerate(sub_indices):
            np.testing.assert_allclose(subset_priv[out_idx], all_priv[src_idx], atol=1e-5)
    finally:
        runner.close()

    # 2. Privileged obs on stairs terrain
    stairs_runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        decimation=10,
        stage=1,
        terrain_mode="stairs",
    )
    try:
        stairs_priv = stairs_runner.get_privileged_obs()
        assert stairs_priv.shape == (2, stairs_runner.privileged_obs_dim)
        # Verify terrain height at feet matches _get_terrain_height_at_xy bit-for-bit
        for env_i in range(2):
            d = stairs_runner.datas[env_i]
            expected_lh = stairs_runner._get_terrain_height_at_xy(
                float(d.xpos[stairs_runner.left_foot_bid][0]),
                float(d.xpos[stairs_runner.left_foot_bid][1]),
            )
            expected_rh = stairs_runner._get_terrain_height_at_xy(
                float(d.xpos[stairs_runner.right_foot_bid][0]),
                float(d.xpos[stairs_runner.right_foot_bid][1]),
            )
            np.testing.assert_allclose(stairs_priv[env_i, stairs_runner.obs_dim + 5], expected_lh, atol=1e-5)
            np.testing.assert_allclose(stairs_priv[env_i, stairs_runner.obs_dim + 6], expected_rh, atol=1e-5)
    finally:
        stairs_runner.close()

    # 3. evaluate_deterministic_rollout with reused eval_runner
    eval_r = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        decimation=10,
        stage=0,
        terrain_mode="hurdles",
    )
    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=64, critic_obs_dim=48)
    obs_rms = RunningMeanStd(shape=37, clip=10.0)
    try:
        det_dist_x, det_rew = evaluate_deterministic_rollout(
            model=model,
            obs_rms=obs_rms,
            model_path="src/robot/cyberduck_v2.xml",
            stage=1,
            terrain_mode="hurdles",
            stand_still=True,
            max_steps=10,
            device="cpu",
            eval_runner=eval_r,
        )
        assert isinstance(det_dist_x, float) and math.isfinite(det_dist_x)
        assert isinstance(det_rew, float) and math.isfinite(det_rew)
        assert eval_r.curriculum_stage == 0
        assert eval_r.stand_still is False
        # Verify eval_r was NOT closed by evaluate_deterministic_rollout
        reset_obs = eval_r.reset()
        assert reset_obs is not None
        assert reset_obs.shape[0] == 1
    finally:
        eval_r.close()


@pytest.mark.parametrize("source_squash,expected_action_val", [(False, 0.8), (True, math.tanh(0.8))])
def test_transfer_preserves_squash_actions_and_pre_optimizer_parity(monkeypatch, tmp_path, source_squash, expected_action_val):
    """F8: Warm-start transfer must preserve source squash_actions metadata and pre-optimizer action semantics."""
    import tools.train.train_ppo as ppo_mod
    from tools.train.train_ppo import ActorCritic, RunningMeanStd
    from sim.env.policy_contract import observation_schema

    obs_dim, act_dim, hidden_dim = 37, 8, 256
    src = ActorCritic(obs_dim=obs_dim, action_dim=act_dim, hidden_dim=hidden_dim, squash_actions=source_squash)
    with torch.no_grad():
        for p in src.actor.parameters():
            p.zero_()
        src.actor[-1].bias.fill_(0.8)
    src_rms = RunningMeanStd(shape=obs_dim, clip=10.0)
    src_path = tmp_path / f"src_squash_{source_squash}.pt"
    torch.save({
        "model_state_dict": src.state_dict(),
        "actor_state_dict": src.actor.state_dict(),
        "critic_state_dict": src.critic.state_dict(),
        "obs_dim": obs_dim,
        "critic_obs_dim": 48,
        "action_dim": act_dim,
        "hidden_dim": hidden_dim,
        "model_path": "src/robot/cyberduck_v2.xml",
        "model_name": "cyberduck_v2.xml",
        "observation_schema": observation_schema(obs_dim, True, 0.02),
        "obs_rms": src_rms.state_dict(),
        "squash_actions": source_squash,
        "stage": 0,
        "iterations": 2,
    }, src_path)

    captured_first_det_actions = []
    orig_forward_actor = ActorCritic.forward_actor

    def spy_forward_actor(self, obs):
        out = orig_forward_actor(self, obs)
        if not captured_first_det_actions:
            captured_first_det_actions.append(out.detach().cpu().numpy().copy())
        return out

    monkeypatch.setattr(ActorCritic, "forward_actor", spy_forward_actor)
    monkeypatch.setattr(ppo_mod, "evaluate_deterministic_rollout", lambda **kw: (0.0, 0.0))

    dst_path = tmp_path / f"dst_squash_{source_squash}.pt"
    ppo_mod.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        rollout_steps=2,
        max_iterations=1,
        num_epochs=1,
        dry_run=True,
        load_checkpoint=str(src_path),
        save_path=str(dst_path),
        best_save_path=str(tmp_path / f"dst_best_{source_squash}.pt"),
        verbose=False,
    )
    assert captured_first_det_actions, "Expected rollout forward_actor call"
    np.testing.assert_allclose(captured_first_det_actions[0], expected_action_val, atol=1e-5)
    saved = torch.load(dst_path, map_location="cpu", weights_only=False)
    assert saved["squash_actions"] is source_squash


def test_transfer_bc_and_legacy_squash_metadata_and_invalid_rejected(tmp_path):
    """F8: BC checkpoints declare squash_actions=False; legacy without metadata fails loud unless explicit; bad type writes nothing."""
    from tools.train.pretrain_bc import train_behavior_cloning, save_bc_checkpoint
    from tools.train.train_ppo import ActorCritic, train_ppo
    from sim.env.policy_contract import observation_schema

    obs = np.random.randn(20, 37).astype(np.float32)
    acts = np.random.uniform(-0.5, 0.5, size=(20, 8)).astype(np.float32)
    bc_model, _ = train_behavior_cloning(obs, acts, obs_dim=37, action_dim=8, epochs=1, batch_size=20)
    bc_path = tmp_path / "bc_explicit.pt"
    save_bc_checkpoint(bc_path, bc_model, obs_dim=37, action_dim=8)
    bc_ckpt = torch.load(bc_path, map_location="cpu", weights_only=False)
    assert bc_ckpt.get("squash_actions") is False

    # Legacy checkpoint missing squash_actions must reject implicit transfer (avoid silent tanh distortion)
    legacy = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=256, critic_obs_dim=48)
    legacy_path = tmp_path / "legacy_no_squash.pt"
    torch.save({
        "model_name": "cyberduck_v2.xml",
        "model_path": "src/robot/cyberduck_v2.xml",
        "model_state_dict": legacy.state_dict(),
        "obs_dim": 37,
        "critic_obs_dim": 48,
        "action_dim": 8,
        "hidden_dim": 256,
        "observation_schema": observation_schema(37, True, 0.02),
    }, legacy_path)
    out_fail = tmp_path / "should_not_exist.pt"
    with pytest.raises(ValueError, match="squash"):
        train_ppo(
            model_path="src/robot/cyberduck_v2.xml",
            num_envs=1,
            rollout_steps=2,
            max_iterations=1,
            dry_run=True,
            load_checkpoint=str(legacy_path),
            save_path=str(out_fail),
            verbose=False,
        )
    assert not out_fail.exists()

    # Non-boolean squash_actions in transfer checkpoint must fail before creating checkpoint
    bad_path = tmp_path / "bad_squash.pt"
    bad_ckpt = torch.load(legacy_path, map_location="cpu", weights_only=False)
    bad_ckpt["squash_actions"] = "false"
    torch.save(bad_ckpt, bad_path)
    with pytest.raises(ValueError, match="boolean|squash"):
        train_ppo(
            model_path="src/robot/cyberduck_v2.xml",
            num_envs=1,
            rollout_steps=2,
            max_iterations=1,
            dry_run=True,
            load_checkpoint=str(bad_path),
            save_path=str(out_fail),
            verbose=False,
        )
    assert not out_fail.exists()
    from tools.robot.export_policy import load_actor_from_checkpoint
    with pytest.raises(ValueError, match="boolean"):
        load_actor_from_checkpoint(bad_path)
    help_proc = subprocess.run([sys.executable, str(REPO_ROOT / "src/tools/train/train_ppo.py"), "--help"], capture_output=True, text=True, check=False)
    assert help_proc.returncode == 0 and "--no-squash-actions" in help_proc.stdout


def test_running_mean_std_clip_zero_roundtrip_and_negative_rejected(tmp_path):
    """F10: RunningMeanStd with clip=0 disables clipping and round-trips through state_dict, PPO resume, and exporter."""
    from tools.train.train_ppo import RunningMeanStd, train_ppo
    from tools.robot.export_policy import apply_obs_norm_to_actor
    import torch.nn as nn

    rms = RunningMeanStd(shape=3, clip=0.0)
    rms.mean[:] = [1.0, -2.0, 0.5]
    rms.var[:] = [4.0, 9.0, 1.0]
    rms.count = 50.0
    sd = rms.state_dict()
    assert sd["clip"] == 0.0

    rms2 = RunningMeanStd(shape=3, clip=10.0)
    rms2.load_state_dict(sd)
    assert rms2.clip == 0.0

    extreme = np.array([1000.0, -1000.0, 500.0], dtype=np.float32)
    np.testing.assert_allclose(rms2.normalize(extreme), rms.normalize(extreme), atol=1e-6)
    assert np.max(np.abs(rms2.normalize(extreme))) > 100.0
    torch.testing.assert_close(rms2.normalize(torch.from_numpy(extreme)), rms.normalize(torch.from_numpy(extreme)))

    # Negative clip must be rejected both at construction and load_state_dict without mutating existing state
    with pytest.raises(ValueError, match="clip"):
        RunningMeanStd(shape=3, clip=-1.0)
    before = rms2.state_dict()
    with pytest.raises(ValueError, match="RMS"):
        rms2.load_state_dict(dict(sd, clip=-0.5))
    assert rms2.state_dict()["clip"] == before["clip"]

    # Exporter also rejects negative clip without mutating actor weights
    actor = nn.Sequential(nn.Linear(3, 2))
    w_before = actor[0].weight.clone()
    with pytest.raises(ValueError, match="obs_rms"):
        apply_obs_norm_to_actor(actor, {"obs_rms": dict(sd, clip=-1.0)})
    torch.testing.assert_close(actor[0].weight, w_before)

    # Full PPO checkpoint roundtrip with clip=0
    ckpt_path = tmp_path / "rms_noclip_ppo.pt"
    train_ppo(num_envs=1, rollout_steps=2, max_iterations=1, num_epochs=1, save_path=ckpt_path, device="cpu", verbose=False, terrain_mode="flat")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["obs_rms"]["clip"] = 0.0
    torch.save(ckpt, ckpt_path)
    res = train_ppo(num_envs=1, rollout_steps=2, max_iterations=1, num_epochs=1, resume=True, load_checkpoint=ckpt_path, save_path=ckpt_path, device="cpu", verbose=False, terrain_mode="flat")
    assert res["success"] is True
    resumed = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert resumed["obs_rms"]["clip"] == 0.0


def test_train_ppo_defaults_to_stairs_and_forwards_delay_to_eval_runner(monkeypatch, tmp_path):
    """Verify train_ppo defaults to curriculum (4 dedicated maps, hold 6) and forwards max_action_delay to eval_runner."""
    import inspect
    import tools.train.train_ppo as ppo_mod

    assert inspect.signature(ppo_mod.train_ppo).parameters["terrain_mode"].default == "curriculum"
    assert inspect.signature(ppo_mod.train_ppo).parameters["hold_iters"].default == 6

    created_delays = []
    orig_runner = ppo_mod.ParallelSimRunner

    class _DelaySpyRunner(orig_runner):
        def __init__(self, *args, **kwargs):
            created_delays.append((kwargs.get("num_envs"), kwargs.get("max_action_delay_steps", 0), kwargs.get("terrain_mode")))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(ppo_mod, "ParallelSimRunner", _DelaySpyRunner)
    save_p = tmp_path / "delay_ppo.pt"
    res = ppo_mod.train_ppo(
        num_envs=2,
        rollout_steps=4,
        mini_batch_size=4,
        max_iterations=1,
        num_epochs=1,
        max_action_delay=2,
        save_path=save_p,
        best_save_path=tmp_path / "delay_best.pt",
        device="cpu",
        verbose=False,
    )
    assert (2, 2, "curriculum") in created_delays
    assert (1, 2, "curriculum") in created_delays
    assert res["metrics"]["evaluation_protocol"]["max_action_delay"] == 2


@pytest.mark.parametrize("stage,steps", [(0, 750), (1, 900), (2, 1500), (3, 1200)])
def test_curriculum_protocol_has_shared_goal_and_horizon(stage, steps):
    import tools.train.train_ppo as ppo
    from sim.env.terrain_curriculum import stage_goal_xy

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=stage)
    assert protocol["version"] == (16 if stage == 3 else 17 if stage == 2 else 13)
    assert protocol["max_steps"] == steps
    assert protocol["goal_xy"] == list(stage_goal_xy(stage))
    assert protocol["goal_hold_s"] == 1.0 and protocol["strict_goal_selection"] is True
    assert protocol["foot_flatness_penalty"] == -4.0
    assert ppo.deterministic_eval_horizon(stage, "curriculum") == steps
    flat = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "flat", 37, True, stage=stage)
    assert flat["version"] == 7 and flat["max_steps"] == 500
    assert "goal_xy" not in flat and "strict_goal_selection" not in flat


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize("version", [3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("old_steps", [500, 750, 900, 1200])
def test_all_curriculum_stages_migrate_older_protocols(stage, version, old_steps):
    import tools.train.train_ppo as ppo

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=stage)
    legacy_fields = {"goal_xy", "goal_hold_s", "strict_goal_selection", "foot_flatness_penalty"} if version < 7 else set()
    old = {key: value for key, value in protocol.items() if key not in legacy_fields}
    old.update(version=version, max_steps=old_steps)
    previous = dict(stage=stage, protocol=old, det_distance_x=1.8, det_reward=4)
    candidate = dict(previous, protocol=protocol, det_distance_x=1.5, det_reward=2)
    expected = (True, "upgraded_curriculum_selection_protocol")
    if version >= 7 and old_steps != protocol["max_steps"] and not (stage == 2 and old_steps == 1200):
        expected = (False, "incompatible_evaluation_protocol")
    assert ppo.select_deterministic_candidate(candidate, previous) == expected
    assert ppo.select_deterministic_candidate(previous, candidate) == (False, "incompatible_evaluation_protocol")


@pytest.mark.parametrize("stage", range(4))
def test_v7_selection_requires_success_before_reward_ranking(stage):
    import tools.train.train_ppo as ppo

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=stage)
    previous = dict(stage=stage, protocol=protocol, det_distance_x=2.8, det_reward=1, det_success_rate=0)
    candidate = dict(previous, det_distance_x=2.4, det_reward=100)
    assert not ppo.select_deterministic_candidate(candidate, previous)[0]
    candidate["det_success_rate"] = 0.5
    assert ppo.select_deterministic_candidate(candidate, previous)[0]
    previous["det_success_rate"] = 0.5
    assert ppo.select_deterministic_candidate(candidate, previous)[0]


@pytest.mark.parametrize("stage", [0, 3])
def test_warmup_matches_actor_and_critic_to_scored_command(monkeypatch, tmp_path, stage):
    import tools.train.train_ppo as ppo

    samples = []
    original_action = ppo.ActorCritic.get_action_and_value

    def record_action(model, obs, *args, **kwargs):
        if kwargs.get("return_pre_tanh"):
            samples.append((obs[:, 6:9].cpu().numpy().copy(), kwargs["critic_obs"][:, 6:9].cpu().numpy().copy()))
        return original_action(model, obs, *args, **kwargs)

    class CheckCommands(ppo.ParallelSimRunner):
        def reset(self, *args, **kwargs):
            obs = super().reset(*args, **kwargs)
            if stage == 3:
                self.commands[1] = 0.0  # Planner braking outside the goal.
            else:
                self.commands[:, 0] = [0.25, 0.0]
            obs[:, 6:9] = self.commands
            return obs

        def step_arrays(self, actions):
            if len(samples) == 1:
                expected = 0.0298 if stage == 3 else 0.15 + 0.35 / 15
                np.testing.assert_allclose(self.commands[:, 0], [expected, 0.0], atol=1e-6)
            for observed in samples[-1]:
                np.testing.assert_array_equal(observed, self.commands)
            return super().step_arrays(actions)

    monkeypatch.setattr(ppo, "ParallelSimRunner", CheckCommands)
    monkeypatch.setattr(ppo.RunningMeanStd, "normalize", lambda self, raw: raw.copy())
    monkeypatch.setattr(ppo.ActorCritic, "get_action_and_value", record_action)
    ppo.train_ppo(num_envs=2, rollout_steps=1, max_iterations=2, dry_run=True, start_stage=stage,
                  stage3_mixed_spawn=False, stage3_subcurriculum=False, device="cpu", verbose=False,
                  save_path=tmp_path / "check_commands.pt")
    assert len(samples) == 2


def test_repeated_hold_scores_start_a_new_benchmark_once():
    from tools.train import train_ppo as ppo

    current = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=3)
    assert current["goal_hold_scoring"] == "completion_lump_sum"
    old = {k: v for k, v in current.items() if k != "goal_hold_scoring"}
    old["version"] = 14  # Last protocol before completion-only hold scoring.
    previous = dict(stage=3, protocol=old, det_distance_x=3.5, det_reward=5000)
    candidate = dict(previous, protocol=current, det_reward=100)
    assert ppo.select_deterministic_candidate(candidate, previous) == (True, "upgraded_curriculum_selection_protocol")
    assert not ppo.select_deterministic_candidate(previous, candidate)[0]
    assert not ppo.select_deterministic_candidate(candidate, candidate)[0]
    old["max_action_delay"] += 1
    assert not ppo.select_deterministic_candidate(candidate, previous)[0]


def test_training_velocity_warmup_preserves_goal_hold_across_rollouts(monkeypatch, tmp_path):
    import mujoco
    import tools.train.train_ppo as ppo

    stopped_ticks = []

    class GoalRunner(ppo.ParallelSimRunner):
        def reset(self, *args, **kwargs):
            super().reset(*args, **kwargs)
            self.datas[0].qpos[0] = 2.0
            mujoco.mj_forward(self.model, self.datas[0])
            return self.get_observations()

        def _step_subrange(self, *args):
            pass

        def step_arrays(self, actions):
            if self.in_goal_zone[0]:
                np.testing.assert_array_equal(self.commands[0], 0)
                stopped_ticks.append(True)
            return super().step_arrays(actions)

    monkeypatch.setattr(ppo, "ParallelSimRunner", GoalRunner)
    ppo.train_ppo(num_envs=1, rollout_steps=2, max_iterations=2, dry_run=True,
                  device="cpu", verbose=False, save_path=tmp_path / "goal_warmup.pt")
    assert len(stopped_ticks) == 3


def test_ppo_deterministic_evaluation_horizon_contract():
    import ast
    import inspect
    import tools.train.train_ppo as ppo

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True)
    assert protocol["version"] == 13
    assert protocol["max_steps"] == 750
    stage3_protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=3)
    assert stage3_protocol["version"] == 16
    assert stage3_protocol["foot_flatness_penalty"] == -4.0
    assert stage3_protocol["strict_goal_selection"] is True
    assert stage3_protocol["goal_xy"] == [3.7, 0.0]
    assert stage3_protocol["goal_hold_s"] == 1.0
    assert stage3_protocol["max_steps"] == 1200
    stage2_protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=2)
    assert stage2_protocol["version"] == 17
    assert stage2_protocol["max_steps"] == 1500
    assert ppo.evaluate_deterministic_rollout.__defaults__[2] == 500
    assert inspect.signature(ppo.evaluate_deterministic_rollout).parameters["max_steps"].default == 500
    tree = ast.parse(inspect.getsource(ppo.train_ppo))
    evaluation_calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name) and node.func.id == "evaluate_deterministic_rollout"]
    assert len(evaluation_calls) == 1
    assert next(kw.value.func.id for kw in evaluation_calls[0].keywords if kw.arg == "max_steps") == "deterministic_eval_horizon"


def test_stage3_longer_eval_replaces_short_horizon_best_baseline():
    import tools.train.train_ppo as ppo

    current = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=3)
    previous_protocol = {**current, "version": 3, "max_steps": 500}
    previous = {"stage": 3, "det_distance_x": 1.8, "det_reward": 2.0, "protocol": previous_protocol}
    candidate = {"stage": 3, "det_distance_x": 2.2, "det_reward": 1.0, "protocol": current}
    assert ppo.select_deterministic_candidate(candidate, previous) == (True, "upgraded_curriculum_selection_protocol")

    incompatible = {**candidate, "protocol": {**current, "obs_dim": 42}}
    assert ppo.select_deterministic_candidate(incompatible, previous) == (False, "incompatible_evaluation_protocol")


@pytest.mark.parametrize("terrain,stage", [("curriculum", 0), ("curriculum", 1),
                                          ("curriculum", 2), ("stairs", 3), ("curriculum", 3)])
def test_deterministic_protocol_pillar_settings_are_stage3_only(terrain, stage):
    import tools.train.train_ppo as ppo

    options = dict(model_path=ppo.DEFAULT_MODEL_PATH, terrain_mode=terrain, obs_dim=37,
                   squash_actions=True, stage=stage)
    nominal = ppo.deterministic_eval_protocol(**options)
    randomized = ppo.deterministic_eval_protocol(
        **options, randomize_pillars=True, pillar_density=0.8, pillar_jitter=0.04)
    pillar_keys = {"randomize_pillars", "pillar_density", "pillar_jitter"}
    assert not pillar_keys.intersection(nominal)
    if terrain == "curriculum" and stage == 3:
        assert randomized == dict(nominal, randomize_pillars=True, pillar_density=0.8, pillar_jitter=0.04)
    else:
        assert nominal["version"] == (17 if (terrain == "curriculum" and stage == 2) else 13 if terrain == "curriculum" else 7)
        assert nominal["max_steps"] == ppo.stage_max_episode_steps(stage, terrain)
        assert randomized == nominal


@pytest.mark.parametrize("old_success,new_success,old_dist,new_dist,old_reward,new_reward,improved", [
    (0.3, 0.7, 2.829, 2.429, 5.625, 5.79, True),
    (0.7, 0.3, 2.429, 2.829, 5.79, 8.0, False),
    (1.0, 1.0, 2.829, 2.429, 5.625, 5.79, True),
    (1.0, 1.0, 2.429, 2.829, 5.79, 5.625, False),
    (0.0, 0.0, np.nextafter(2.2, 0.0), 2.2, 100.0, -1.0, True),
    (0.0, 0.0, 2.0, 2.1, 100.0, -1.0, True),
    (0.0, 0.0, 2.0, 1.9, 1.0, 100.0, False),
    (None, float("nan"), 2.829, 2.429, 5.625, 5.79, False),
    (float("inf"), None, 2.429, 2.829, 5.79, 5.625, True),
])
def test_stage3_v7_selection_prioritizes_success_then_reward(
        old_success, new_success, old_dist, new_dist, old_reward, new_reward, improved):
    import tools.train.train_ppo as ppo

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=3)
    previous = dict(stage=3, protocol=protocol, det_success_rate=old_success,
                    det_distance_x=old_dist, det_reward=old_reward)
    candidate = dict(previous, det_success_rate=new_success, det_distance_x=new_dist, det_reward=new_reward)
    reason = "deterministic_improvement" if improved else "no_deterministic_improvement"
    assert ppo.select_deterministic_candidate(candidate, previous) == (improved, reason)


@pytest.mark.parametrize("old_version,old_steps,reason", [
    (3, 500, "upgraded_curriculum_selection_protocol"), (4, 900, "upgraded_curriculum_selection_protocol"),
    (5, 900, "upgraded_curriculum_selection_protocol"),
])
@pytest.mark.parametrize("changed", [None, "obs_dim", "max_action_delay", "squash_actions", "commands",
                                    "seeds", "friction", "model_path", "terrain_mode", "mode", "control_dt"])
def test_stage3_protocol_migration_preserves_benchmark_identity(old_version, old_steps, reason, changed):
    import tools.train.train_ppo as ppo

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True, stage=3)
    old_protocol = dict(protocol, version=old_version, max_steps=old_steps)
    old_protocol.pop("stage3_selection", None)
    old_protocol.pop("foot_flatness_penalty", None)
    if changed is not None:
        old_protocol[changed] = "different"
    new_protocol = dict(protocol, randomize_pillars=True, pillar_density=0.8, pillar_jitter=0.04)
    previous = dict(stage=3, protocol=old_protocol, det_distance_x=2.829, det_reward=5.625)
    candidate = dict(previous, protocol=new_protocol, det_distance_x=2.429, det_reward=5.79)
    expected = (True, reason) if changed is None else (False, "incompatible_evaluation_protocol")
    assert ppo.select_deterministic_candidate(candidate, previous) == expected


@pytest.mark.parametrize("change", [{"randomize_pillars": False}, {"pillar_density": 0.9},
                                    {"pillar_jitter": 0.03}, {"max_steps": 500}, {"version": 4},
                                    {"version": 5}, {"foot_flatness_penalty": -2.0}])
def test_stage3_v7_rejects_changed_pillar_benchmark_and_protocol_downgrades(change):
    import tools.train.train_ppo as ppo

    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True,
                                              stage=3, randomize_pillars=True)
    previous = dict(stage=3, protocol=protocol, det_distance_x=2.3, det_reward=1.0)
    candidate = dict(previous, protocol=dict(protocol, **change), det_reward=10.0)
    assert ppo.select_deterministic_candidate(candidate, previous) == (False, "incompatible_evaluation_protocol")


@pytest.mark.parametrize("stage,version", [(0, 3), (1, 3), (2, 3), (3, 4)])
def test_earlier_selection_protocols_keep_distance_first_ranking(stage, version):
    import tools.train.train_ppo as ppo

    previous = dict(stage=stage, protocol={"version": version, "terrain_mode": "curriculum"},
                    det_distance_x=2.829, det_reward=5.625, det_success_rate=0.0)
    candidate = dict(previous, det_distance_x=2.429, det_reward=5.79, det_success_rate=1.0)
    assert ppo.select_deterministic_candidate(candidate, previous) == (False, "no_deterministic_improvement")


@pytest.mark.parametrize("with_details", [False, True])
def test_stage3_training_records_optional_evaluation_details(monkeypatch, tmp_path, capsys, with_details):
    import tools.train.train_ppo as ppo

    calls = []
    details = {"det_success_rate": 2 / 3, "det_survival_rate": 1.0}

    def evaluate(*, return_details=False, **kwargs):
        calls.append(dict(kwargs, return_details=return_details))
        return (2.429, 5.79, details) if return_details else (2.429, 5.79)

    monkeypatch.setattr(ppo, "evaluate_deterministic_rollout", evaluate if with_details else
                        lambda **kwargs: (calls.append(kwargs) or (2.429, 5.79)))
    monkeypatch.setattr(ppo, "next_stage", lambda **kw: (kw["stage"], 0))
    path = tmp_path / "details_ppo.pt"
    result = ppo.train_ppo(num_envs=1, rollout_steps=2, mini_batch_size=2, num_epochs=1,
                           max_iterations=1, save_path=path, start_stage=3, device="cpu",
                           randomize_pillars=True, pillar_density=0.8, pillar_jitter=0.04)
    assert calls[0]["randomize_pillars"] is True
    assert calls[0]["pillar_density"] == 0.8 and calls[0]["pillar_jitter"] == 0.04
    assert calls[0].get("return_details", False) is with_details
    checkpoint = torch.load(tmp_path / "details_best.pt", weights_only=False)
    for key, value in details.items():
        assert result["metrics"][key] == (value if with_details else None)
        assert checkpoint["best_selection"][key] == (value if with_details else None)
        assert checkpoint["metrics"][key] == (value if with_details else None)
    output = capsys.readouterr().out
    assert "DetDistX:" in output and "DetRew:" in output and "| Succ:" in output
    assert ("DetSucc:" in output) is with_details


@pytest.mark.parametrize("log_ratio,lr_factor", [(0.1, 1.5), (0.2, 1.0), (0.22, 1 / 1.5)])
def test_adaptive_kl_reduces_lr_inside_old_deadband(monkeypatch, tmp_path, log_ratio, lr_factor):
    import tools.train.train_ppo as ppo

    original = ppo.ActorCritic.get_action_and_value

    def shifted_log_prob(self, obs, action=None, **kwargs):
        result = original(self, obs, action, **kwargs)
        if action is not None:
            return result[0], result[1] + log_ratio, *result[2:]
        return result

    monkeypatch.setattr(ppo.ActorCritic, "get_action_and_value", shifted_log_prob)
    result = ppo.train_ppo(num_envs=1, rollout_steps=2, mini_batch_size=2, num_epochs=1,
                           max_iterations=1, learning_rate=3e-4, target_kl=0.015, symmetry_coef=0.0,
                           stand_first=True, terrain_mode="flat", device="cpu", verbose=False,
                           save_path=tmp_path / "deadband_ppo.pt")
    assert result["metrics"]["approx_kl"] == pytest.approx(math.expm1(log_ratio) - log_ratio, abs=1e-6)
    assert result["metrics"]["learning_rate"] == pytest.approx(3e-4 * lr_factor)


@pytest.mark.parametrize("reset,saved_lr,target_kl,min_lr,max_lr,expected", [
    (True, 4.5e-4, 0.0, 1e-5, 1e-3, 1.5e-4),
    (False, 4.5e-4, 0.0, 1e-5, 1e-3, 4.5e-4),
    (True, 7.5e-5, 0.015, 1e-5, 1e-3, 7.5e-5),
    (True, None, 0.015, 1e-5, 1e-3, 1.5e-4),
    (True, float("nan"), 0.015, 1e-5, 1e-3, 1.5e-4),
    (True, float("inf"), 0.015, 1e-5, 1e-3, 1.5e-4),
    (True, 0.0, 0.015, 1e-5, 1e-3, 1.5e-4),
    (True, -1.0, 0.015, 1e-5, 1e-3, 1.5e-4),
    (True, 4.5e-4, 0.015, 2e-4, 1e-3, 2e-4),
    (False, 4.5e-4, 0.015, 1e-5, 2e-4, 2e-4),
])
def test_resume_lr_cap_depends_on_optimizer_reset(tmp_path, reset, saved_lr, target_kl, min_lr, max_lr, expected):
    import tools.train.train_ppo as ppo

    path = tmp_path / "resume_cap_ppo.pt"
    options = dict(num_envs=1, rollout_steps=1, max_iterations=1, num_epochs=0, stand_first=True,
                   terrain_mode="flat", device="cpu", verbose=False, save_path=path, learning_rate=1.5e-4)
    ppo.train_ppo(**options)
    checkpoint = torch.load(path, weights_only=False)
    if saved_lr is None:
        checkpoint.pop("learning_rate")
    else:
        checkpoint["learning_rate"] = saved_lr
    torch.save(checkpoint, path)
    result = ppo.train_ppo(**options, resume=True, reset_optimizer_on_resume=reset,
                           target_kl=target_kl, min_lr=min_lr, max_lr=max_lr)
    assert result["metrics"]["learning_rate"] == pytest.approx(expected)
    resumed = torch.load(path, weights_only=False)
    assert resumed["learning_rate"] == pytest.approx(expected)
    assert all(group["lr"] == pytest.approx(expected) for group in resumed["optimizer_state_dict"]["param_groups"])


def test_periodic_snapshots_preserve_prior_iterations_on_resume(tmp_path, capsys):
    import tools.train.train_ppo as ppo

    options = dict(num_envs=1, rollout_steps=1, num_epochs=0, stand_first=True, terrain_mode="flat",
                   device="cpu", save_path=tmp_path / "snap_ppo.pt", snapshot_interval=2, save_interval=3)
    ppo.train_ppo(**options, max_iterations=4)
    snapshots = sorted(tmp_path.glob("snap_iter*.pt"))
    assert [path.name for path in snapshots] == ["snap_iter0002.pt", "snap_iter0004.pt"]
    prior = {path: path.read_bytes() for path in snapshots}
    ppo.train_ppo(**options, max_iterations=2, resume=True)
    assert all(path.read_bytes() == data for path, data in prior.items())
    for iteration in (2, 4, 6):
        checkpoint = torch.load(tmp_path / f"snap_iter{iteration:04d}.pt", weights_only=False)
        assert checkpoint["iterations"] == iteration
        assert checkpoint["total_timesteps"] == iteration
        assert "optimizer_state_dict" in checkpoint and "best_selection" in checkpoint
    assert "[PPO] Snapshot checkpoint saved: snap_iter0006.pt (iter 6)" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.tmp*"))


@pytest.mark.parametrize("dry_run,snapshot_interval", [(False, 0), (True, 1)])
def test_periodic_snapshots_disabled_by_default_and_for_dry_runs(tmp_path, dry_run, snapshot_interval):
    from tools.train.train_ppo import train_ppo

    train_ppo(num_envs=1, rollout_steps=1, max_iterations=1, stand_first=True,
              terrain_mode="flat", device="cpu", verbose=False, dry_run=dry_run,
              save_path=tmp_path / "disabled_ppo.pt", snapshot_interval=snapshot_interval)
    assert not list(tmp_path.glob("*_iter*.pt"))


@pytest.mark.parametrize("options,message", [({"snapshot_interval": -1}, "snapshot_interval must be >= 0"),
                                          ({"pillar_refresh_interval": 0}, "pillar_refresh_interval must be >= 1")])
def test_training_checkpoint_and_pillar_intervals_validate_before_writes(tmp_path, options, message):
    from tools.train.train_ppo import train_ppo

    with pytest.raises(ValueError, match=message):
        train_ppo(save_path=tmp_path / "invalid_ppo.pt", **options)
    assert not list(tmp_path.iterdir())


def test_cli_forwards_checkpoint_and_pillar_intervals(monkeypatch):
    import tools.train.train_ppo as ppo

    captured = []
    monkeypatch.setattr(ppo, "train_ppo", lambda **kwargs: captured.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["train_ppo.py"])
    ppo.main()
    assert captured[-1]["snapshot_interval"] == 0 and captured[-1]["pillar_refresh_interval"] == 20
    monkeypatch.setattr(sys, "argv", ["train_ppo.py", "--snapshot-interval", "100", "--pillar-refresh-interval", "5"])
    ppo.main()
    assert captured[-1]["snapshot_interval"] == 100 and captured[-1]["pillar_refresh_interval"] == 5


@pytest.mark.parametrize("prob", [-0.01, 1.01, float("nan"), float("inf")])
def test_stage3_flat_retention_training_validates_before_writes(tmp_path, prob):
    from tools.train.train_ppo import train_ppo

    with pytest.raises(ValueError, match="stage3_flat_retention_prob"):
        train_ppo(save_path=tmp_path / "invalid.pt", stage3_flat_retention_prob=prob)
    assert not list(tmp_path.iterdir())


def test_cli_forwards_and_validates_stage3_flat_retention_probability(monkeypatch):
    import tools.train.train_ppo as ppo

    captured = []
    monkeypatch.setattr(ppo, "train_ppo", lambda **kwargs: captured.append(kwargs))
    for args, expected in [([], 0.0), (["--stage3-flat-retention-prob", "0.35"], 0.35)]:
        monkeypatch.setattr(sys, "argv", ["train_ppo.py", *args])
        ppo.main()
        assert captured[-1]["stage3_flat_retention_prob"] == expected
    for invalid in ("-0.01", "1.01", "nan"):
        monkeypatch.setattr(sys, "argv", ["train_ppo.py", "--stage3-flat-retention-prob", invalid])
        with pytest.raises(SystemExit) as exc:
            ppo.main()
        assert exc.value.code == 2
    assert len(captured) == 2


def test_runner_mean_heel_rate_fallback_history_and_reset():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(num_envs=3, num_threads=1, terrain_mode="curriculum")
    try:
        assert runner.get_mean_heel_rate() == 0.0
        assert runner.completed_heel_rates.maxlen == 100
        runner.ep_stance_heel_steps[:] = [1, 6, 0]
        runner.ep_stance_samples[:] = [4, 8, 0]
        assert runner.get_mean_heel_rate() == 0.5
        runner.completed_heel_rates.extend([0.2, 0.4])
        assert runner.get_mean_heel_rate() == pytest.approx(0.3)
        runner.reset_env(0)
        np.testing.assert_array_equal(runner.ep_stance_heel_steps, [0, 6, 0])
        np.testing.assert_array_equal(runner.ep_stance_samples, [0, 8, 0])
        runner.set_stage(1)
        assert not runner.completed_heel_rates
        np.testing.assert_array_equal(runner.ep_stance_heel_steps, 0)
        np.testing.assert_array_equal(runner.ep_stance_samples, 0)
    finally:
        runner.close()


def test_training_heel_metric_log_and_retention_eval_isolation(monkeypatch, tmp_path, capsys):
    import re
    import tools.train.train_ppo as ppo

    created = []
    original_runner = ppo.ParallelSimRunner

    class RunnerSpy(original_runner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self.stage3_flat_retention_prob)

        def get_mean_heel_rate(self):
            return 0.375

    monkeypatch.setattr(ppo, "ParallelSimRunner", RunnerSpy)
    monkeypatch.setattr(ppo, "evaluate_deterministic_rollout", lambda **kwargs: (0.3, 1.0))
    result = ppo.train_ppo(num_envs=1, rollout_steps=2, mini_batch_size=2, max_iterations=1,
                           num_epochs=1, start_stage=3, terrain_mode="curriculum", device="cpu",
                           stage3_flat_retention_prob=0.35, save_path=tmp_path / "heel_ppo.pt")
    assert created == [0.35, 0.0]
    assert result["metrics"]["mean_heel_rate"] == 0.375
    output = capsys.readouterr().out
    assert re.search(r"\| Clr: \d+\.\dmm \| Heel: 38% \|", output)
    assert re.search(r"\| Succ: \d+% \| Fail\(z/t/y/e/c\): \d+/\d+/\d+/\d+/\d+", output)


def test_stage3_train_and_eval_runners_use_mixed_spawns_and_1200_step_horizon(monkeypatch, tmp_path):
    import tools.train.train_ppo as ppo

    created = []
    original_runner = ppo.ParallelSimRunner

    class RunnerSpy(original_runner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append((kwargs.get("stage3_mixed_spawn", False), self.max_episode_steps))

    eval_calls = []
    monkeypatch.setattr(ppo, "ParallelSimRunner", RunnerSpy)
    monkeypatch.setattr(
        ppo,
        "evaluate_deterministic_rollout",
        lambda **kwargs: (eval_calls.append(kwargs) or (0.3, 1.0)),
    )
    result = ppo.train_ppo(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        rollout_steps=2,
        mini_batch_size=2,
        max_iterations=1,
        num_epochs=1,
        start_stage=3,
        terrain_mode="curriculum",
        save_path=tmp_path / "stage3_ppo.pt",
        best_save_path=tmp_path / "stage3_best.pt",
        device="cpu",
        verbose=False,
    )
    assert result["success"]
    assert created == [(True, 1200), (False, 1200)]
    assert eval_calls[0]["max_steps"] == 1200
    assert result["metrics"]["evaluation_protocol"]["max_steps"] == 1200


def test_stage3_deterministic_eval_default_extends_reused_runner_timeout(monkeypatch):
    import tools.train.train_ppo as ppo
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        stage=3,
        terrain_mode="curriculum",
        max_episode_steps=500,
        num_threads=1,
    )
    try:
        seen_horizons = []
        monkeypatch.setattr(runner, "reset", lambda: np.zeros((1, 37), dtype=np.float32))
        monkeypatch.setattr(runner, "_nav_active", lambda: True)

        def finish_episode(actions):
            seen_horizons.append(runner.max_episode_steps)
            info = {"terminal_distances_x": np.array([2.2], dtype=np.float32)}
            return (
                np.zeros((1, 37), dtype=np.float32),
                np.zeros(1, dtype=np.float32),
                np.ones(1, dtype=bool),
                info,
            )

        monkeypatch.setattr(runner, "step_arrays", finish_episode)
        model = ppo.ActorCritic(obs_dim=37, action_dim=8, hidden_dim=32, critic_obs_dim=48)
        rms = ppo.RunningMeanStd(shape=37)
        ppo.evaluate_deterministic_rollout(
            model=model,
            obs_rms=rms,
            model_path="src/robot/cyberduck_v2.xml",
            stage=3,
            terrain_mode="curriculum",
            eval_runner=runner,
            num_episodes=1,
            commands=[0.22],
            seeds=[0],
        )
        assert seen_horizons == [1200]
    finally:
        runner.close()


@pytest.mark.parametrize("live_delay,eval_delay", [(2, 0), (0, 3)])
def test_borrowed_stage3_eval_uses_requested_delay_and_restores_queue(monkeypatch, live_delay, eval_delay):
    from tools.train import train_ppo as ppo

    runner = ppo.ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
                                   max_action_delay_steps=live_delay)
    try:
        queue = runner.action_delay_buffer
        queue.fill(.125)
        original_delay = runner.env_action_delay.copy()
        observed = []
        step = runner.step_arrays

        def sample(actions):
            observed.append((runner.max_action_delay_steps, runner.action_delay_buffer.shape[1],
                             int(runner.env_action_delay[0])))
            return step(actions)

        monkeypatch.setattr(runner, 'step_arrays', sample)
        kwargs = dict(model=ppo.ActorCritic(runner.obs_dim, runner.action_dim, hidden_dim=32),
                      obs_rms=ppo.RunningMeanStd(runner.obs_dim), model_path=runner.model_path,
                      stage=3, max_steps=8, num_episodes=1, seeds=[2], max_action_delay=eval_delay)
        expected = ppo.evaluate_deterministic_rollout(**kwargs)
        result = ppo.evaluate_deterministic_rollout(**kwargs, eval_runner=runner)
        assert observed == [(eval_delay, eval_delay + 1, eval_delay)] * 8
        np.testing.assert_allclose(result, expected, atol=1e-6)
        assert runner.max_action_delay_steps == live_delay and runner.action_delay_buffer is queue
        np.testing.assert_array_equal(queue, .125)
        np.testing.assert_array_equal(runner.env_action_delay, original_delay)
    finally:
        runner.close()


@pytest.mark.parametrize('change', ['decimation', 'planner', 'terrain_mode', 'model_path', 'embed_phase_clock'])
def test_borrowed_stage3_eval_rejects_incompatible_benchmark(change):
    from tools.train import train_ppo as ppo

    runner = ppo.ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode='curriculum',
                                   decimation=5 if change == 'decimation' else 10)
    try:
        if change == 'planner':
            runner.nav_planner.cfg.max_vx = 0.05
        elif change == 'terrain_mode':
            runner.terrain_mode = 'flat'
        elif change == 'model_path':
            runner.model_path = runner.model_path.with_name('different.xml')
        elif change == 'embed_phase_clock':
            runner.embed_phase_clock = False
        with pytest.raises(ValueError, match='control_dt|planner|terrain_mode|model_path|embed_phase_clock'):
            ppo.evaluate_deterministic_rollout(
                ppo.ActorCritic(runner.obs_dim, runner.action_dim, hidden_dim=32),
                ppo.RunningMeanStd(runner.obs_dim), ppo.DEFAULT_MODEL_PATH, stage=3,
                max_steps=1, num_episodes=1, eval_runner=runner,
            )
    finally:
        runner.close()


@pytest.mark.parametrize("stage", [2, 3])
def test_borrowed_eval_isolates_training_physics_sensors_and_reward_config(stage):
    from tools.train import train_ppo as ppo

    cfg = ppo.MicroDuck8DoFConfig()
    cfg.REWARD_WEIGHTS["tracking_lin_vel"] = 1000.0
    options = dict(walk_min_z=0.30, kp=20, kd=0.5, encoder_bias_rad=0.01, imu_mount_max_rad=0.02,
                   delay_joint_vel_obs=True, enable_auto_recovery=True, allow_teleport_assist=True,
                   enable_limp_fall=True, enable_battery_sag=True, enable_head_ema_penalty=True)
    runner = ppo.ParallelSimRunner(num_envs=1, stage=stage, terrain_mode="curriculum", cfg=cfg,
                                   randomize_pillars=True, pillar_density=0.65, **options)
    try:
        original = runner.model.geom_pos.copy()
        kwargs = dict(model=ppo.ActorCritic(37, 8, hidden_dim=32), obs_rms=ppo.RunningMeanStd(37),
                      model_path=runner.model_path, stage=stage, max_steps=12, num_episodes=2, return_details=True)
        fresh = ppo.evaluate_deterministic_rollout(**kwargs)
        borrowed = ppo.evaluate_deterministic_rollout(**kwargs, eval_runner=runner)
        np.testing.assert_allclose(borrowed[:2], fresh[:2], atol=1e-6)
        assert borrowed[2] == fresh[2]
        assert runner.cfg is cfg and runner.randomize_pillars_enabled
        assert all(getattr(runner, k) == value for k, value in options.items())
        np.testing.assert_array_equal(runner.model.geom_pos, original)
    finally:
        runner.close()


@pytest.mark.parametrize("stair_step_h", [0.004, 0.006])
@pytest.mark.parametrize("fail_during_eval", [False, True])
def test_stage3_deterministic_eval_restores_borrowed_terrain(
    monkeypatch, stair_step_h, fail_during_eval,
):
    import tools.train.train_ppo as ppo
    from sim.env.run_parallel_sim import ParallelSimRunner

    model_path = ppo.DEFAULT_MODEL_PATH
    runner = ParallelSimRunner(
        model_path=str(model_path), num_envs=1, num_threads=1, stage=3,
        terrain_mode="curriculum", stair_step_h=stair_step_h,
    )
    try:
        stair_geom = runner.model.geom("stair_step_1")
        runner.model.geom("pillar_l3_left").pos[1] += 0.02
        runner.model.geom("arena_goal_pad").size[0] += 0.01
        original_geom_pos = runner.model.geom_pos.copy()
        original_geom_size = runner.model.geom_size.copy()
        assert stair_geom.pos[2] + stair_geom.size[2] == pytest.approx(stair_step_h)
        benchmark_heights = []
        step_arrays = runner.step_arrays

        def record_terrain(actions):
            benchmark_heights.append((stair_geom.pos[2] + stair_geom.size[2], runner.stair_step_h))
            if fail_during_eval and len(benchmark_heights) == 2:
                raise RuntimeError("evaluation step failed")
            return step_arrays(actions)

        monkeypatch.setattr(runner, "step_arrays", record_terrain)
        policy = ppo.ActorCritic(obs_dim=runner.obs_dim, action_dim=runner.action_dim, hidden_dim=32)
        obs_rms = ppo.RunningMeanStd(shape=runner.obs_dim)
        eval_kwargs = dict(
            model=policy, obs_rms=obs_rms, model_path=model_path, stage=3,
            eval_runner=runner, max_steps=1, num_episodes=2, seeds=[1, 0], randomize_pillars=True,
        )
        if fail_during_eval:
            with pytest.raises(RuntimeError, match="evaluation step failed"):
                ppo.evaluate_deterministic_rollout(**eval_kwargs)
        else:
            assert np.isfinite(ppo.evaluate_deterministic_rollout(**eval_kwargs)).all()

        assert runner.stair_step_h == stair_step_h
        np.testing.assert_array_equal(runner.model.geom_pos, original_geom_pos)
        np.testing.assert_array_equal(runner.model.geom_size, original_geom_size)
        assert [height for height, _ in benchmark_heights] == pytest.approx([0.010, 0.010])
        assert [override for _, override in benchmark_heights] == [None, None]
    finally:
        runner.close()


@pytest.mark.parametrize("fail_during_eval", [False, True])
def test_deterministic_eval_restores_reused_runner_cohorts_dynamics_and_data(
    monkeypatch, fail_during_eval,
):
    import mujoco
    import tools.train.train_ppo as ppo
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        model_path=str(ppo.DEFAULT_MODEL_PATH), num_envs=1, num_threads=1,
        stage=3, terrain_mode="curriculum", friction_range=(0.7, 0.8),
    )

    def snapshot_data(data):
        values = {}
        for name in dir(data):
            if name.startswith("_"):
                continue
            value = getattr(data, name)
            if isinstance(value, np.ndarray):
                values[name] = value.copy()
            elif isinstance(value, (bool, int, float, np.integer, np.floating)):
                values[name] = value
        return values

    try:
        for name, records in runner.completed_stage3_cohorts.items():
            records.append({"cohort": name, "success": False})
        cohort_map = runner.completed_stage3_cohorts
        cohort_refs = dict(cohort_map)
        cohort_snapshot = {
            name: [dict(record) for record in records]
            for name, records in cohort_map.items()
        }

        floor_gid = runner.floor_gid
        runner.friction_range = (0.63, 0.63)
        runner.model.geom_friction[floor_gid, 0] = 0.63
        mujoco.mj_setConst(runner.model, runner._dynamics_data)
        dynamics_arrays = ("geom_friction", "body_mass", "body_inertia", "body_ipos")
        dynamics_snapshot = {
            name: getattr(runner.model, name).copy() for name in dynamics_arrays
        }
        geometry_snapshot = {
            name: getattr(runner.model, name).copy()
            for name in ("geom_pos", "geom_size")
        }
        data_objects = list(runner.datas) + [runner._dynamics_data]
        data_snapshot = [snapshot_data(data) for data in data_objects]

        step_arrays = runner.step_arrays

        def step_then_maybe_raise(actions):
            result = step_arrays(actions)
            assert runner.curriculum_stage == 2
            assert all(not records for records in runner.completed_stage3_cohorts.values())
            assert runner.model.geom_friction[floor_gid, 0] == pytest.approx(1.2)
            assert not np.array_equal(runner.datas[0].qpos, data_snapshot[0]["qpos"])
            if fail_during_eval:
                raise RuntimeError("evaluation step failed")
            return result

        monkeypatch.setattr(runner, "step_arrays", step_then_maybe_raise)
        model = ppo.ActorCritic(obs_dim=runner.obs_dim, action_dim=runner.action_dim, hidden_dim=32)
        obs_rms = ppo.RunningMeanStd(shape=runner.obs_dim)
        kwargs = dict(
            model=model, obs_rms=obs_rms, model_path=ppo.DEFAULT_MODEL_PATH,
            stage=2, terrain_mode="curriculum", eval_runner=runner,
            max_steps=1, num_episodes=1, commands=[0.22], seeds=[1],
        )
        if fail_during_eval:
            with pytest.raises(RuntimeError, match="evaluation step failed"):
                ppo.evaluate_deterministic_rollout(**kwargs)
        else:
            assert np.isfinite(ppo.evaluate_deterministic_rollout(**kwargs)).all()

        assert runner.completed_stage3_cohorts is cohort_map
        assert set(runner.completed_stage3_cohorts) == set(cohort_snapshot)
        for name, records in cohort_refs.items():
            assert runner.completed_stage3_cohorts[name] is records
            assert list(records) == cohort_snapshot[name]
        for name, expected in dynamics_snapshot.items():
            np.testing.assert_array_equal(getattr(runner.model, name), expected)
        for name, expected in geometry_snapshot.items():
            np.testing.assert_array_equal(getattr(runner.model, name), expected)
        assert runner.curriculum_stage == 3
        assert runner.friction_range == (0.63, 0.63)
        for data, expected in zip(data_objects, data_snapshot):
            actual = snapshot_data(data)
            assert actual.keys() == expected.keys()
            for name, value in expected.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(actual[name], value, err_msg=name)
                else:
                    assert actual[name] == value, name
    finally:
        runner.close()


@pytest.mark.parametrize("height,retention", [(0.004, 1.0), (0.006, 0.0)])
@pytest.mark.parametrize("fail", [False, True])
def test_borrowed_stage3_eval_starts_full_course_and_resumes_the_next_step(
    monkeypatch, height, retention, fail,
):
    from tools.train import train_ppo as ppo

    options = dict(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
                   stair_step_h=height, max_action_delay_steps=2, enable_auto_recovery=True,
                   enable_limp_fall=True, enable_head_ema_penalty=True, randomize_pillars=True)
    runner, control = (ppo.ParallelSimRunner(**options) for _ in range(2))
    try:
        action = np.full((1, 8), 0.1, np.float32)
        for sim in (runner, control):
            for _ in range(3):
                assert not sim.step_arrays(action)[2][0]
            sim.stage3_mixed_spawn = True
            sim.stage3_flat_retention_prob = retention
            sim.completed_ep_lens.append(27)
            sim.completed_stage3_cohorts["full"].append(
                dict(distance_x=3.7, terminal_x=3.7, success=True, tilt=False, terminal_reason="goal")
            )
        live_cohorts = runner.completed_stage3_cohorts
        commands = runner.commands
        scanner = runner.head_scanners[0]
        original_step = runner.step_arrays
        starts = []

        def benchmark_step(actions):
            starts.append((runner.datas[0].qpos[0], bool(runner.ep_goal_task[0])))
            result = original_step(actions)
            assert result[2][0]
            assert len(runner.completed_stage3_cohorts["full"]) == len(starts)
            if fail:
                raise RuntimeError("interrupted evaluation")
            return result

        monkeypatch.setattr(runner, "step_arrays", benchmark_step)
        kwargs = dict(model=ppo.ActorCritic(runner.obs_dim, runner.action_dim, hidden_dim=32),
                      obs_rms=ppo.RunningMeanStd(runner.obs_dim), model_path=runner.model_path,
                      stage=3, eval_runner=runner, max_steps=1, num_episodes=3, randomize_pillars=True)
        if fail:
            with pytest.raises(RuntimeError, match="interrupted evaluation"):
                ppo.evaluate_deterministic_rollout(**kwargs)
        else:
            ppo.evaluate_deterministic_rollout(**kwargs)
        assert starts == [(0.0, True)] * (1 if fail else 3)
        assert runner.stage3_mixed_spawn and runner.stage3_flat_retention_prob == retention
        assert runner.commands is commands and runner.head_scanners[0] is scanner
        assert runner.completed_ep_lens == control.completed_ep_lens
        assert runner.completed_stage3_cohorts is live_cohorts
        assert runner.completed_stage3_cohorts == control.completed_stage3_cohorts
        for name, expected in vars(control).items():
            if isinstance(expected, np.ndarray):
                np.testing.assert_array_equal(getattr(runner, name), expected, err_msg=name)
        actual = original_step(action)
        expected = control.step_arrays(action)
        for a, b in zip(actual[:3], expected[:3]):
            np.testing.assert_allclose(a, b, atol=1e-7)
        assert actual[3]["invalid_displacement_count"] == expected[3]["invalid_displacement_count"] == 0
        assert actual[3]["delta_root_x_mean"] == pytest.approx(expected[3]["delta_root_x_mean"])
        assert actual[3]["reward_components"] == pytest.approx(expected[3]["reward_components"])
    finally:
        runner.close()
        control.close()


def test_cli_can_disable_stage3_mixed_spawns(monkeypatch):
    import tools.train.train_ppo as ppo

    captured = []
    monkeypatch.setattr(ppo, "train_ppo", lambda **kwargs: captured.append(kwargs))
    monkeypatch.setattr(sys, "argv", ["train_ppo.py"])
    ppo.main()
    assert captured[-1]["stage3_mixed_spawn"] is True
    monkeypatch.setattr(sys, "argv", ["train_ppo.py", "--no-stage3-mixed-spawn"])
    ppo.main()
    assert captured[-1]["stage3_mixed_spawn"] is False


def test_deterministic_rollout_keeps_stage1_guided_commands_closed_loop():
    import math
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner
    from tools.train.train_ppo import ActorCritic, RunningMeanStd, evaluate_deterministic_rollout

    class DriftingRunner(ParallelSimRunner):
        def __init__(self):
            super().__init__(num_envs=1, stage=1, terrain_mode="curriculum", decimation=10, num_threads=1)
            self.guidance_commands = []
            self._drift_step = 0

        def _step_subrange(self, indices, targets):
            yaw, root_y = ((0.20, 0.10), (-0.20, -0.10))[min(self._drift_step, 1)]
            d = self.datas[0]
            d.qpos[1] = root_y
            d.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
            mujoco.mj_forward(self.model, d)
            self._drift_step += 1

        def update_straight_guidance_commands(self, *args, **kwargs):
            super().update_straight_guidance_commands(*args, **kwargs)
            self.guidance_commands.append(self.commands[0].copy())

    runner = DriftingRunner()
    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=8, squash_actions=True)
    obs_rms = RunningMeanStd(shape=37)
    try:
        evaluate_deterministic_rollout(
            model=model,
            obs_rms=obs_rms,
            model_path=REPO_ROOT / "src/robot/cyberduck_v2.xml",
            stage=1,
            terrain_mode="curriculum",
            cmd_vx=0.22,
            eval_runner=runner,
            num_episodes=1,
            commands=[0.22],
            seeds=[0],
            max_steps=2,
        )
        assert len(runner.guidance_commands) >= 3
        commands = np.asarray(runner.guidance_commands[-3:])
        np.testing.assert_allclose(commands[:, 0], 0.22, atol=1e-6)
        np.testing.assert_allclose(commands[:, 1], 0.0, atol=1e-6)
        assert np.all(np.abs(commands[1:, 2]) >= 0.05)
        assert commands[1, 2] < 0.0 < commands[2, 2]
    finally:
        runner.close()


@pytest.mark.parametrize("terrain_mode,expected_limit", [("curriculum", 750), ("flat", 500), ("stairs", 500)])
def test_ppo_training_episode_horizon_is_explicit_and_local(terrain_mode, expected_limit):
    import ast
    import inspect
    import tools.train.train_ppo as ppo

    tree = ast.parse(inspect.getsource(ppo.train_ppo))
    training_runner = next(node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == "runner" for target in node.targets))
    limits = [kw.value for kw in training_runner.keywords if kw.arg == "max_episode_steps"]
    assert len(limits) == 1, "Training must explicitly select its episode horizon"
    expression = ast.Expression(body=limits[0])
    assert eval(compile(expression, "<training horizon>", "eval"), {"terrain_mode": terrain_mode, "current_stage": 0,
                                                               "stage_max_episode_steps": ppo.stage_max_episode_steps}) == expected_limit
    assert inspect.signature(ppo.ParallelSimRunner).parameters["max_episode_steps"].default == 500


@pytest.mark.parametrize("nav_state,stand_still,expected", [
    (True, False, [0.20, 0.0, 0.45]),
    (False, False, [0.18, 0.0, 0.0]),
    (None, False, [0.18, 0.0, 0.0]),
    (True, True, [0.0, 0.0, 0.0]),
])
def test_ppo_eval_step_zero_command_contract(nav_state, stand_still, expected):
    from types import SimpleNamespace
    from tools.train.train_ppo import ActorCritic, RunningMeanStd, evaluate_deterministic_rollout

    commands_seen = []
    policy_obs = []

    class EvalRunner:
        num_envs = 1
        curriculum_stage = 2
        rng = np.random.default_rng(42)
        friction_range = (1.1, 1.6)
        commands = np.zeros((1, 3), dtype=np.float32)
        datas = [SimpleNamespace(qpos=np.zeros(3))]

        def reset(self):
            self.commands[0] = [0.20, 0.0, 0.45]
            return self._extract_obs(0)[None, :]

        def _extract_obs(self, index):
            obs = np.zeros(37, dtype=np.float32)
            obs[6:9] = self.commands[index]
            return obs

        def step_arrays(self, actions):
            commands_seen.append(self.commands[0].copy())
            return self._extract_obs(0)[None, :], np.ones(1), np.zeros(1, dtype=bool), {}

    runner = EvalRunner()
    # A non-callable legacy attribute must also behave as navigation inactive.
    runner._nav_active = (lambda: np.bool_(nav_state)) if nav_state is not None else True
    model = ActorCritic(obs_dim=37, action_dim=8, hidden_dim=16)
    rms = RunningMeanStd(shape=37)
    original_normalize = rms.normalize

    def record_normalize(obs):
        policy_obs.append(obs[0, 6:9].copy())
        return original_normalize(obs)

    rms.normalize = record_normalize
    evaluate_deterministic_rollout(model, rms, "unused.xml", stage=2, stand_still=stand_still,
                                   max_steps=3, num_episodes=1, commands=[0.18], eval_runner=runner)
    assert len(commands_seen) == len(policy_obs) == 3
    for command in commands_seen + policy_obs:
        np.testing.assert_allclose(command, expected, atol=1e-6)


def test_ppo_rollout_logs_accumulated_terminal_reasons(monkeypatch, tmp_path, capsys):
    import tools.train.train_ppo as ppo

    original_runner = ppo.ParallelSimRunner

    class DiagnosticRunner(original_runner):
        def __init__(self, *args, **kwargs):
            self.steps_seen = 0
            super().__init__(*args, **kwargs)

        def step_arrays(self, actions):
            obs, rewards, dones, info = super().step_arrays(actions)
            # Distinct per-step counts expose overwrites and cross-iteration leaks.
            multiplier = self.steps_seen % 2 + 1
            info["terminal_reason_counts"] = {
                "z": multiplier, "tilt": 2 * multiplier, "yaw": 3 * multiplier,
                "edge": 4 * multiplier, "corridor": 5 * multiplier, "stall": 6 * multiplier,
            }
            self.steps_seen += 1
            return obs, rewards, dones, info

        def get_success_rate(self, min_distance_x):
            return 0.625

    monkeypatch.setattr(ppo, "ParallelSimRunner", DiagnosticRunner)
    monkeypatch.setattr(ppo, "next_stage", lambda **kw: (kw["stage"], 0))
    ppo.train_ppo(num_envs=1, rollout_steps=2, max_iterations=2, dry_run=True, device="cpu",
                  save_path=tmp_path / "diagnostics_ppo.pt", log_interval=1)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[Iteration ")]
    assert len(lines) == 2
    assert all("| Succ: 62% | Fail(z/t/y/e/c): 3/6/9/12/15" in line for line in lines)
    assert all("| Stall: 18" in line for line in lines)


def test_ppo_checkpoint_preserves_stage3_cohort_stall_stats(monkeypatch, tmp_path, capsys):
    import tools.train.train_ppo as ppo

    original_runner = ppo.ParallelSimRunner

    class DiagnosticRunner(original_runner):
        def step_arrays(self, actions):
            result = super().step_arrays(actions)
            records = self.completed_stage3_cohorts["transfer"]
            records.extend(
                dict(distance_x=0.4, terminal_x=2.5, episode_length=steps,
                     success=False, tilt=False, terminal_reason=reason)
                for steps, reason in ((150, "stall"), (1200, "timeout"))
            )
            return result

    monkeypatch.setattr(ppo, "ParallelSimRunner", DiagnosticRunner)
    save_path = tmp_path / "cohorts_ppo.pt"
    result = ppo.train_ppo(start_stage=3, num_envs=1, rollout_steps=1, max_iterations=1,
                           dry_run=True, device="cpu", verbose=True, save_path=save_path)
    checkpoint = torch.load(save_path, map_location="cpu", weights_only=False)
    stats = checkpoint["metrics"]["stage3_cohort_stats"]
    assert stats == result["metrics"]["stage3_cohort_stats"]
    assert stats["transfer"]["episodes"] == 2
    assert stats["transfer"]["episode_length"] == 675
    assert stats["transfer"]["stall_rate"] == 0.5
    assert stats["transfer"]["terminal_reason_counts"]["stall"] == 1
    assert stats["transfer"]["terminal_reason_counts"]["timeout"] == 1
    assert stats["tread_step1"]["terminal_reason_counts"]["stall"] == 0
    transfer_log = capsys.readouterr().out.split("transfer: n=2", 1)[1].split(" | ", 1)[0]
    assert "stall=50%" in transfer_log


@pytest.mark.parametrize("posture_mode_name", ["SIT", "LIE"])
def test_borrowed_eval_normalizes_posture_mode_and_custom_nav_goal(posture_mode_name):
    from sim.env.env_config import LocomotionMode
    from tools.train import train_ppo as ppo

    torch.manual_seed(11)
    posture_mode = getattr(LocomotionMode, posture_mode_name)
    clean_runner = ppo.ParallelSimRunner(
        num_envs=1,
        num_threads=1,
        stage=3,
        terrain_mode="curriculum",
        friction_range=(1.2, 1.2),
        randomize_pillars=False,
        nav_goal_xy=None,
    )
    borrowed = ppo.ParallelSimRunner(
        num_envs=1,
        num_threads=1,
        stage=3,
        terrain_mode="curriculum",
        friction_range=(0.7, 0.7),
        randomize_pillars=True,
        nav_goal_xy=(3.7, 0.6),
        zero_cmd_prob=0.5,
        turn_in_place_prob=0.5,
        posture_ramp_s=0.5,
    )
    try:
        model = ppo.ActorCritic(clean_runner.obs_dim, clean_runner.action_dim, hidden_dim=32)
        obs_rms = ppo.RunningMeanStd(clean_runner.obs_dim)

        clean_x, clean_rew, clean_details = ppo.evaluate_deterministic_rollout(
            model=model,
            obs_rms=obs_rms,
            model_path=clean_runner.model_path,
            stage=3,
            terrain_mode="curriculum",
            max_steps=15,
            num_episodes=2,
            commands=[0.18, 0.18],
            seeds=[0, 1],
            eval_runner=clean_runner,
            return_details=True,
        )

        borrowed.set_cmd_modes(posture_mode)
        borrowed.posture_blend[:] = 0.4
        borrowed_cmds_ref = borrowed.cmd_modes
        borrowed_blend_ref = borrowed.posture_blend
        orig_modes = borrowed.cmd_modes.copy()
        orig_blend = borrowed.posture_blend.copy()
        orig_goal = borrowed.nav_goal_xy

        det_x, det_rew, det_details = ppo.evaluate_deterministic_rollout(
            model=model,
            obs_rms=obs_rms,
            model_path=borrowed.model_path,
            stage=3,
            terrain_mode="curriculum",
            max_steps=15,
            num_episodes=2,
            commands=[0.18, 0.18],
            seeds=[0, 1],
            eval_runner=borrowed,
            return_details=True,
        )

        assert det_x == pytest.approx(clean_x, abs=1e-6)
        assert det_rew == pytest.approx(clean_rew, abs=1e-6)
        assert det_details == clean_details

        assert borrowed.cmd_modes is borrowed_cmds_ref
        assert borrowed.posture_blend is borrowed_blend_ref
        np.testing.assert_array_equal(borrowed.cmd_modes, orig_modes)
        np.testing.assert_array_equal(borrowed.posture_blend, orig_blend)
        assert borrowed._custom_nav_goal is True
        assert borrowed.nav_goal_xy == orig_goal == (3.7, 0.6)
        assert borrowed.zero_cmd_prob == 0.5
        assert borrowed.turn_in_place_prob == 0.5

        def raise_actor(_obs):
            raise RuntimeError("boom")

        model.forward_actor = raise_actor
        with pytest.raises(RuntimeError, match="boom"):
            ppo.evaluate_deterministic_rollout(
                model=model,
                obs_rms=obs_rms,
                model_path=borrowed.model_path,
                stage=3,
                terrain_mode="curriculum",
                max_steps=15,
                num_episodes=2,
                commands=[0.18, 0.18],
                seeds=[0, 1],
                eval_runner=borrowed,
                return_details=True,
            )

        assert borrowed.cmd_modes is borrowed_cmds_ref
        assert borrowed.posture_blend is borrowed_blend_ref
        np.testing.assert_array_equal(borrowed.cmd_modes, orig_modes)
        np.testing.assert_array_equal(borrowed.posture_blend, orig_blend)
        assert borrowed._custom_nav_goal is True
        assert borrowed.nav_goal_xy == orig_goal == (3.7, 0.6)
        assert borrowed.zero_cmd_prob == 0.5
        assert borrowed.turn_in_place_prob == 0.5
    finally:
        clean_runner.close()
        borrowed.close()
