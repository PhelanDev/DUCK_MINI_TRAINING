"""Bridge Isaac Lab / RSL-RL checkpoints to the canonical CyberDuck V2 checkpoint contract."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import uuid

import numpy as np
import torch

from robot.robot_spec import MODEL_NAME, MODEL_PATH, NUM_ACTIONS, NUM_OBSERVATIONS
from sim.env.policy_contract import observation_schema
from tools.robot.export_policy import load_actor_from_checkpoint
from tools.train.train_ppo import RunningMeanStd


def _normalize_rms_payload(obs_rms: Any, dim: int) -> Dict[str, Any]:
    if isinstance(obs_rms, RunningMeanStd):
        return obs_rms.state_dict()
    if isinstance(obs_rms, dict):
        mean_raw = obs_rms.get("_mean", obs_rms.get("mean"))
        var_raw = obs_rms.get("_var", obs_rms.get("var"))
        if mean_raw is not None and var_raw is not None:
            mean = np.asarray(mean_raw.detach().cpu() if isinstance(mean_raw, torch.Tensor) else mean_raw, dtype=np.float64).reshape(-1)
            var = np.asarray(var_raw.detach().cpu() if isinstance(var_raw, torch.Tensor) else var_raw, dtype=np.float64).reshape(-1)
            if mean.shape != (dim,) or var.shape != (dim,):
                raise ValueError(f"Expected obs_rms shape ({dim},), got {mean.shape} and {var.shape}")
            rms = RunningMeanStd(
                shape=(dim,),
                epsilon=float(obs_rms.get("epsilon", 1e-4)),
                clip=float(obs_rms.get("clip", 10.0)),
                min_std=float(obs_rms.get("min_std", 0.10)),
            )
            rms.mean = mean
            rms.var = np.maximum(var, 0.0)
            rms.count = float(obs_rms.get("count", 1.0))
            return rms.state_dict()
    raise ValueError("Unsupported obs_rms payload; expected RunningMeanStd or mean/var dictionary")


def _extract_linear_actor_state(raw_state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if "0.weight" in raw_state and "2.weight" in raw_state and "4.weight" in raw_state:
        prefix = ""
    elif "actor.0.weight" in raw_state and "actor.2.weight" in raw_state and "actor.4.weight" in raw_state:
        prefix = "actor."
    else:
        raise ValueError("Missing 3-layer MLP actor weights (0/2/4 or actor.0/2/4)")
    extracted: Dict[str, torch.Tensor] = {}
    for layer in ("0", "2", "4"):
        for param in ("weight", "bias"):
            key = f"{prefix}{layer}.{param}"
            if key not in raw_state or not isinstance(raw_state[key], torch.Tensor):
                raise ValueError(f"Missing tensor {key} in actor state_dict")
            tensor = raw_state[key].detach().cpu().to(torch.float32).clone()
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite values in actor tensor {key}")
            extracted[f"{layer}.{param}"] = tensor
    return extracted


def pack_v2_checkpoint_from_isaac(
    actor_state_dict: Dict[str, torch.Tensor],
    *,
    critic_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    model_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    obs_rms: Any = None,
    critic_obs_rms: Any = None,
    squash_actions: bool = False,
    iterations: int = 0,
    total_timesteps: int = 0,
    stage: int = 0,
    learning_rate: float = 3e-4,
    metrics: Optional[Dict[str, Any]] = None,
    backend: str = "isaac_lab",
) -> Dict[str, Any]:
    """Package Isaac Lab policy weights into a validated CyberDuck V2 37D/48D checkpoint."""
    clean_actor = _extract_linear_actor_state(actor_state_dict)
    in_dim = int(clean_actor["0.weight"].shape[1])
    hid_dim = int(clean_actor["0.weight"].shape[0])
    out_dim = int(clean_actor["4.weight"].shape[0])
    if in_dim != NUM_OBSERVATIONS or out_dim != NUM_ACTIONS:
        raise ValueError(
            f"Isaac V2 checkpoint requires {NUM_OBSERVATIONS} observations and {NUM_ACTIONS} actions, "
            f"got {in_dim} -> {out_dim}"
        )

    schema = observation_schema(NUM_OBSERVATIONS, True, 0.02, 0.8, version=2)
    payload: Dict[str, Any] = {
        "actor_state_dict": clean_actor,
        "obs_dim": NUM_OBSERVATIONS,
        "critic_obs_dim": NUM_OBSERVATIONS + 11,
        "action_dim": NUM_ACTIONS,
        "hidden_dim": hid_dim,
        "observation_schema": dict(schema),
        "squash_actions": bool(squash_actions),
        "model_path": str(MODEL_PATH),
        "model_name": MODEL_NAME,
        "training_backend": str(backend),
        "iterations": int(iterations),
        "total_timesteps": int(total_timesteps),
        "stage": int(stage),
        "learning_rate": float(learning_rate),
        "metrics": dict(metrics or {}),
    }
    if critic_state_dict is not None:
        payload["critic_state_dict"] = {
            k: v.detach().cpu().to(torch.float32).clone() for k, v in critic_state_dict.items()
        }
    if model_state_dict is not None:
        payload["model_state_dict"] = {
            k: v.detach().cpu().to(torch.float32).clone() for k, v in model_state_dict.items()
        }
    if obs_rms is not None:
        payload["obs_rms"] = _normalize_rms_payload(obs_rms, NUM_OBSERVATIONS)
    if critic_obs_rms is not None:
        payload["critic_obs_rms"] = _normalize_rms_payload(critic_obs_rms, NUM_OBSERVATIONS + 11)

    load_actor_from_checkpoint(payload)
    return payload


def _atomic_save_ckpt(payload: Dict[str, Any], target_path: Union[str, Path]) -> Path:
    target = Path(target_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(target))
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def convert_rsl_rl_checkpoint(
    source: Union[str, Path, Dict[str, Any]],
    output_path: Optional[Union[str, Path]] = None,
    *,
    squash_actions: bool = False,
) -> Dict[str, Any]:
    """Convert an RSL-RL / Isaac Lab checkpoint file or dict into CyberDuck V2 format."""
    if isinstance(source, dict):
        raw = source
    else:
        src_path = Path(source).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Source checkpoint not found: {src_path}")
        raw = torch.load(str(src_path), map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError("RSL-RL checkpoint must be a dictionary")

    state = raw.get("model_state_dict", raw)
    actor_state = _extract_linear_actor_state(state)
    obs_norm = raw.get("actor_obs_normalizer", raw.get("obs_norm_state_dict"))
    payload = pack_v2_checkpoint_from_isaac(
        actor_state,
        obs_rms=obs_norm,
        squash_actions=squash_actions,
        iterations=int(raw.get("iter", raw.get("iterations", 0))),
        backend="isaac_lab_rsl_rl",
    )
    if output_path is not None:
        _atomic_save_ckpt(payload, output_path)
    return payload
