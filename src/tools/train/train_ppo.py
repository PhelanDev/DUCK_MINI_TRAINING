"""Proximal Policy Optimization (PPO) Training Pipeline for CyberDuck V2.

Trains an Actor-Critic policy using batched MuJoCo simulations via ParallelSimRunner.
Integrates 42-dimensional perception-action observation space (IMU, commands, kinematics,
foot contacts, and 5-ray LiDAR rangefinders) and 8-DOF joint position actuation.
"""

from pathlib import Path
from collections import deque
import argparse
import copy
import inspect
import math
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sim.behaviors.nav_planner import NavPlannerConfig
from sim.env.env_config import LocomotionMode, MicroDuck8DoFConfig, _DEFAULT_CFG
from sim.env.policy_contract import validate_model_identity
from sim.env.run_parallel_sim import ParallelSimRunner, resolve_v2_model_path
from sim.env.symmetry import compute_actor_symmetry_loss, mirror_critic_obs, mirror_obs
from robot.robot_spec import MODEL_PATH, MODEL_NAME, CHECKPOINT_PREFIX, NUM_ACTIONS, NUM_OBSERVATIONS, REPO_ROOT
from sim.env.terrain_curriculum import (
    STAGES,
    STAIR_STAGES,
    STAGE_MIN_DISTANCE_X,
    STAGE3_STAIR_APPROACH_LEAD_M,
    apply_stage,
    apply_stair_stage,
    next_stage,
    next_stair_stage,
    stage_goal_xy,
    stage_max_episode_steps,
)

DEFAULT_MODEL_PATH = MODEL_PATH
DEFAULT_SAVE_PATH = REPO_ROOT / "models" / "checkpoints" / f"{CHECKPOINT_PREFIX}_ppo.pt"
STAGE3_SUBCURRICULUM_HEIGHTS = (0.004, 0.006, 0.008, 0.010)


def next_stage3_subcurriculum_height(
    height: float, cohorts: Dict[str, Dict[str, float]],
) -> float:
    """Advance one riser level using completed attempts at the current height.

    Transfer and each tread independently need at least 50 attempts and strictly
    more than 60% success at 4mm, or 70% thereafter. The final increase also
    requires at least 50 full-course attempts with more than 70% success.
    """
    level = STAGE3_SUBCURRICULUM_HEIGHTS.index(height)
    if level == len(STAGE3_SUBCURRICULUM_HEIGHTS) - 1:
        return height
    threshold = 0.60 if level == 0 else 0.70
    required = ("transfer", "tread_step1", "tread_step2")
    if level == 2:
        required += ("full",)
    for name in required:
        record = cohorts.get(name, {})
        min_success = 0.70 if name == "full" else threshold
        if not (record.get("episodes", 0) >= 50
                and min_success < record.get("success_rate", 0.0) <= 1.0):
            return height
    return STAGE3_SUBCURRICULUM_HEIGHTS[level + 1]


class RunningMeanStd:
    """Tracks running mean and variance using parallel Welford algorithm."""

    @staticmethod
    def _validate_scalars(count: Any, clip: Any, epsilon: Any, min_std: Any) -> Dict[str, float]:
        values = {"count": count, "clip": clip, "epsilon": epsilon, "min_std": min_std}
        for name, v in values.items():
            if isinstance(v, (bool, str)) or not np.isscalar(v) or not np.isfinite(v):
                raise ValueError(f"{name} must be a finite numeric scalar")
            f = float(v)
            if (name == "clip" and f < 0.0) or (name != "clip" and f <= 0.0):
                bound = "non-negative" if name == "clip" else "positive"
                raise ValueError(f"{name} must be {bound}")
        return {name: float(v) for name, v in values.items()}

    def __init__(
        self,
        shape: Union[int, Tuple[int, ...]] = (),
        epsilon: float = 1e-4,
        clip: float = 10.0,
        min_std: float = 0.10,
    ):
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = shape
        validated = self._validate_scalars(count=1e-4, clip=clip, epsilon=epsilon, min_std=min_std)
        self.epsilon = validated["epsilon"]
        self.clip = validated["clip"]
        self.min_std = validated["min_std"]
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.var = np.ones(self.shape, dtype=np.float64)
        self.count = validated["count"]

    def update(self, x: Union[np.ndarray, torch.Tensor]) -> None:
        """Update running statistics with a batch of observations."""
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        x = np.asarray(x, dtype=np.float64)
        batch_size = x.size // np.prod(self.shape) if len(self.shape) > 0 else x.size
        if batch_size == 0:
            return
        x_flat = x.reshape(batch_size, *self.shape)
        if x_flat.ndim > 1:
            finite_mask = np.all(np.isfinite(x_flat), axis=tuple(range(1, x_flat.ndim)))
            x_flat = x_flat[finite_mask]
        else:
            x_flat = x_flat[np.isfinite(x_flat)]
        if x_flat.shape[0] == 0:
            return

        batch_mean = np.mean(x_flat, axis=0)
        batch_var = np.var(x_flat, axis=0)
        batch_count = float(x_flat.shape[0])

        new_count = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (batch_count / new_count)
        self.var = (
            self.count * self.var
            + batch_count * batch_var
            + (delta ** 2) * (self.count * batch_count / new_count)
        ) / new_count
        self.count = new_count

    def normalize(self, x: Union[np.ndarray, torch.Tensor]) -> Union[np.ndarray, torch.Tensor]:
        """Normalize observation x: (x - mean) / max(sqrt(var + eps), min_std), clipped to [-clip, clip]."""
        if isinstance(x, torch.Tensor):
            mean_t = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            var_t = torch.as_tensor(self.var, dtype=x.dtype, device=x.device)
            std_t = torch.clamp(torch.sqrt(var_t + self.epsilon), min=self.min_std)
            norm = (x - mean_t) / std_t
            if self.clip > 0:
                norm = torch.clamp(norm, -self.clip, self.clip)
            return norm
        else:
            x_arr = np.asarray(x, dtype=np.float32)
            std = np.maximum(np.sqrt(self.var + self.epsilon).astype(np.float32), self.min_std)
            norm = (x_arr - self.mean.astype(np.float32)) / std
            if self.clip > 0:
                norm = np.clip(norm, -self.clip, self.clip)
            return norm

    def state_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": self.count,
            "shape": self.shape,
            "clip": self.clip,
            "epsilon": self.epsilon,
            "min_std": self.min_std,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        try:
            if not isinstance(state_dict, dict):
                raise ValueError("expected mapping")
            mean, var = (np.asarray(state_dict[key]) for key in ("mean", "var"))
            if any(a.dtype.kind not in "iuf" or a.shape != self.shape or not np.isfinite(a).all() for a in (mean, var)):
                raise ValueError("mean/var must be finite numeric arrays of the expected shape")
            if np.any(var < 0) or ("shape" in state_dict and tuple(state_dict["shape"]) != self.shape):
                raise ValueError("invalid variance or advertised shape")
            if "count" not in state_dict:
                raise ValueError("count missing from RMS state")
            scalars = self._validate_scalars(**{key: state_dict.get(key, getattr(self, key)) for key in ("count", "clip", "epsilon", "min_std")})
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid RMS state: {exc}") from exc
        self.mean, self.var = mean.astype(np.float64, copy=True), var.astype(np.float64, copy=True)
        for key, value in scalars.items():
            setattr(self, key, float(value))


class ActorCritic(nn.Module):
    """Actor-Critic neural network for CyberDuck V2 bipedal robot.

    Architecture:
    - Input: Actor receives obs_dim (42), Critic receives critic_obs_dim (e.g. 53 or 42)
    - Actor: obs_dim -> 256 (ELU) -> 256 (ELU) -> 8 (joint actions)
    - Critic: critic_obs_dim -> 256 (ELU) -> 256 (ELU) -> 1 (state value V(s))
    - Action noise: Learnable log_std parameter for continuous action distribution
    """

    def __init__(
        self,
        obs_dim: int = NUM_OBSERVATIONS,
        action_dim: int = NUM_ACTIONS,
        hidden_dim: int = 256,
        init_noise_std: float = 0.20,
        min_log_std: float = -3.0,
        max_log_std: float = 0.0,
        critic_obs_dim: Optional[int] = None,
        squash_actions: bool = False,
    ):
        super().__init__()
        if min_log_std > max_log_std:
            raise ValueError(
                f"min_log_std ({min_log_std}) must be <= max_log_std ({max_log_std})"
            )
        self.obs_dim = int(obs_dim)
        self.critic_obs_dim = int(critic_obs_dim) if critic_obs_dim is not None else self.obs_dim
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.squash_actions = bool(squash_actions)

        # Actor Network (Mean Action)
        self.actor = nn.Sequential(
            nn.Linear(self.obs_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, self.action_dim),
        )

        # Learnable log standard deviation for Gaussian policy
        init_log_std = math.log(max(1e-4, float(init_noise_std)))
        init_log_std = max(self.min_log_std, min(self.max_log_std, init_log_std))
        self.log_std = nn.Parameter(torch.full((self.action_dim,), init_log_std, dtype=torch.float32))

        # Critic Network (State Value V(s))
        self.critic = nn.Sequential(
            nn.Linear(self.critic_obs_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ELU(),
            nn.Linear(self.hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Orthogonal weight initialization for stable PPO training."""
        for module in self.actor:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        # Final actor layer with smaller gain for initial near-zero actions
        if isinstance(self.actor[-1], nn.Linear):
            nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)

        for module in self.critic:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        # Final critic layer with gain 1.0
        if isinstance(self.critic[-1], nn.Linear):
            nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs: torch.Tensor, critic_obs: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute deterministic actor action and critic value."""
        return self.forward_actor(obs), self.forward_critic(critic_obs if critic_obs is not None else obs)

    def forward_actor(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic policy forward pass (mean action)."""
        raw = self.actor(obs)
        return torch.tanh(raw) if self.squash_actions else raw

    def forward_critic(self, obs: torch.Tensor) -> torch.Tensor:
        """Critic value estimation forward pass."""
        if obs.shape[-1] < self.critic_obs_dim:
            pad = torch.zeros(*obs.shape[:-1], self.critic_obs_dim - obs.shape[-1], device=obs.device, dtype=obs.dtype)
            obs = torch.cat([obs, pad], dim=-1)
        val = self.critic(obs)
        if val.ndim > 1 and val.shape[-1] == 1:
            val = val.squeeze(-1)
        return val

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        critic_obs: Optional[torch.Tensor] = None,
        pre_tanh_action: Optional[torch.Tensor] = None,
        return_pre_tanh: bool = False,
    ) -> tuple:
        """Sample actions from policy distribution or evaluate given actions.

        Returns:
            (actions, log_probabilities, entropy, values)
        """
        mean = self.actor(obs)
        clamped_log_std = torch.clamp(self.log_std, self.min_log_std, self.max_log_std)
        std = torch.exp(clamped_log_std).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)

        if self.squash_actions:
            if pre_tanh_action is not None:
                latent = pre_tanh_action.detach()
                expected = torch.tanh(latent)
                if action is not None and not torch.allclose(action, expected, atol=1e-6, rtol=1e-6):
                    raise ValueError("action does not match pre_tanh_action")
                action = expected
            elif action is None:
                latent = dist.sample()
                action = torch.tanh(latent)
            else:
                if not torch.isfinite(action).all() or torch.any(action.abs() >= 1):
                    raise ValueError("Saturated actions require pre_tanh_action")
                latent = torch.atanh(action.detach())
            log_jacobian = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
            log_prob = (dist.log_prob(latent) - log_jacobian).sum(dim=-1)
        else:
            action = dist.sample() if action is None else action
            latent = action.detach()
            log_prob = dist.log_prob(action).sum(dim=-1)
        # Regularize the base Gaussian; this is not transformed-policy entropy.
        entropy = dist.entropy().sum(dim=-1)
        c_obs = critic_obs if critic_obs is not None else obs
        value = self.forward_critic(c_obs)

        result = (action, log_prob, entropy, value)
        return (*result, latent.detach()) if return_pre_tanh else result

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True):
        """Adaptive load_state_dict to smoothly support checkpoints with different critic_obs_dim."""
        if "critic.0.weight" in state_dict:
            c_in = state_dict["critic.0.weight"].shape[1]
            if c_in != self.critic[0].in_features:
                dev = self.critic[0].weight.device
                dtype = self.critic[0].weight.dtype
                self.critic[0] = nn.Linear(c_in, self.hidden_dim, device=dev, dtype=dtype)
                self.critic_obs_dim = c_in
        return super().load_state_dict(state_dict, strict=strict)


def compute_gae(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) and returns.

    Args:
        rewards: Tensor of shape (num_steps, num_envs)
        dones: Tensor of shape (num_steps, num_envs)
        values: Tensor of shape (num_steps, num_envs)
        next_value: Tensor of shape (num_envs,) bootstrap value
        gamma: Discount factor
        gae_lambda: GAE smoothing parameter

    Returns:
        (advantages, returns) both of shape (num_steps, num_envs)
    """
    rewards_safe = torch.nan_to_num(rewards, nan=0.0, posinf=100.0, neginf=-100.0)
    values_safe = torch.nan_to_num(values, nan=0.0, posinf=100.0, neginf=-100.0)
    next_val_safe = torch.nan_to_num(next_value, nan=0.0, posinf=100.0, neginf=-100.0)
    num_steps, num_envs = rewards_safe.shape
    advantages = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=rewards.device)
    last_gae = torch.zeros(num_envs, dtype=torch.float32, device=rewards.device)

    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_non_terminal = 1.0 - dones[t]
            next_val = next_val_safe
        else:
            next_non_terminal = 1.0 - dones[t]
            next_val = values_safe[t + 1]

        delta = rewards_safe[t] + gamma * next_val * next_non_terminal - values_safe[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values_safe
    return (
        torch.nan_to_num(advantages, nan=0.0, posinf=100.0, neginf=-100.0),
        torch.nan_to_num(returns, nan=0.0, posinf=100.0, neginf=-100.0),
    )


def compute_scheduled_action_rate_weight(
    progress: float,
    start_weight: float = -0.02,
    end_weight: float = -0.10,
    warmup_frac: float = 0.40,
) -> float:
    """Ramp action_rate_penalty weight from gentle start_weight to full end_weight over warmup_frac."""
    p = min(1.0, max(0.0, float(progress)))
    t = 1.0 if float(warmup_frac) <= 0.0 else min(1.0, p / float(warmup_frac))
    return float(start_weight + (float(end_weight) - float(start_weight)) * t)


def apply_timeout_bootstrap(
    rewards: torch.Tensor,
    time_outs: torch.Tensor,
    terminal_values: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """Bootstrap value into reward for time-limit truncations.

    When an environment reaches its time limit (time_outs=True), it is truncated
    rather than reaching an absorbing terminal failure state. Adding gamma * V(s_terminal)
    to the immediate reward ensures continuation value is accounted for in GAE returns.

    Args:
        rewards: Tensor of shape (num_envs,)
        time_outs: Boolean tensor of shape (num_envs,)
        terminal_values: Critic estimates for timed-out envs (shape (num_timeouts,) or (num_envs,))
        gamma: Discount factor

    Returns:
        Adjusted rewards tensor with bootstrapped values added at timed-out indices.
    """
    out = rewards.clone()
    if not time_outs.any():
        return out

    vals = terminal_values.squeeze(-1) if terminal_values.dim() > 1 else terminal_values
    num_timeouts = int(time_outs.sum().item())
    if vals.numel() == num_timeouts:
        out[time_outs] += gamma * vals.to(rewards.device, dtype=rewards.dtype)
    elif vals.numel() == rewards.numel():
        out[time_outs] += gamma * vals[time_outs].to(rewards.device, dtype=rewards.dtype)
    else:
        raise ValueError(f"Shape mismatch: {vals.shape} vs num timeouts {num_timeouts}")
    return out


def deterministic_eval_horizon(stage: int, terrain_mode: str) -> int:
    return stage_max_episode_steps(stage, terrain_mode)


def effective_pillar_refresh_interval(
    requested: int, rollout_steps: int, max_episode_steps: int, terrain_mode: str, stage: int,
) -> int:
    """Give Stage 2 and Stage 3 at least two episode horizons between shared-layout resets.

    Episodes start asynchronously after failures. One horizon per layout would
    censor nearly every later full-course attempt; two lets any attempt starting
    in the first half finish, including its goal hold. Other stages keep cadence.
    """
    if terrain_mode == "curriculum" and int(stage) in (2, 3):
        return max(int(requested), math.ceil(2 * max_episode_steps / rollout_steps))
    return int(requested)


def _deterministic_eval_version(terrain_mode: str, stage: int) -> int:
    if terrain_mode != "curriculum":
        return 7
    stage_idx = int(stage)
    # v16 restores geometry-based lane guidance for Stage 3.
    if stage_idx == 3:
        return 16
    # v17 enables smooth site-ToF nav, unthrottled cruise, and 1500-step horizon for Stage 2.
    if stage_idx == 2:
        return 17
    return 13


def deterministic_eval_protocol(
    model_path, terrain_mode, obs_dim, squash_actions, max_action_delay: int = 0, stage: int = 0,
    randomize_pillars: bool = False, pillar_density: float = 1.0, pillar_jitter: float = 0.06,
):
    """Identity of the fixed benchmark used for walking checkpoint selection."""
    path = Path(model_path).resolve()
    stage3 = terrain_mode == "curriculum" and int(stage) == 3
    protocol = {
        "version": _deterministic_eval_version(terrain_mode, stage),
        "commands": [0.18, 0.22, 0.25], "seeds": [0, 1, 2],
        "friction": 1.2, "max_steps": deterministic_eval_horizon(stage, terrain_mode),
        "control_dt": 0.02,
        "benchmark_parameters": {
            "kp": float(_DEFAULT_CFG.KP), "kd": float(_DEFAULT_CFG.KD), "walk_min_z": 0.140,
            "torque_limit": float(_DEFAULT_CFG.TORQUE_LIMIT),
            "max_velocity": float(_DEFAULT_CFG.MAX_VELOCITY),
            "hardware_variant_randomization": bool(_DEFAULT_CFG.RANDOMIZE_HARDWARE_VARIANTS),
            "torso_mass_randomization_kg": float(_DEFAULT_CFG.TORSO_MASS_RANDOMIZATION_KG),
            "torso_com_randomization_m": float(_DEFAULT_CFG.TORSO_COM_RANDOMIZATION_M),
            "enable_auto_recovery": False, "allow_teleport_assist": False,
            "enable_limp_fall": False, "enable_battery_sag": False,
            "encoder_bias_rad": 0.0, "imu_mount_max_rad": 0.0,
            "delay_joint_vel_obs": False, "posture_ramp_s": 0.0,
            "encode_posture_commands": False, "multiplicative_posture_reward": False,
            "enable_head_ema_penalty": False, "action_over_limit_threshold": None,
            "embed_phase_clock": True,
        },
        "model_path": path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path),
        "terrain_mode": terrain_mode, "obs_dim": obs_dim,
        "squash_actions": bool(squash_actions), "mode": "walk",
        "max_action_delay": int(max_action_delay),
        "reward_weights": dict(_DEFAULT_CFG.REWARD_WEIGHTS),
    }
    if terrain_mode == "curriculum":
        protocol.update(goal_xy=list(stage_goal_xy(stage)), goal_hold_s=1.0, strict_goal_selection=True)
        protocol["foot_flatness_penalty"] = float(_DEFAULT_CFG.REWARD_WEIGHTS["foot_flatness_penalty"])
        if stage3:
            protocol["stair_approach_lead_m"] = STAGE3_STAIR_APPROACH_LEAD_M
            protocol["goal_hold_scoring"] = "completion_lump_sum"
        if stage3 and randomize_pillars:
            protocol.update(randomize_pillars=True, pillar_density=float(pillar_density),
                            pillar_jitter=float(pillar_jitter))
    return protocol


def _curriculum_selection_key(record):
    success = record.get("det_success_rate")
    success = float(success) if success is not None and math.isfinite(float(success)) else 0.0
    distance, reward = float(record["det_distance_x"]), float(record["det_reward"])
    has_success = success > 0.0 if record.get("protocol", {}).get("version", 0) >= 7 else distance >= 2.20
    return (success, 1, reward, distance) if has_success else (success, 0, distance, reward)


_stage3_selection_key = _curriculum_selection_key


def select_deterministic_candidate(candidate, previous):
    """Return eligibility and reason without mutating either selection record."""
    if not all(math.isfinite(candidate[k]) for k in ("det_distance_x", "det_reward")):
        return False, "non_finite_evaluation"
    if candidate["det_distance_x"] < 0.05:
        return False, "below_walking_threshold"
    if previous is None:
        return True, "first_qualified_candidate"
    if candidate["stage"] < previous["stage"]:
        return False, "lower_stage"
    if candidate["stage"] > previous["stage"]:
        return True, "qualified_higher_stage"
    if previous["protocol"] != candidate["protocol"]:
        old_protocol, new_protocol = previous["protocol"], candidate["protocol"]
        curriculum = new_protocol.get("terrain_mode") == "curriculum"
        old_version = old_protocol.get("version", 0)
        new_version = new_protocol.get("version", 0)
        target_version = _deterministic_eval_version(new_protocol.get("terrain_mode"), candidate["stage"])
        migration_fields = {"version", "reward_weights"}
        if old_version < new_version:
            migration_fields.add("benchmark_parameters")
        if curriculum and candidate["stage"] == 3 and old_version < new_version:
            migration_fields.add("goal_hold_scoring")
        if (
            curriculum
            and candidate["stage"] == 2
            and old_version < 17
            and old_protocol.get("max_steps") == 1200
        ):
            migration_fields.add("max_steps")
        if curriculum and old_version < 10:
            migration_fields.add("stair_approach_lead_m")
        if curriculum and old_version < 7:
            migration_fields.update({"max_steps", "stage3_selection", "foot_flatness_penalty",
                                     "randomize_pillars", "pillar_density", "pillar_jitter",
                                     "goal_xy", "goal_hold_s", "strict_goal_selection"})
        old_comparable = {k: v for k, v in old_protocol.items() if k not in migration_fields}
        new_comparable = {k: v for k, v in new_protocol.items() if k not in migration_fields}
        if not (
            old_version < new_version == target_version
            and old_protocol.get("max_steps") in ((500, 750, 900, 1200, 1500) if curriculum else (500,))
            and old_comparable == new_comparable
        ):
            return False, "incompatible_evaluation_protocol"
        # Start a new baseline; scores from different reward scales are never ranked.
        return True, ("upgraded_curriculum_selection_protocol" if curriculum
                      else "upgraded_reward_evaluation_protocol")
    if (candidate["protocol"].get("terrain_mode") == "curriculum"
            and (candidate["protocol"].get("version", 0) >= 7
                 or candidate["stage"] == 3 and candidate["protocol"].get("version", 0) >= 5)):
        improved = _curriculum_selection_key(candidate) > _curriculum_selection_key(previous)
    else:
        improved = (candidate["det_distance_x"], candidate["det_reward"]) > (
            previous["det_distance_x"], previous["det_reward"])
    return improved, "deterministic_improvement" if improved else "no_deterministic_improvement"


def evaluate_deterministic_rollout(
    model: ActorCritic,
    obs_rms: RunningMeanStd,
    model_path: Union[str, Path],
    stage: int,
    terrain_mode: str = "curriculum",
    stand_still: bool = False,
    max_steps: int = 500,
    device: Union[str, torch.device] = "cpu",
    cmd_vx: Optional[float] = None,
    eval_runner: Optional[ParallelSimRunner] = None,
    num_episodes: int = 3,
    commands: Optional[List[float]] = None,
    seeds: Optional[List[int]] = None,
    max_action_delay: int = 0,
    *,
    return_details: bool = False,
    randomize_pillars: bool = False,
    pillar_density: float = 1.0,
    pillar_jitter: float = 0.06,
) -> Union[Tuple[float, float], Tuple[float, float, Dict[str, float]]]:
    """Mean displacement and step reward, optionally with survival and goal success rates."""
    if num_episodes < 1 or max_steps < 1:
        raise ValueError("Evaluation requires positive episode and step counts")
    if max_action_delay < 0 or int(max_action_delay) != max_action_delay:
        raise ValueError("max_action_delay must be a nonnegative integer")
    if terrain_mode == "curriculum" and max_steps == 500:
        max_steps = deterministic_eval_horizon(stage, terrain_mode)
    commands = list(commands) if commands is not None else (
        [float(cmd_vx)] * num_episodes if cmd_vx is not None else
        [0.18, 0.22, 0.25] if num_episodes == 3 else [0.22] * num_episodes)
    seeds = list(seeds) if seeds is not None else list(range(num_episodes))
    if len(commands) != num_episodes or len(seeds) != num_episodes:
        raise ValueError("Evaluation command/seed schedule must match num_episodes")
    owns_runner = eval_runner is None
    runner = eval_runner if eval_runner is not None else ParallelSimRunner(
        model_path=str(model_path), num_envs=1, decimation=10, stage=stage,
        terrain_mode=terrain_mode, stand_still=stand_still,
        friction_range=(1.2, 1.2), randomize_pillars=False,
        max_action_delay_steps=int(max_action_delay),
        nav_goal_xy=None,
        max_episode_steps=stage_max_episode_steps(stage, terrain_mode),
    )
    if runner.num_envs != 1:
        raise ValueError("Deterministic evaluation requires a dedicated single-env runner")
    manage_pillars = (stage == 3 and terrain_mode == "curriculum"
                      and hasattr(runner, "randomize_pillars_enabled"))
    prior_settings = {
        name: getattr(runner, name)
        for name in (
            "rng", "friction_range", "stand_still", "max_episode_steps", "max_action_delay_steps",
            "curriculum_stage", "stair_step_h", "_custom_nav_goal", "nav_goal_xy",
            "zero_cmd_prob", "turn_in_place_prob", "cmd_modes", "posture_blend",
            "stair_min_x", "stair_max_x", "stair_end_x", "stair_half_w",
            "randomize_pillars_enabled", "pillar_density", "pillar_jitter_xy",
            "stage3_mixed_spawn", "stage3_flat_retention_prob",
            "cfg", "kp", "kd", "walk_min_z", "enable_auto_recovery", "allow_teleport_assist",
            "enable_limp_fall", "limp_kp_scale", "enable_battery_sag", "encoder_bias_rad",
            "imu_mount_max_rad", "delay_joint_vel_obs", "posture_ramp_s", "encode_posture_commands",
            "multiplicative_posture_reward", "enable_head_ema_penalty", "action_over_limit_threshold",
            "use_nav_planner",
        )
        if not owns_runner and hasattr(runner, name)
    }
    runner_model = getattr(runner, "model", None)
    prior_geometry = []
    prior_dynamics = []
    prior_data = []
    eval_buffers = {}
    if not owns_runner and runner_model is not None:
        if getattr(runner, "terrain_mode", terrain_mode) != terrain_mode:
            raise ValueError("Evaluation runner terrain_mode does not match the requested benchmark")
        runner_path = getattr(runner, "model_path", None)
        if runner_path is not None and Path(runner_path).resolve() != resolve_v2_model_path(model_path):
            raise ValueError("Evaluation runner model_path does not match the requested benchmark")
        if not math.isclose(float(getattr(runner, "control_dt", float("nan"))), 0.02):
            raise ValueError("Evaluation requires control_dt=0.02")
        if not bool(getattr(runner, "embed_phase_clock", True)):
            raise ValueError("Evaluation requires embed_phase_clock=True (standard phase-clock observation schema)")
        if (getattr(runner, "obs_dim", model.obs_dim) != model.obs_dim
                or getattr(runner, "action_dim", model.action_dim) != model.action_dim
                or obs_rms.mean.shape != (model.obs_dim,)):
            raise ValueError("Evaluation runner observation/action schema does not match the policy")
        if (terrain_mode == "curriculum" and getattr(runner, "nav_planner", None) is not None
                and runner.nav_planner.cfg != NavPlannerConfig.curriculum()):
            raise ValueError("Evaluation requires the standard curriculum planner")
        if terrain_mode == "curriculum" and stage == 3 and getattr(runner, "nav_planner", None) is None:
            raise ValueError("Stage 3 evaluation requires the standard curriculum planner")
        # Swap in isolated episode state. Restoring the original references also
        # preserves external views of live arrays, histories and controllers.
        for name, value in vars(runner).items():
            if name == "action_delay_buffer":
                eval_buffers[name] = np.zeros((1, int(max_action_delay) + 1, runner.action_dim), dtype=value.dtype)
            elif isinstance(value, np.ndarray):
                eval_buffers[name] = value.copy()
            elif isinstance(value, deque):
                eval_buffers[name] = deque(maxlen=value.maxlen)
            elif name in ("head_scanners", "fall_predictors", "recovery_controllers"):
                eval_buffers[name] = copy.deepcopy(value)
            elif name == "completed_stage3_cohorts":
                eval_buffers[name] = {key: deque(maxlen=window.maxlen) for key, window in value.items()}
        prior_settings.update((name, getattr(runner, name)) for name in eval_buffers)
        for name in ("geom_pos", "geom_size"):
            geometry = getattr(runner_model, name, None)
            if geometry is not None:
                prior_geometry.append((geometry, geometry.copy()))
        for name in ("geom_friction", "body_mass", "body_inertia", "body_ipos"):
            dynamics = getattr(runner_model, name, None)
            if dynamics is not None:
                prior_dynamics.append((dynamics, dynamics.copy()))
        import mujoco
        runner_data = list(getattr(runner, "datas", ()))
        dynamics_data = getattr(runner, "_dynamics_data", None)
        if dynamics_data is not None:
            runner_data.append(dynamics_data)
        seen_data = set()
        for data in runner_data:
            if isinstance(data, mujoco.MjData) and id(data) not in seen_data:
                snapshot = mujoco.MjData(runner_model)
                mujoco.mj_copyData(snapshot, runner_model, data)
                prior_data.append((data, snapshot))
                seen_data.add(id(data))
    was_training = model.training
    model.eval()
    try:
        for name, value in eval_buffers.items():
            setattr(runner, name, value)
        if "action_delay_buffer" in eval_buffers:
            runner.max_action_delay_steps = int(max_action_delay)
        if hasattr(runner, "zero_cmd_prob"):
            runner.zero_cmd_prob = 0.0
        if hasattr(runner, "turn_in_place_prob"):
            runner.turn_in_place_prob = 0.0
        if hasattr(runner, "cmd_modes"):
            runner.cmd_modes = np.full_like(runner.cmd_modes, int(LocomotionMode.WALK))
        if hasattr(runner, "posture_blend"):
            runner.posture_blend = np.zeros_like(runner.posture_blend)
        if runner_model is not None:
            runner.cfg = copy.deepcopy(_DEFAULT_CFG)
            runner.kp = float(_DEFAULT_CFG.KP)
            runner.kd = float(_DEFAULT_CFG.KD)
            runner.walk_min_z = 0.140
            for name, value in {
                "enable_auto_recovery": False, "allow_teleport_assist": False,
                "enable_limp_fall": False, "limp_kp_scale": 0.25,
                "enable_battery_sag": False, "encoder_bias_rad": 0.0,
                "imu_mount_max_rad": 0.0, "delay_joint_vel_obs": False,
                "posture_ramp_s": 0.0, "encode_posture_commands": False,
                "multiplicative_posture_reward": False, "enable_head_ema_penalty": False,
                "action_over_limit_threshold": None, "use_nav_planner": False,
            }.items():
                if hasattr(runner, name):
                    setattr(runner, name, value)
        if hasattr(runner, "_custom_nav_goal"):
            runner._custom_nav_goal = False
        if hasattr(runner, "nav_goal_xy"):
            runner.nav_goal_xy = stage_goal_xy(stage) if terrain_mode == "curriculum" else (2.0, 0.0)
        if terrain_mode == "curriculum" and stage == 3:
            if hasattr(runner, "stage3_mixed_spawn"):
                runner.stage3_mixed_spawn = False
            if hasattr(runner, "stage3_flat_retention_prob"):
                runner.stage3_flat_retention_prob = 0.0
        if runner.curriculum_stage != stage:
            runner.set_stage(stage)
        if hasattr(runner, "max_episode_steps"):
            runner.max_episode_steps = max_steps
        if manage_pillars and hasattr(runner, "stair_step_h"):
            runner.stair_step_h = None
        runner.stand_still = bool(stand_still)
        runner.friction_range = (1.2, 1.2)
        distances, episode_rewards, survivals, successes = [], [], [], []
        for command, seed in zip(commands, seeds):
            runner.rng = np.random.default_rng(seed)
            if hasattr(runner, "randomize_pillars_enabled"):
                runner.randomize_pillars_enabled = bool(manage_pillars and randomize_pillars and seed != 0)
            if hasattr(runner, "pillar_density"):
                runner.pillar_density = float(pillar_density)
                runner.pillar_jitter_xy = float(pillar_jitter)
            if runner_model is not None:
                if terrain_mode == "stairs":
                    apply_stair_stage(runner.model, stage)
                else:
                    apply_stage(runner.model, stage if terrain_mode != "flat" else 0)
                if hasattr(runner, "_dynamics_data"):
                    import mujoco
                    mujoco.mj_setConst(runner.model, runner._dynamics_data)
            if manage_pillars:
                apply_stage(runner.model, stage)
                if hasattr(runner, "_dynamics_data"):
                    import mujoco
                    mujoco.mj_setConst(runner.model, runner._dynamics_data)
            obs_raw = runner.reset()
            nav_active = callable(getattr(runner, "_nav_active", None)) and bool(runner._nav_active())
            guided_curriculum = (not stand_still) and (not nav_active) and (getattr(runner, "terrain_mode", "") == "curriculum") and hasattr(runner, "ep_guided_straight")
            if guided_curriculum:
                runner.ep_guided_straight[0] = True
                runner.commands[0, 0] = command
                runner.commands[0, 1] = 0.0
                if hasattr(runner, "ep_base_walk_vx"):
                    runner.ep_base_walk_vx[0] = command
                runner.update_straight_guidance_commands([0])
                obs_raw[0] = runner._extract_obs(0)
            elif stand_still or not nav_active:
                runner.commands[0] = [0.0 if stand_still else command, 0.0, 0.0]
                obs_raw[0] = runner._extract_obs(0)
            start_x = float(runner.datas[0].qpos[0])
            end_x, total_reward, steps_run = start_x, 0.0, 0
            survived_ep = True
            goal_ep = False
            for _ in range(max_steps):
                obs_t = torch.as_tensor(obs_rms.normalize(obs_raw), dtype=torch.float32, device=device)
                with torch.no_grad():
                    action = model.forward_actor(obs_t).cpu().numpy()
                if not model.squash_actions:
                    action = np.clip(action, -1.0, 1.0)
                obs_raw, rewards, dones, info = runner.step_arrays(action)
                total_reward += float(rewards[0])
                steps_run += 1
                if bool(dones[0]):
                    # Terminal progress is episode-relative; qpos has already auto-reset.
                    end_x = start_x + float(info["terminal_distances_x"][0])
                    survived_ep = bool(info.get("time_outs", [False])[0])
                    goal_ep = bool(info.get("goal_reached", [False])[0])
                    break
                end_x = float(runner.datas[0].qpos[0])
                in_goal = bool(getattr(runner, "in_goal_zone", np.zeros(1, dtype=bool))[0])
                if guided_curriculum and not in_goal:
                    runner.commands[0, 0] = command
                    runner.commands[0, 1] = 0.0
                    obs_raw[0] = runner._extract_obs(0)
                elif (stand_still or not nav_active) and not in_goal:
                    runner.commands[0] = [0.0 if stand_still else command, 0.0, 0.0]
                    obs_raw[0] = runner._extract_obs(0)
            distances.append(end_x - start_x)
            episode_rewards.append(total_reward / steps_run)
            survivals.append(survived_ep)
            successes.append(bool(goal_ep) if terrain_mode == "curriculum" else False)
        result = float(np.mean(distances)), float(np.mean(episode_rewards))
        if return_details:
            return (*result, {"det_survival_rate": float(np.mean(survivals)),
                              "det_success_rate": float(np.mean(successes))})
        return result
    finally:
        model.train(was_training)
        for name, value in prior_settings.items():
            setattr(runner, name, value)
        for geometry, original_values in prior_geometry:
            geometry[:] = original_values
        for dynamics, original_values in prior_dynamics:
            dynamics[:] = original_values
        if (prior_geometry or prior_dynamics) and hasattr(runner, "_dynamics_data"):
            mujoco.mj_setConst(runner.model, runner._dynamics_data)
        for data, snapshot in prior_data:
            mujoco.mj_copyData(data, runner.model, snapshot)
        if owns_runner:
            runner.close()


def _atomic_torch_save(payload: Dict[str, Any], target_path: Union[str, Path]) -> None:
    """Save PyTorch checkpoint payload atomically using a temporary file and os.replace.

    Avoids partial/corrupt checkpoint reads when external processes (such as
    interactive_viewer.py) monitor and hot-reload checkpoint files.
    """
    _require_finite_tensors(payload)
    target = Path(target_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        torch.save(payload, str(tmp_path))
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _require_finite_tensors(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError("Checkpoint tensors must be finite")
    elif isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError("Checkpoint arrays must be finite")
    elif isinstance(value, dict):
        for child in value.values():
            _require_finite_tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _require_finite_tensors(child)


def _archive_legacy_output_if_unverified(
    output: Path,
    expected_model_name: str,
    *,
    allow_archive: bool,
    is_best_slot: bool = False,
) -> Optional[Path]:
    """Move untagged pre-schema checkpoints aside on fresh runs; reject mismatched identities."""
    if not output.exists():
        return None

    try:
        existing = torch.load(str(output), map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
        if is_best_slot:
            return None
        raise
    if not isinstance(existing, dict):
        raise ValueError("Checkpoint model identity requires checkpoint metadata")
    has_identity = bool(existing.get("model_name") or existing.get("model_path"))
    if allow_archive and not has_identity:
        backup_path = output.with_name(f"{output.stem}.legacy_backup{output.suffix}")
        os.replace(str(output), str(backup_path))
        return backup_path
    if (has_identity or not is_best_slot
            or "model_state_dict" in existing or "actor_state_dict" in existing):
        validate_model_identity(existing, expected_model_name)
    return None


def train_ppo(
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    num_envs: int = 64,
    rollout_steps: int = 128,
    max_iterations: Optional[int] = None,
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_epsilon: float = 0.2,
    entropy_coef: float = 0.002,
    value_loss_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    num_epochs: int = 4,
    mini_batch_size: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
    best_save_path: Optional[Union[str, Path]] = None,
    dry_run: bool = False,
    device: Optional[str] = None,
    verbose: bool = True,
    start_stage: int = 0,
    hold_iters: int = 6,
    resume: bool = False,
    load_checkpoint: Optional[Union[str, Path]] = None,
    terrain_mode: str = "curriculum",
    log_interval: int = 50,
    save_interval: int = 250,
    stand_first: bool = False,
    friction_min: float = 1.1,
    friction_max: float = 1.6,
    target_kl: float = 0.015,
    min_lr: float = 1e-5,
    max_lr: float = 1e-3,
    entropy_coef_end: Optional[float] = None,
    max_log_std: float = -1.05,
    randomize_pillars: bool = False,
    pillar_density: float = 1.0,
    pillar_jitter: float = 0.06,
    squash_actions: Optional[bool] = None,
    symmetry_coef: float = 0.5,
    max_action_delay: int = 0,
    zero_cmd_prob: float = 0.0,
    turn_in_place_prob: float = 0.0,
    curriculum_smoothness: bool = False,
    enable_limp_fall: bool = False,
    limp_kp_scale: float = 0.25,
    enable_head_ema_penalty: bool = False,
    action_over_limit_threshold: Optional[float] = None,
    enable_battery_sag: bool = False,
    encoder_bias_rad: float = 0.0,
    imu_mount_max_rad: float = 0.0,
    delay_joint_vel_obs: bool = False,
    stage3_mixed_spawn: bool = True,
    min_resume_std: Optional[float] = None,
    reset_optimizer_on_resume: bool = False,
    snapshot_interval: int = 0,
    pillar_refresh_interval: int = 20,
    stage3_flat_retention_prob: float = 0.0,
    stage3_subcurriculum: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute PPO training pipeline using ParallelSimRunner."""
    model_path = resolve_v2_model_path(model_path)
    if not 0.0 <= float(stage3_flat_retention_prob) <= 1.0:
        raise ValueError("stage3_flat_retention_prob must be in [0.0, 1.0]")
    if stage3_subcurriculum and (not stage3_mixed_spawn or stage3_flat_retention_prob >= 1.0):
        raise ValueError("Stage 3 subcurriculum requires stage3_mixed_spawn=True and stage3_flat_retention_prob < 1.0")
    if int(snapshot_interval) < 0:
        raise ValueError("snapshot_interval must be >= 0")
    if int(pillar_refresh_interval) < 1:
        raise ValueError("pillar_refresh_interval must be >= 1")
    if squash_actions is not None and type(squash_actions) is not bool:
        raise ValueError("squash_actions must be boolean")
    if device is None:
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        if device.startswith("cuda") and not torch.cuda.is_available():
            if verbose:
                print("[WARNING] PyTorch is not compiled with CUDA on this environment. Falling back to CPU.")
            device_str = "cpu"
        else:
            device_str = device
    dev = torch.device(device_str)
    if min_resume_std is not None:
        if not resume:
            raise ValueError("min_resume_std is only valid with resume=True")
        if not math.isfinite(float(min_resume_std)) or float(min_resume_std) <= 0.0:
            raise ValueError("min_resume_std must be finite and greater than zero")
        if math.log(float(min_resume_std)) > float(max_log_std):
            raise ValueError("min_resume_std exceeds max_log_std")
    if reset_optimizer_on_resume and not resume:
        raise ValueError("reset_optimizer_on_resume is only valid with resume=True")

    current_stage = int(start_stage)
    hold_count = 0
    stage3_stair_height = STAGE3_SUBCURRICULUM_HEIGHTS[0]

    if max_iterations is None:
        max_iterations = 1 if dry_run else 100

    # In dry-run mode, configure fast lightweight execution
    if dry_run:
        num_envs = min(num_envs, 4)
        rollout_steps = min(rollout_steps, 4)
        max_iterations = max(1, max_iterations)
        num_epochs = 1
        if verbose:
            print(f"[PPO] Dry-run mode enabled: {max_iterations} iteration(s), {num_envs} envs, {rollout_steps} rollout steps.")

    if save_path is None:
        save_path = DEFAULT_SAVE_PATH
    save_path = Path(save_path).resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_prefix = save_path.stem[:-4] if save_path.stem.endswith("_ppo") else save_path.stem
    if best_save_path is None:
        best_save_path = save_path.parent / f"{ckpt_prefix}_best.pt"
    else:
        best_save_path = Path(best_save_path).resolve()
        best_save_path.parent.mkdir(parents=True, exist_ok=True)

    latest_save_path = save_path.parent / f"{ckpt_prefix}_latest.pt"
    if best_save_path in (save_path, latest_save_path):
        raise ValueError("best_save_path must be separate from progress checkpoint paths")
    if load_checkpoint is not None and not resume:
        source_path = Path(load_checkpoint).resolve()
        if source_path in (save_path, latest_save_path, best_save_path):
            raise ValueError("Transfer requires new output paths; do not overwrite the source checkpoint")

    # Resolve resume metadata before constructing the runner, whose constructor
    # resets its starts. Omission inherits the saved opt-in or active height;
    # explicit opt-out must never silently replace that height with the default stairs.
    ckpt_to_load = None
    if load_checkpoint is not None:
        ckpt_to_load = Path(load_checkpoint).resolve()
    elif resume and save_path.exists():
        ckpt_to_load = save_path
    resume_ckpt = None
    if resume and ckpt_to_load is not None and ckpt_to_load.exists():
        resume_ckpt = torch.load(str(ckpt_to_load), map_location=dev, weights_only=False)
        if not isinstance(resume_ckpt, dict):
            raise ValueError("V2 checkpoint model identity metadata is required")
        validate_model_identity(resume_ckpt, MODEL_NAME)
        restored_height = resume_ckpt.get("stage3_stair_height")
        if restored_height is not None:
            if restored_height not in STAGE3_SUBCURRICULUM_HEIGHTS:
                raise ValueError("Checkpoint stage3_stair_height is not a sub-curriculum level")
            if stage3_subcurriculum is False:
                if restored_height != STAGES[3].stair_step_h:
                    raise ValueError("--no-stage3-subcurriculum would discard the active checkpoint stage3_stair_height")
            else:
                stage3_subcurriculum = True
                stage3_stair_height = float(restored_height)
        elif stage3_subcurriculum is None:
            # Earlier stages have no active height but still carry the opt-in.
            stage3_subcurriculum = bool(resume_ckpt.get("stage3_subcurriculum", False))
        current_stage = max(current_stage, int(resume_ckpt.get("stage", current_stage)))
    stage3_subcurriculum = bool(stage3_subcurriculum)
    if stage3_subcurriculum and (not stage3_mixed_spawn or stage3_flat_retention_prob >= 1.0):
        raise ValueError("Stage 3 subcurriculum requires stage3_mixed_spawn=True and stage3_flat_retention_prob < 1.0")

    # Validate every existing output before any write, archiving pre-schema checkpoints on fresh runs.
    allow_legacy_archive = (not resume and load_checkpoint is None)
    for output in (save_path, latest_save_path, best_save_path):
        _archive_legacy_output_if_unverified(
            output,
            MODEL_NAME,
            allow_archive=allow_legacy_archive,
            is_best_slot=(output == best_save_path),
        )

    # The actual best file is the only authority for historical selection.
    best_record = None
    best_stage = current_stage
    best_reward = best_dist_x = -float("inf")
    if resume and best_save_path.exists():
        try:
            previous = torch.load(str(best_save_path), map_location="cpu", weights_only=False)
            record = previous.get("best_selection")
            if (isinstance(record, dict) and isinstance(record.get("protocol"), dict)
                    and record["protocol"].get("mode") == "walk"
                    and all(math.isfinite(float(record[k])) for k in ("det_distance_x", "det_reward"))
                    and float(record["det_distance_x"]) >= 0.05):
                best_record = dict(record)
                best_stage = int(record["stage"])
                best_reward = float(record["mean_reward"])
                best_dist_x = float(record["mean_distance_x"])
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError):
            pass

    # Initialize environment
    sim_model_path = Path(model_path).resolve()
    if not sim_model_path.exists():
        # Fallback search if path is relative
        fallback = next((base / model_path for base in (REPO_ROOT, SRC_ROOT) if (base / model_path).exists()), None)
        if fallback is not None:
            sim_model_path = fallback
        else:
            raise FileNotFoundError(f"MuJoCo model not found at {sim_model_path}")

    runner = ParallelSimRunner(
        model_path=sim_model_path,
        num_envs=num_envs,
        decimation=10,
        stage=current_stage,
        terrain_mode=terrain_mode,
        max_episode_steps=stage_max_episode_steps(current_stage, terrain_mode),
        stage3_mixed_spawn=stage3_mixed_spawn,
        stage3_flat_retention_prob=stage3_flat_retention_prob,
        stair_step_h=(stage3_stair_height if stage3_subcurriculum
                      and terrain_mode == "curriculum" and current_stage == 3 else None),
        stand_still=stand_first,
        friction_range=(friction_min, friction_max),
        randomize_pillars=randomize_pillars,
        pillar_density=pillar_density,
        pillar_jitter_xy=pillar_jitter,
        max_action_delay_steps=max_action_delay,
        zero_cmd_prob=zero_cmd_prob,
        turn_in_place_prob=turn_in_place_prob,
        enable_limp_fall=enable_limp_fall,
        limp_kp_scale=limp_kp_scale,
        enable_head_ema_penalty=enable_head_ema_penalty,
        action_over_limit_threshold=action_over_limit_threshold,
        enable_battery_sag=enable_battery_sag,
        encoder_bias_rad=encoder_bias_rad,
        imu_mount_max_rad=imu_mount_max_rad,
        delay_joint_vel_obs=delay_joint_vel_obs,
        nav_goal_xy=None,
    )
    if curriculum_smoothness:
        runner.cfg = MicroDuck8DoFConfig()
        runner.cfg.REWARD_WEIGHTS = dict(runner.cfg.REWARD_WEIGHTS)

    obs_dim = runner.obs_dim
    critic_obs_dim = getattr(runner, "privileged_obs_dim", obs_dim)
    from sim.env.policy_contract import observation_schema, validate_observation_schema
    schema = observation_schema(obs_dim, runner.embed_phase_clock, runner.control_dt)
    action_dim = runner.action_dim
    hidden_dim = 256

    # Instantiate ActorCritic network & Adam optimizer
    model = ActorCritic(
        obs_dim=obs_dim,
        action_dim=action_dim,
        hidden_dim=hidden_dim,
        max_log_std=max_log_std,
        critic_obs_dim=critic_obs_dim,
        squash_actions=True if squash_actions is None else squash_actions,
    ).to(dev)

    obs_rms = RunningMeanStd(shape=obs_dim, clip=10.0)
    critic_obs_rms = RunningMeanStd(shape=critic_obs_dim, clip=10.0)
    use_sym = float(symmetry_coef) > 0.0

    def update_rms_pair(raw_obs: np.ndarray, raw_critic: np.ndarray) -> None:
        obs_arr = np.asarray(raw_obs, dtype=np.float32)
        crit_arr = np.asarray(raw_critic, dtype=np.float32)
        valid_rows = np.all(np.isfinite(obs_arr), axis=-1) & np.all(np.isfinite(crit_arr), axis=-1)
        if not np.any(valid_rows):
            return
        obs_arr = obs_arr[valid_rows]
        crit_arr = crit_arr[valid_rows]
        if use_sym and obs_dim in (37, 42):
            obs_rms.update(np.concatenate([obs_arr, mirror_obs(obs_arr)], axis=0))
        else:
            obs_rms.update(obs_arr)
        if use_sym and critic_obs_dim in (48, 53):
            critic_obs_rms.update(np.concatenate([crit_arr, mirror_critic_obs(crit_arr)], axis=0))
        else:
            critic_obs_rms.update(crit_arr)

    def get_runner_critic_obs(raw_obs=None, env_indices=None):
        if hasattr(runner, "get_privileged_obs"):
            return runner.get_privileged_obs(raw_obs=raw_obs, env_indices=env_indices)
        if raw_obs is not None:
            return raw_obs if env_indices is None else raw_obs[env_indices]
        obs_list = [runner._extract_obs(i) for i in (range(runner.num_envs) if env_indices is None else env_indices)]
        return np.array(obs_list, dtype=np.float32)

    def reset_training_envs():
        if not (stage3_subcurriculum and terrain_mode == "curriculum" and current_stage == 3):
            return runner.reset()
        # Pillar randomization reapplies the stage layout. Preserve the selected
        # risers before resetting robots, including support-height tread starts.
        stair_z = runner.model.geom_pos[runner.terrain_gids, 2].copy()
        runner.randomize_stage_pillars()
        if not np.array_equal(runner.model.geom_pos[runner.terrain_gids, 2], stair_z):
            import mujoco
            runner.model.geom_pos[runner.terrain_gids, 2] = stair_z
            mujoco.mj_setConst(runner.model, runner._dynamics_data)
        return runner.reset(env_ids=range(runner.num_envs))

    current_lr = float(learning_rate)
    eff_entropy_end = (
        float(entropy_coef_end)
        if entropy_coef_end is not None
        else min(float(entropy_coef), 0.0005)
    )
    optimizer = optim.Adam(model.parameters(), lr=current_lr, eps=1e-5)

    # Resume from checkpoint if requested or exists
    transfer_loaded = False
    optimizer_loaded = False
    loaded_iters = 0
    total_timesteps = 0
    if ckpt_to_load is not None:
        if ckpt_to_load.exists():
            ckpt = (resume_ckpt if resume_ckpt is not None else
                    torch.load(str(ckpt_to_load), map_location=dev, weights_only=False))
            try:
                if not isinstance(ckpt, dict):
                    raise ValueError("V2 checkpoint model identity metadata is required")
                validate_model_identity(ckpt, MODEL_NAME)
            except Exception:
                runner.close()
                raise
            if "observation_schema" in ckpt:
                try:
                    validate_observation_schema(ckpt["observation_schema"])
                except ValueError:
                    runner.close()
                    raise
            if resume:
                try:
                    validate_model_identity(ckpt, MODEL_NAME)
                    for field, expected in (("obs_dim", obs_dim), ("critic_obs_dim", critic_obs_dim), ("action_dim", action_dim), ("hidden_dim", hidden_dim)):
                        if field in ckpt and ckpt[field] != expected:
                            raise ValueError(f"Checkpoint {field} mismatch")
                    if "observation_schema" not in ckpt:
                        raise ValueError("Legacy checkpoint has no observation_schema; use explicit transfer with verified clock provenance")
                    if validate_observation_schema(ckpt["observation_schema"]) != schema:
                        raise ValueError("Checkpoint observation_schema mismatch")
                    if ckpt.get("terrain_mode", terrain_mode) != terrain_mode:
                        raise ValueError("Checkpoint terrain mismatch; use explicit transfer")
                    if "squash_actions" in ckpt and type(ckpt["squash_actions"]) is not bool:
                        raise ValueError("Checkpoint action transform must be boolean")
                    state = ckpt.get("model_state_dict")
                    expected_state = model.state_dict()
                    if (not isinstance(state, dict) or state.keys() != expected_state.keys()
                            or any(not isinstance(state[key], torch.Tensor) or state[key].shape != tensor.shape
                                   for key, tensor in expected_state.items())):
                        raise ValueError("Checkpoint model tensor shapes are incompatible with resume; use explicit transfer")
                    resolved_squash = bool(ckpt.get("squash_actions", False))
                    if squash_actions is not None and squash_actions != resolved_squash:
                        raise ValueError("Checkpoint squash_actions disagrees with requested action transform")
                except Exception:
                    runner.close()
                    raise
                model.squash_actions = resolved_squash
            else:
                try:
                    if "squash_actions" in ckpt:
                        if type(ckpt["squash_actions"]) is not bool:
                            raise ValueError("Checkpoint action transform must be boolean")
                        resolved_squash = ckpt["squash_actions"] if squash_actions is None else squash_actions
                    elif squash_actions is not None:
                        resolved_squash = squash_actions
                    else:
                        raise ValueError("Legacy checkpoint has no squash_actions metadata; pass explicit squash_actions for transfer")
                except Exception:
                    runner.close()
                    raise
                model.squash_actions = resolved_squash
            # Validate actor and critic statistics completely before assigning either.
            pending_rms = []
            try:
                _require_finite_tensors(ckpt)
                for key, destination in (("obs_rms", obs_rms), ("critic_obs_rms", critic_obs_rms)):
                    if key in ckpt:
                        source_shape = ckpt.get("critic_obs_dim", critic_obs_dim) if key == "critic_obs_rms" else obs_dim
                        candidate = RunningMeanStd(shape=source_shape)
                        candidate.load_state_dict(ckpt[key])
                        if candidate.shape == destination.shape:
                            pending_rms.append((destination, candidate.state_dict()))
                        elif resume:
                            raise ValueError(f"Invalid RMS shape for {key}")
                for destination, state in pending_rms:
                    destination.load_state_dict(state)
            except Exception:
                runner.close()
                raise

            critic_weight = None
            if "model_state_dict" in ckpt and "critic.0.weight" in ckpt["model_state_dict"]:
                critic_weight = ckpt["model_state_dict"]["critic.0.weight"]
            elif "critic_state_dict" in ckpt and "0.weight" in ckpt["critic_state_dict"]:
                critic_weight = ckpt["critic_state_dict"]["0.weight"]

            mismatched_critic = (critic_weight is not None and critic_weight.shape[1] != model.critic_obs_dim)

            model_loaded = False
            if mismatched_critic:
                if "actor_state_dict" in ckpt:
                    model.actor.load_state_dict(ckpt["actor_state_dict"])
                elif "model_state_dict" in ckpt:
                    actor_state = {k.replace("actor.", ""): v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor.")}
                    model.actor.load_state_dict(actor_state)
                if "model_state_dict" in ckpt and "log_std" in ckpt["model_state_dict"]:
                    with torch.no_grad():
                        model.log_std.data.copy_(ckpt["model_state_dict"]["log_std"])

                shared_dim = min(critic_weight.shape[1], model.critic_obs_dim)
                c_dict = ckpt.get("critic_state_dict")
                m_dict = ckpt.get("model_state_dict")
                with torch.no_grad():
                    if c_dict is not None:
                        model.critic[0].weight[:, :shared_dim].copy_(c_dict["0.weight"][:, :shared_dim])
                        if "0.bias" in c_dict:
                            model.critic[0].bias.copy_(c_dict["0.bias"])
                        if "2.weight" in c_dict:
                            model.critic[2].weight.copy_(c_dict["2.weight"])
                        if "2.bias" in c_dict:
                            model.critic[2].bias.copy_(c_dict["2.bias"])
                        if "4.weight" in c_dict:
                            model.critic[4].weight.copy_(c_dict["4.weight"])
                        if "4.bias" in c_dict:
                            model.critic[4].bias.copy_(c_dict["4.bias"])
                    elif m_dict is not None:
                        model.critic[0].weight[:, :shared_dim].copy_(m_dict["critic.0.weight"][:, :shared_dim])
                        if "critic.0.bias" in m_dict:
                            model.critic[0].bias.copy_(m_dict["critic.0.bias"])
                        if "critic.2.weight" in m_dict:
                            model.critic[2].weight.copy_(m_dict["critic.2.weight"])
                        if "critic.2.bias" in m_dict:
                            model.critic[2].bias.copy_(m_dict["critic.2.bias"])
                        if "critic.4.weight" in m_dict:
                            model.critic[4].weight.copy_(m_dict["critic.4.weight"])
                        if "critic.4.bias" in m_dict:
                            model.critic[4].bias.copy_(m_dict["critic.4.bias"])
                model_loaded = True
                optimizer_loaded = False
            else:
                if "model_state_dict" in ckpt:
                    model.load_state_dict(ckpt["model_state_dict"])
                    model_loaded = True
                elif "actor_state_dict" in ckpt:
                    model.actor.load_state_dict(ckpt["actor_state_dict"])
                    if "critic_state_dict" in ckpt:
                        model.critic.load_state_dict(ckpt["critic_state_dict"])
                    model_loaded = True
                if "optimizer_state_dict" in ckpt and resume and not reset_optimizer_on_resume:
                    try:
                        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                        optimizer_loaded = True
                    except (ValueError, TypeError, KeyError) as exc:
                        runner.close()
                        raise ValueError("Checkpoint optimizer state is incompatible with resume") from exc
            loaded_stage = ckpt.get("stage", current_stage)
            if loaded_stage > current_stage:
                current_stage = loaded_stage
                runner.set_stage(current_stage)
                runner.max_episode_steps = stage_max_episode_steps(current_stage, terrain_mode)
            if resume:
                if min_resume_std is not None:
                    model.min_log_std = max(model.min_log_std, math.log(float(min_resume_std)))
                    with torch.no_grad():
                        model.log_std.data.clamp_(min=model.min_log_std, max=model.max_log_std)
                loaded_iters = int(ckpt.get("iterations", 0))
                total_timesteps = int(ckpt.get("total_timesteps", 0))
                if reset_optimizer_on_resume:
                    current_lr = float(learning_rate)
                    if ("learning_rate" in ckpt and math.isfinite(float(ckpt["learning_rate"]))
                            and float(ckpt["learning_rate"]) > 0):
                        current_lr = min(current_lr, float(ckpt["learning_rate"]))
                    if target_kl > 0:
                        current_lr = min(max_lr, max(min_lr, current_lr))
                elif "learning_rate" in ckpt:
                    current_lr = float(ckpt["learning_rate"])
                    if target_kl > 0:
                        current_lr = min(max_lr, max(min_lr, current_lr))
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr
            elif load_checkpoint is not None and model_loaded:
                transfer_loaded = True
                raw_lr = ckpt.get("learning_rate")
                if raw_lr is not None:
                    try:
                        flt_lr = float(raw_lr)
                        if math.isfinite(flt_lr) and flt_lr > 0:
                            current_lr = min(current_lr, flt_lr)
                            if target_kl > 0:
                                current_lr = min(max_lr, max(min_lr, current_lr))
                            for pg in optimizer.param_groups:
                                pg["lr"] = current_lr
                    except (TypeError, ValueError):
                        pass
            if verbose:
                mode_label = "Resumed training" if resume else "Transferred policy"
                print(f"[PPO] {mode_label} from checkpoint: {ckpt_to_load} (Stage {current_stage}, {total_timesteps} previous timesteps, {loaded_iters} iters)")
        else:
            if verbose:
                print(f"[PPO] Checkpoint {ckpt_to_load} not found. Starting training from scratch.")

    batch_size = num_envs * rollout_steps
    if mini_batch_size is None or mini_batch_size > batch_size:
        mini_batch_size = max(1, batch_size // 4)

    # Storage buffers
    obs_buffer = torch.zeros((rollout_steps, num_envs, obs_dim), dtype=torch.float32, device=dev)
    critic_obs_buffer = torch.zeros((rollout_steps, num_envs, critic_obs_dim), dtype=torch.float32, device=dev)
    actions_buffer = torch.zeros((rollout_steps, num_envs, action_dim), dtype=torch.float32, device=dev)
    latent_buffer = torch.zeros_like(actions_buffer)
    log_probs_buffer = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=dev)
    raw_rewards_buffer = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=dev)
    rewards_buffer = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=dev)
    dones_buffer = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=dev)
    values_buffer = torch.zeros((rollout_steps, num_envs), dtype=torch.float32, device=dev)

    # Height changes use the runner's stage API to clear completed cohort and
    # episode statistics before the synchronized reset creates new starts.
    if stage3_subcurriculum and terrain_mode == "curriculum" and current_stage == 3:
        runner.set_stage(current_stage, stair_step_h=stage3_stair_height)

    # Initial state
    current_obs_raw = reset_training_envs()
    current_critic_raw = get_runner_critic_obs(raw_obs=current_obs_raw)
    update_rms_pair(current_obs_raw, current_critic_raw)
    current_obs = torch.as_tensor(obs_rms.normalize(current_obs_raw), dtype=torch.float32, device=dev)
    current_critic_obs = torch.as_tensor(critic_obs_rms.normalize(current_critic_raw), dtype=torch.float32, device=dev)

    start_time = time.perf_counter()
    eval_runner: Optional[ParallelSimRunner] = None
    with torch.no_grad():
        initial_action_std = float(
            torch.exp(torch.clamp(model.log_std, model.min_log_std, model.max_log_std)).mean().item()
        )

    metrics = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "symmetry_loss": 0.0,
        "total_loss": 0.0,
        "mean_reward": 0.0,
        "approx_kl": 0.0,
        "learning_rate": current_lr,
        "entropy_coef": float(entropy_coef),
        "action_std_mean": initial_action_std,
    }
    if stage3_subcurriculum and terrain_mode == "curriculum" and current_stage == 3:
        metrics["stage3_stair_height"] = stage3_stair_height

    def refresh_stage3_cohorts():
        # Publish both views of the same episode window together, including
        # immediately after a stage or riser-height change clears the window.
        metrics.update(
            stage3_cohorts=runner.get_stage3_cohort_metrics(),
            stage3_cohort_stats=runner.get_stage3_cohort_stats(),
        )

    eval_protocol = deterministic_eval_protocol(
        sim_model_path, terrain_mode, obs_dim, model.squash_actions,
        max_action_delay=max_action_delay, stage=current_stage,
        randomize_pillars=randomize_pillars, pillar_density=pillar_density, pillar_jitter=pillar_jitter,
    )

    def checkpoint_payload(iteration, stage, selection):
        return {
            "model_state_dict": model.state_dict(), "actor_state_dict": model.actor.state_dict(),
            "critic_state_dict": model.critic.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "obs_dim": obs_dim, "critic_obs_dim": critic_obs_dim, "action_dim": action_dim,
            "hidden_dim": hidden_dim, "observation_schema": dict(schema), "obs_rms": obs_rms.state_dict(),
            "critic_obs_rms": critic_obs_rms.state_dict(), "squash_actions": model.squash_actions,
            "model_path": str(MODEL_PATH), "model_name": MODEL_NAME,
            "iterations": iteration, "learning_rate": current_lr, "stage": stage,
            "terrain_mode": terrain_mode, "total_timesteps": total_timesteps,
            # Persist the opt-in even before Stage 3 activates a stair height.
            "stage3_subcurriculum": bool(stage3_subcurriculum),
            "stage3_stair_height": (stage3_stair_height if stage3_subcurriculum
                                    and terrain_mode == "curriculum" and stage == 3 else None),
            "elapsed_seconds": time.perf_counter() - start_time, "metrics": dict(metrics),
            "evaluation_protocol": dict(eval_protocol), "best_selection": selection,
            "best_stage": selection["stage"] if selection else stage,
            "best_reward": selection["mean_reward"] if selection else -float("inf"),
            "best_distance_x": selection["mean_distance_x"] if selection else -float("inf"),
            "best_det_distance_x": selection["det_distance_x"] if selection else -float("inf"),
        }

    start_iteration = loaded_iters + 1
    total_target_iters = loaded_iters + max_iterations
    prior_refresh_interval = None

    try:
        for iteration in range(start_iteration, total_target_iters + 1):
            iter_start = time.perf_counter()

            # Shared geometry changes require a synchronized reset. Leave enough
            # time for asynchronous Stage 3 episodes to traverse the whole course.
            runner.randomize_dynamics()
            refresh_interval = effective_pillar_refresh_interval(
                pillar_refresh_interval, rollout_steps, runner.max_episode_steps, terrain_mode, current_stage,
            )
            if (verbose and randomize_pillars and refresh_interval != pillar_refresh_interval
                    and refresh_interval != prior_refresh_interval):
                print(f"[PPO] Stage {current_stage} pillar refresh: every {refresh_interval} iterations "
                      f"({refresh_interval * rollout_steps} control steps; requested {pillar_refresh_interval}).")
            prior_refresh_interval = refresh_interval
            if (iteration > start_iteration and (iteration - start_iteration) % refresh_interval == 0
                    and randomize_pillars and runner._has_active_obstacles()):
                current_obs_raw = reset_training_envs()
                current_critic_raw = get_runner_critic_obs(raw_obs=current_obs_raw)
                update_rms_pair(current_obs_raw, current_critic_raw)
                current_obs = torch.as_tensor(obs_rms.normalize(current_obs_raw), dtype=torch.float32, device=dev)
                current_critic_obs = torch.as_tensor(critic_obs_rms.normalize(current_critic_raw), dtype=torch.float32, device=dev)

            progress = (
                0.0
                if total_target_iters <= 1
                else min(1.0, max(0.0, (iteration - 1) / (total_target_iters - 1)))
            )
            current_entropy_coef = float(entropy_coef) + (eff_entropy_end - float(entropy_coef)) * progress
            if curriculum_smoothness and hasattr(runner, "cfg") and hasattr(runner.cfg, "REWARD_WEIGHTS"):
                runner.cfg.REWARD_WEIGHTS["action_rate_penalty"] = compute_scheduled_action_rate_weight(progress)

            # Smooth velocity warmup over first 15 iterations: stabilize early stepping balance
            if not stand_first and not transfer_loaded and iteration <= 15:
                max_cmd_vx = 0.15 + 0.35 * (iteration / 15.0)
                walk_mask = ~getattr(runner, "in_goal_zone", np.zeros(num_envs, dtype=bool))
                walk_mask &= runner.commands[:, 0] > 0.0
                walk_mask &= (getattr(runner, "cmd_modes", np.zeros(num_envs))
                              == int(LocomotionMode.WALK))
                walk_mask &= ~getattr(runner, "ep_flat_retention", np.zeros(num_envs, dtype=bool))
                nav_active = callable(getattr(runner, "_nav_active", None)) and bool(runner._nav_active())
                if nav_active:
                    walk_mask[:] = False
                old_commands = runner.commands.copy()
                runner.commands[walk_mask, 0] = np.clip(runner.commands[walk_mask, 0], 0.08, max_cmd_vx)
                if not np.array_equal(old_commands, runner.commands):
                    # The command is part of both actor and critic observations. Rebuild both
                    # before sampling an action so the transition is internally consistent.
                    current_obs_raw = runner.get_observations()
                    current_critic_raw = get_runner_critic_obs(raw_obs=current_obs_raw)
                    update_rms_pair(current_obs_raw, current_critic_raw)
                    current_obs = torch.as_tensor(
                        obs_rms.normalize(current_obs_raw), dtype=torch.float32, device=dev
                    )
                    current_critic_obs = torch.as_tensor(
                        critic_obs_rms.normalize(current_critic_raw), dtype=torch.float32, device=dev
                    )

            # ------------------------------------------------------------------
            # Phase 1: Rollout Collection
            # ------------------------------------------------------------------
            rollout_stage = current_stage
            rollout_standing = bool(getattr(runner, "stand_still", False))
            model.eval()
            action_stats = np.zeros(3, dtype=np.float64)
            component_totals = {}
            terminal_reason_counts = {}
            step_lin_vels: List[float] = []
            for step in range(rollout_steps):
                with torch.no_grad():
                    actions, log_probs, _, values, latent = model.get_action_and_value(
                        current_obs, critic_obs=current_critic_obs, return_pre_tanh=True
                    )
                    deterministic_actions = model.forward_actor(current_obs)
                    action_stats += [float(deterministic_actions.abs().mean()),
                                     float((actions - deterministic_actions).abs().mean()),
                                     float((actions.abs() > 0.99).float().mean())]

                # Squashed samples reach physics unchanged; legacy policies keep their old clipping.
                actions_np = actions.cpu().numpy()
                if not np.all(np.isfinite(actions_np)):
                    raise ValueError("Non-finite policy action")
                if model.squash_actions and np.any(np.abs(actions_np) > 1):
                    raise ValueError("Squashed policy action outside [-1, 1]")
                actions_clamped = actions_np if model.squash_actions else np.clip(actions_np, -1.0, 1.0)

                if hasattr(runner, "step_arrays"):
                    next_obs_raw, rewards_np, dones_np, step_info = runner.step_arrays(actions_clamped)
                    step_lin_vels.append(float(step_info["tracking_lin_vel"]))
                    for key, val in step_info.get("reward_components", {}).items():
                        component_totals[key] = component_totals.get(key, 0.0) + float(val)
                    for key, val in step_info.get("terminal_reason_counts", {}).items():
                        terminal_reason_counts[key] = terminal_reason_counts.get(key, 0) + int(val)
                    raw_step_rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=dev)
                    raw_rewards_buffer[step] = raw_step_rewards

                    time_outs_np = step_info["time_outs"]
                    if np.any(time_outs_np):
                        timeout_mask = torch.as_tensor(time_outs_np, dtype=torch.bool, device=dev)
                        term_crit = step_info.get("terminal_critic_obs", step_info.get("terminal_obs"))
                        norm_term = critic_obs_rms.normalize(term_crit)
                        terminal_obs_tensor = torch.as_tensor(norm_term, dtype=torch.float32, device=dev)
                        with torch.no_grad():
                            terminal_values = model.forward_critic(terminal_obs_tensor)
                        step_rewards = apply_timeout_bootstrap(
                            raw_step_rewards, timeout_mask, terminal_values, gamma=gamma
                        )
                    else:
                        step_rewards = raw_step_rewards
                else:
                    next_obs_raw, rewards_np, dones_np, infos = runner.step(actions_clamped)
                    step_lin_vels.append(float(np.mean([info.get("tracking_lin_vel", 0.0) for info in infos])))
                    raw_step_rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=dev)
                    raw_rewards_buffer[step] = raw_step_rewards

                    step_rewards = raw_step_rewards.clone()
                    timeout_mask = torch.tensor(
                        [info.get("time_outs", False) for info in infos],
                        dtype=torch.bool,
                        device=dev,
                    )
                    if timeout_mask.any():
                        timeout_indices = torch.where(timeout_mask)[0]
                        terminal_obs_list = [
                            infos[idx.item()].get("terminal_critic_obs", infos[idx.item()]["terminal_obs"])
                            for idx in timeout_indices
                        ]
                        norm_term = critic_obs_rms.normalize(np.stack(terminal_obs_list))
                        terminal_obs_tensor = torch.as_tensor(norm_term, dtype=torch.float32, device=dev)
                        with torch.no_grad():
                            terminal_values = model.forward_critic(terminal_obs_tensor)
                        step_rewards = apply_timeout_bootstrap(
                            step_rewards, timeout_mask, terminal_values, gamma=gamma
                        )

                # Store into buffers
                obs_buffer[step] = current_obs
                critic_obs_buffer[step] = current_critic_obs
                latent_buffer[step] = latent
                actions_buffer[step] = actions
                log_probs_buffer[step] = log_probs
                values_buffer[step] = values
                rewards_buffer[step] = step_rewards
                dones_buffer[step] = torch.as_tensor(dones_np, dtype=torch.float32, device=dev)

                next_critic_raw = get_runner_critic_obs(raw_obs=next_obs_raw)
                update_rms_pair(next_obs_raw, next_critic_raw)
                current_obs = torch.as_tensor(obs_rms.normalize(next_obs_raw), dtype=torch.float32, device=dev)
                current_critic_obs = torch.as_tensor(critic_obs_rms.normalize(next_critic_raw), dtype=torch.float32, device=dev)
                total_timesteps += num_envs

            # Compute bootstrap value for the final step
            with torch.no_grad():
                next_value = model.forward_critic(current_critic_obs)

            # ------------------------------------------------------------------
            # Phase 2: Advantage Estimation (GAE)
            # ------------------------------------------------------------------
            advantages, returns = compute_gae(
                rewards=rewards_buffer,
                dones=dones_buffer,
                values=values_buffer,
                next_value=next_value,
                gamma=gamma,
                gae_lambda=gae_lambda,
            )

            # Flatten transitions
            b_obs = obs_buffer.reshape(-1, obs_dim)
            b_critic_obs = critic_obs_buffer.reshape(-1, critic_obs_dim)
            b_actions = actions_buffer.reshape(-1, action_dim)
            b_latents = latent_buffer.reshape(-1, action_dim)
            b_log_probs = log_probs_buffer.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)

            # Normalize advantages
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std(unbiased=False) + 1e-8)

            # ------------------------------------------------------------------
            # Phase 3: PPO Optimization Epochs
            # ------------------------------------------------------------------
            model.train()
            num_samples = b_obs.shape[0]
            indices = np.arange(num_samples)

            active_lr = current_lr
            if (
                transfer_loaded
                and not optimizer_loaded
                and iteration == start_iteration
                and target_kl > 0
            ):
                active_lr = min(current_lr, 1e-4)
                for pg in optimizer.param_groups:
                    pg["lr"] = active_lr

            epoch_policy_loss = 0.0
            epoch_value_loss = 0.0
            epoch_entropy = 0.0
            epoch_sym_loss = 0.0
            total_kl_sum = 0.0
            update_count = 0

            for _ in range(num_epochs):
                np.random.shuffle(indices)
                epoch_kl_sum = 0.0
                epoch_batches = 0
                for start_idx in range(0, num_samples, mini_batch_size):
                    end_idx = min(start_idx + mini_batch_size, num_samples)
                    mb_inds = indices[start_idx:end_idx]

                    _, new_log_probs, entropy, new_values = model.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds], critic_obs=b_critic_obs[mb_inds],
                        pre_tanh_action=b_latents[mb_inds] if model.squash_actions else None,
                    )

                    log_ratio = new_log_probs - b_log_probs[mb_inds]
                    ratio = torch.exp(log_ratio)

                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    kl_val = float(approx_kl.item())
                    epoch_kl_sum += kl_val
                    epoch_batches += 1
                    total_kl_sum += kl_val

                    # PPO Clipped Surrogate Loss
                    mb_adv = b_advantages[mb_inds]
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * mb_adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Value Function Loss with Huber / Smooth L1 (beta=2.0)
                    mb_ret = b_returns[mb_inds]
                    value_loss = 0.5 * F.smooth_l1_loss(new_values, mb_ret, beta=2.0)

                    # Total Loss with Entropy & Sagittal Symmetry Regularization
                    entropy_mean = entropy.mean()
                    sym_loss = (
                        compute_actor_symmetry_loss(model.forward_actor, b_obs[mb_inds])
                        if (use_sym and obs_dim in (37, 42))
                        else policy_loss.new_zeros(())
                    )
                    total_loss = (
                        policy_loss
                        + value_loss_coef * value_loss
                        - current_entropy_coef * entropy_mean
                        + float(symmetry_coef) * sym_loss
                    )

                    if not torch.isfinite(torch.stack((policy_loss, value_loss, entropy_mean, sym_loss, total_loss, approx_kl))).all():
                        raise ValueError("PPO loss must be finite before optimizer update")
                    optimizer.zero_grad()
                    total_loss.backward()
                    for parameter in model.parameters():
                        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                            raise ValueError("PPO gradients must be finite before optimizer update")
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
                    optimizer.step()
                    _require_finite_tensors(model.state_dict())
                    with torch.no_grad():
                        model.log_std.data.clamp_(model.min_log_std, model.max_log_std)

                    epoch_policy_loss += float(policy_loss.item())
                    epoch_value_loss += float(value_loss.item())
                    epoch_entropy += float(entropy_mean.item())
                    epoch_sym_loss += float(sym_loss.item())
                    update_count += 1

                epoch_mean_kl = epoch_kl_sum / max(1, epoch_batches)
                if target_kl > 0 and epoch_mean_kl > 2.0 * target_kl:
                    break

            if target_kl > 0 and update_count > 0:
                iter_mean_kl = total_kl_sum / update_count
                if iter_mean_kl > target_kl * 1.5:
                    current_lr = max(min_lr, active_lr / 1.5)
                elif 0.0 < iter_mean_kl < target_kl * 0.5:
                    current_lr = min(max_lr, active_lr * 1.5)
                else:
                    current_lr = active_lr
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr
            elif (
                transfer_loaded
                and not optimizer_loaded
                and iteration == start_iteration
                and target_kl > 0
            ):
                current_lr = active_lr
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

            if update_count > 0:
                metrics["policy_loss"] = epoch_policy_loss / update_count
                metrics["value_loss"] = epoch_value_loss / update_count
                metrics["entropy"] = epoch_entropy / update_count
                metrics["symmetry_loss"] = epoch_sym_loss / update_count
                metrics["total_loss"] = (
                    metrics["policy_loss"]
                    + value_loss_coef * metrics["value_loss"]
                    - current_entropy_coef * metrics["entropy"]
                    + float(symmetry_coef) * metrics["symmetry_loss"]
                )
                metrics["approx_kl"] = total_kl_sum / update_count
            else:
                metrics["approx_kl"] = 0.0

            metrics["learning_rate"] = current_lr
            metrics["entropy_coef"] = current_entropy_coef
            with torch.no_grad():
                metrics["action_std_mean"] = float(
                    torch.exp(torch.clamp(model.log_std, model.min_log_std, model.max_log_std)).mean().item()
                )
            # Evaluate terrain & obstacle curriculum progression
            rollout_stage = current_stage
            mean_ep_len = runner.get_mean_episode_length()
            mean_dist_x = runner.get_mean_distance_x()
            mean_dist_y = runner.get_mean_distance_y() if hasattr(runner, "get_mean_distance_y") else 0.0
            mean_swing_clr = runner.get_mean_swing_clearance() if hasattr(runner, "get_mean_swing_clearance") else 0.0
            mean_heel_rate = runner.get_mean_heel_rate() if hasattr(runner, "get_mean_heel_rate") else 0.0
            stage_req_dist = STAGE_MIN_DISTANCE_X.get(current_stage, STAGE_MIN_DISTANCE_X[max(STAGE_MIN_DISTANCE_X)])
            cohort_success_rate = runner.get_success_rate(stage_req_dist)
            rew_lin_vel_ratio = float(np.mean(step_lin_vels)) if step_lin_vels else 0.0

            metrics["mean_reward"] = float(raw_rewards_buffer.mean().item())
            metrics["bootstrapped_mean_reward"] = float(rewards_buffer.mean().item())
            metrics["mean_distance_x"] = float(mean_dist_x)
            metrics["mean_distance_y"] = float(mean_dist_y)
            metrics["mean_swing_clearance"] = float(mean_swing_clr)
            metrics["mean_heel_rate"] = float(mean_heel_rate)
            metrics["success_rate"] = float(cohort_success_rate)
            metrics["terminal_reason_counts"] = dict(terminal_reason_counts)
            metrics["rollout_stair_height"] = None
            if terrain_mode == "curriculum" and rollout_stage == 3:
                metrics["rollout_stair_height"] = (
                    stage3_stair_height if stage3_subcurriculum else STAGES[3].stair_step_h
                )
                refresh_stage3_cohorts()
            metrics["stage"] = current_stage
            metrics["hold_count"] = hold_count

            metrics["base_gaussian_entropy"] = metrics["entropy"]
            metrics["action_mean_abs"], metrics["action_noise_delta"], metrics["action_saturation_frac"] = (
                action_stats / rollout_steps).tolist()
            metrics["reward_components"] = {k: v / rollout_steps for k, v in component_totals.items()}
            eval_protocol = deterministic_eval_protocol(
                sim_model_path,
                terrain_mode,
                obs_dim,
                model.squash_actions,
                max_action_delay=max_action_delay,
                stage=rollout_stage,
                randomize_pillars=randomize_pillars,
                pillar_density=pillar_density, pillar_jitter=pillar_jitter,
            )
            metrics["evaluation_stage"] = rollout_stage
            metrics["evaluation_iteration"] = iteration
            metrics["evaluation_mode"] = "stand" if rollout_standing else "walk"
            metrics["evaluation_protocol"] = dict(eval_protocol)
            metrics["det_distance_x"] = metrics["det_reward"] = None
            metrics["det_success_rate"] = metrics["det_survival_rate"] = None
            metrics["best_rejection_reason"] = "dry_run" if dry_run else "standing_rollout"
            allow_best_eval = not (transfer_loaded and iteration == start_iteration
                                   and total_target_iters > start_iteration)
            if not dry_run and not rollout_standing and not allow_best_eval:
                metrics["best_rejection_reason"] = "transfer_warmup"
            if not dry_run and not rollout_standing and allow_best_eval:
                if eval_runner is None:
                    eval_runner = ParallelSimRunner(
                        model_path=str(sim_model_path), num_envs=1, decimation=10,
                        stage=rollout_stage, terrain_mode=terrain_mode, stand_still=False,
                        max_episode_steps=stage_max_episode_steps(rollout_stage, terrain_mode),
                        friction_range=(1.2, 1.2), randomize_pillars=False,
                        max_action_delay_steps=int(max_action_delay),
                        nav_goal_xy=None,
                        stage3_mixed_spawn=False,
                        stage3_flat_retention_prob=0.0,
                    )
                eval_runner.max_episode_steps = deterministic_eval_horizon(rollout_stage, terrain_mode)
                eval_parameters = inspect.signature(evaluate_deterministic_rollout).parameters
                accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in eval_parameters.values())
                eval_kwargs = {
                    key: value for key, value in {
                        "randomize_pillars": randomize_pillars and rollout_stage == 3 and terrain_mode == "curriculum",
                        "pillar_density": pillar_density, "pillar_jitter": pillar_jitter,
                    }.items() if key in eval_parameters or accepts_kwargs
                }
                if "return_details" in eval_parameters:
                    eval_kwargs["return_details"] = True
                eval_result = evaluate_deterministic_rollout(
                    model=model, obs_rms=obs_rms, model_path=sim_model_path,
                    stage=rollout_stage, terrain_mode=terrain_mode,
                    max_steps=deterministic_eval_horizon(rollout_stage, terrain_mode),
                    device=dev, eval_runner=eval_runner, max_action_delay=int(max_action_delay),
                    **eval_kwargs,
                )
                det_x, det_reward = eval_result[:2]
                det_details = eval_result[2] if len(eval_result) == 3 else {}
                metrics["det_distance_x"], metrics["det_reward"] = det_x, det_reward
                for key in ("det_success_rate", "det_survival_rate"):
                    metrics[key] = det_details.get(key)
                candidate = {
                    "stage": rollout_stage, "iteration": iteration, "protocol": dict(eval_protocol),
                    "det_distance_x": float(det_x) if det_x is not None else float("nan"),
                    "det_reward": float(det_reward) if det_reward is not None else float("nan"),
                    "det_success_rate": metrics["det_success_rate"],
                    "det_survival_rate": metrics["det_survival_rate"],
                    "mean_reward": metrics["mean_reward"], "mean_distance_x": metrics["mean_distance_x"],
                }
                accepted, reason = select_deterministic_candidate(candidate, best_record)
                metrics["best_rejection_reason"] = None if accepted else reason
                if accepted:
                    _atomic_torch_save(checkpoint_payload(iteration, rollout_stage, candidate), best_save_path)
                    best_record = candidate
                    best_stage = rollout_stage
                    best_reward, best_dist_x = candidate["mean_reward"], candidate["mean_distance_x"]
                    if verbose:
                        print(f"[PPO] [BEST] {best_save_path.name}: DetDistX={det_x:.3f}m")

            max_lat_drift = 0.45 if runner._has_active_obstacles() else 0.25
            if terrain_mode == "stairs":
                new_stage, hold_count = next_stair_stage(
                    stage=current_stage,
                    ep_len_mean=mean_ep_len,
                    rew_vx_ratio=rew_lin_vel_ratio,
                    hold_count=hold_count,
                    hold_iters=hold_iters,
                    mean_distance_x=mean_dist_x,
                    min_distance_x=stage_req_dist,
                    success_rate=cohort_success_rate,
                    mean_distance_y=mean_dist_y,
                    max_lateral_drift_y=max_lat_drift,
                    mean_swing_clearance=mean_swing_clr,
                )
            else:
                new_stage, hold_count = next_stage(
                    stage=current_stage,
                    ep_len_mean=mean_ep_len,
                    rew_lin_vel_ratio=rew_lin_vel_ratio,
                    hold_count=hold_count,
                    hold_iters=hold_iters,
                    mean_distance_x=mean_dist_x,
                    min_distance_x=stage_req_dist,
                    success_rate=cohort_success_rate,
                    mean_distance_y=mean_dist_y,
                    max_lateral_drift_y=max_lat_drift,
                    mean_swing_clearance=mean_swing_clr,
                )
            if new_stage != current_stage:
                if new_stage > rollout_stage:
                    target_stage_lr = min(float(learning_rate), max(current_lr, 0.5 * float(learning_rate)))
                    current_lr = min(max_lr, max(min_lr, target_stage_lr))
                    for pg in optimizer.param_groups:
                        pg["lr"] = current_lr
                    metrics["learning_rate"] = current_lr
                    stage_log_std_floor = min(model.max_log_std, max(model.min_log_std, math.log(0.22)))
                    with torch.no_grad():
                        model.log_std.data.clamp_(min=stage_log_std_floor, max=model.max_log_std)
                        metrics["action_std_mean"] = float(
                            torch.exp(torch.clamp(model.log_std, model.min_log_std, model.max_log_std)).mean().item()
                        )
                current_stage = new_stage
                if stage3_subcurriculum and terrain_mode == "curriculum" and current_stage == 3:
                    runner.set_stage(current_stage, stair_step_h=stage3_stair_height)
                    metrics["stage3_stair_height"] = stage3_stair_height
                else:
                    runner.set_stage(current_stage)
                runner.max_episode_steps = stage_max_episode_steps(current_stage, terrain_mode)
                current_obs_raw = reset_training_envs()
                if terrain_mode == "curriculum" and current_stage == 3:
                    refresh_stage3_cohorts()
                current_critic_raw = get_runner_critic_obs(raw_obs=current_obs_raw)
                update_rms_pair(current_obs_raw, current_critic_raw)
                current_obs = torch.as_tensor(obs_rms.normalize(current_obs_raw), dtype=torch.float32, device=dev)
                current_critic_obs = torch.as_tensor(critic_obs_rms.normalize(current_critic_raw), dtype=torch.float32, device=dev)
                if verbose:
                    if terrain_mode == "stairs":
                        print(f"[Curriculum] Advanced to Stair Stage {current_stage}: {STAIR_STAGES[current_stage].description}")
                    else:
                        print(f"[Curriculum] Advanced to Stage {current_stage}: {STAGES[current_stage].description}")
            elif stage3_subcurriculum and terrain_mode == "curriculum" and current_stage == 3:
                next_height = next_stage3_subcurriculum_height(
                    stage3_stair_height, metrics.get("stage3_cohorts", {}),
                )
                if next_height != stage3_stair_height:
                    stage3_stair_height = next_height
                    hold_count = 0
                    runner.set_stage(current_stage, stair_step_h=stage3_stair_height)
                    current_obs_raw = reset_training_envs()
                    current_critic_raw = get_runner_critic_obs(raw_obs=current_obs_raw)
                    update_rms_pair(current_obs_raw, current_critic_raw)
                    current_obs = torch.as_tensor(obs_rms.normalize(current_obs_raw), dtype=torch.float32, device=dev)
                    current_critic_obs = torch.as_tensor(critic_obs_rms.normalize(current_critic_raw), dtype=torch.float32, device=dev)
                    refresh_stage3_cohorts()
                    if verbose:
                        print(f"[Stage3] Advanced stair height to {stage3_stair_height * 1000:.0f}mm; reset all starts.")
                metrics["stage3_stair_height"] = stage3_stair_height

            # Evaluate stationary standing curriculum progression
            if stand_first and getattr(runner, "stand_still", False):
                if mean_ep_len >= 350.0 or iteration >= 25:
                    runner.set_stand_still(False)
                    if verbose:
                        print(
                            f"[Curriculum] Bipedal standing stability achieved (mean_ep_len={mean_ep_len:.1f}). "
                            "Unlocking walking velocity commands!"
                        )

            metrics["stage"] = current_stage
            metrics["hold_count"] = hold_count
            print_interval = max(1, min(log_interval, max_iterations))
            if verbose and (iteration % print_interval == 0 or iteration == start_iteration or iteration == total_target_iters):
                det_suffix = (f" | DetDistX: {metrics['det_distance_x']:.2f}m | DetRew: {metrics['det_reward']:+.3f}"
                              if metrics["det_distance_x"] is not None and metrics["det_reward"] is not None else "")
                if metrics.get("det_success_rate") is not None:
                    det_suffix += f" | DetSucc: {metrics['det_success_rate'] * 100:.0f}%"
                print(f"[Iteration {iteration:04d}/{total_target_iters}] Stage: {current_stage} ({hold_count}/{hold_iters}) | "
                      f"EpLen: {mean_ep_len:.1f} | DistX: {mean_dist_x:.2f}m | Clr: {mean_swing_clr * 1000.0:.1f}mm | Heel: {mean_heel_rate * 100:.0f}% | "
                      f"Reward: {metrics['mean_reward']:+.3f} | KL: {metrics['approx_kl']:.4f}"
                      f"{det_suffix} | Succ: {cohort_success_rate * 100:.0f}% | Fail(z/t/y/e/c): "
                      f"{terminal_reason_counts.get('z', 0)}/{terminal_reason_counts.get('tilt', 0)}/"
                      f"{terminal_reason_counts.get('yaw', 0)}/{terminal_reason_counts.get('edge', 0)}/"
                      f"{terminal_reason_counts.get('corridor', 0)} | Miss: {terminal_reason_counts.get('miss', 0)}"
                      f" | Stall: {terminal_reason_counts.get('stall', 0)}", flush=True)
                if "stage3_cohorts" in metrics:
                    cohorts = metrics["stage3_cohorts"]
                    cohort_stats = metrics.get("stage3_cohort_stats", {})
                    print("[Stage3 starts] " + " | ".join(
                        f"{name}: n={record['episodes']} goal={record['success_rate'] * 100:.0f}% "
                        f"endX={record['terminal_x']:.2f}m tilt={record['tilt_rate'] * 100:.0f}%"
                        + (f" stall={cohort_stats[name]['stall_rate'] * 100:.0f}%"
                           if record["episodes"] and name in cohort_stats else "")
                        for name, record in cohorts.items()), flush=True)

            # Periodic checkpoint saving (latest model)
            if not dry_run and save_interval > 0 and (iteration % save_interval == 0):
                ckpt = checkpoint_payload(iteration, current_stage, best_record)
                _atomic_torch_save(ckpt, save_path)
                _atomic_torch_save(ckpt, latest_save_path)
                if verbose:
                    print(f"[PPO] Periodic checkpoint saved: {save_path.name} & {latest_save_path.name} (iter {iteration})")
            if not dry_run and snapshot_interval > 0 and (iteration % snapshot_interval == 0):
                snapshot_path = save_path.parent / f"{ckpt_prefix}_iter{iteration:04d}.pt"
                _atomic_torch_save(checkpoint_payload(iteration, current_stage, best_record), snapshot_path)
                if verbose:
                    print(f"[PPO] Snapshot checkpoint saved: {snapshot_path.name} (iter {iteration})")

        # ------------------------------------------------------------------
        # Phase 4: Save Model Checkpoint
        # ------------------------------------------------------------------
        elapsed_total = time.perf_counter() - start_time
        checkpoint = checkpoint_payload(total_target_iters, current_stage, best_record)
        _atomic_torch_save(checkpoint, save_path)
        _atomic_torch_save(checkpoint, latest_save_path)
        if verbose:
            print(f"[PPO] Checkpoint saved successfully: {save_path} ({total_timesteps} steps in {elapsed_total:.2f}s)")

    finally:
        runner.close()
        if eval_runner is not None:
            eval_runner.close()

    return {
        "success": True,
        "iterations": total_target_iters,
        "total_timesteps": total_timesteps,
        "checkpoint_path": str(save_path),
        "latest_checkpoint_path": str(latest_save_path),
        "best_checkpoint_path": str(best_save_path) if best_record is not None else None,
        "metrics": metrics,
        "stage": current_stage,
        "best_stage": best_stage,
    }


def main():
    parser = argparse.ArgumentParser(description="CyberDuck V2 PPO Training Pipeline")
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to MuJoCo MJCF model")
    parser.add_argument("--save-path", type=str, default=None, help="Path to save PyTorch checkpoint")
    parser.add_argument(
        "--best-save-path",
        type=str,
        default=None,
        help="Path to save best PyTorch checkpoint (default: cyberduck_v2_best.pt in same directory as save-path)",
    )
    parser.add_argument("--num-envs", type=int, default=64, help="Number of parallel MuJoCo environments (default: 64)")
    parser.add_argument("--rollout-steps", type=int, default=128, help="Rollout steps per iteration (default: 128)")
    parser.add_argument("--max-iterations", "--iters", type=int, default=None, help="Maximum PPO training iterations (default: 100, or 1 in dry-run)")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Adam optimizer learning rate (default: 3e-4)")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor (default: 0.99)")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda parameter (default: 0.95)")
    parser.add_argument("--clip-epsilon", type=float, default=0.2, help="PPO clipping epsilon (default: 0.2)")
    parser.add_argument("--entropy-coef", type=float, default=0.002, help="Entropy loss weight (default: 0.002)")
    parser.add_argument("--value-loss-coef", type=float, default=0.5, help="Value loss weight (default: 0.5)")
    parser.add_argument("--dry-run", action="store_true", help="Run quick lightweight iterations for CI/CD testing")
    parser.add_argument("--device", type=str, default=None, help="Device to run on ('cpu', 'cuda')")
    parser.add_argument("--start-stage", type=int, default=0, help="Initial terrain curriculum stage (0 to 3)")
    parser.add_argument("--hold-iters", type=int, default=6, help="Number of consecutive iterations required to advance stage (default: 6)")
    parser.add_argument("--resume", action="store_true", help="Resume training from existing save-path checkpoint")
    parser.add_argument("--min-resume-std", type=float, default=None, help="Floor policy std when resuming a checkpoint")
    parser.add_argument("--reset-optimizer-on-resume", action="store_true", help="Discard Adam state when resuming")
    parser.add_argument("--load-checkpoint", type=str, default=None, help="Path to checkpoint file to resume from")
    parser.add_argument("--terrain", type=str, choices=["curriculum", "flat", "stairs", "hurdles"], default="curriculum", help="Terrain mode: 'curriculum' (4 dedicated maps), 'flat', 'stairs', or 'hurdles' (default: curriculum)")
    parser.add_argument("--log-interval", type=int, default=50, help="Print training logs every N iterations (default: 50)")
    parser.add_argument("--save-interval", type=int, default=250, help="Save periodic checkpoint every N iterations (default: 250)")
    parser.add_argument("--snapshot-interval", type=int, default=0, help="Save numbered snapshots every N iterations (0 disables, default: 0)")
    parser.add_argument("--stand-first", action="store_true", help="Start training with zero velocity commands (stand still curriculum) until stable")
    parser.add_argument("--friction-min", type=float, default=1.1, help="Minimum floor friction for domain randomization (default: 1.1)")
    parser.add_argument("--friction-max", type=float, default=1.6, help="Maximum floor friction for domain randomization (default: 1.6)")
    parser.add_argument("--target-kl", type=float, default=0.015, help="Target KL divergence for adaptive LR and epoch early-stop (<=0 to disable, default: 0.015)")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="Minimum learning rate for adaptive KL schedule (default: 1e-5)")
    parser.add_argument("--max-lr", type=float, default=1e-3, help="Maximum learning rate for adaptive KL schedule (default: 1e-3)")
    parser.add_argument("--entropy-coef-end", type=float, default=None, help="Target entropy coefficient at final iteration (default: None, falls back to min(entropy_coef, 0.0005))")
    parser.add_argument("--max-log-std", type=float, default=-1.05, help="Maximum log standard deviation for action policy (default: -1.05)")
    parser.add_argument("--randomize-pillars", action="store_true", help="Enable randomizing slalom pillar selection and jitter per episode/iteration")
    parser.add_argument("--pillar-density", type=float, default=1.0, help="Fraction of slalom pillars kept active (default: 1.0)")
    parser.add_argument("--pillar-jitter", type=float, default=0.06, help="Maximum XY jitter applied to active slalom pillars in meters (default: 0.06)")
    parser.add_argument("--pillar-refresh-interval", type=int, default=20, help="Refresh pillar layouts every N training iterations (default: 20)")
    parser.add_argument(
        "--squash-actions",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicit tanh action transform declaration/override for legacy transfer",
    )
    parser.add_argument("--symmetry-coef", type=float, default=0.5, help="Sagittal symmetry regularization weight (default: 0.5)")
    parser.add_argument("--max-action-delay", type=int, default=0, help="Max randomized action latency in control steps (default: 0)")
    parser.add_argument("--zero-cmd-prob", type=float, default=0.0, help="Fraction of episodes sampled with exact zero [0,0,0] command (default: 0.0)")
    parser.add_argument("--turn-in-place-prob", type=float, default=0.0, help="Fraction of episodes sampled with pure turn-in-place command (default: 0.0)")
    parser.add_argument("--curriculum-smoothness", action="store_true", help="Gradually ramp action_rate_penalty from -0.02 to -0.10 during training")
    parser.add_argument("--enable-limp-fall", action="store_true", help="Enable predictive pre-impact servo torque drop on unrecoverable falls")
    parser.add_argument("--limp-kp-scale", type=float, default=0.25, help="Servo Kp multiplier while limp-fall is active (default: 0.25)")
    parser.add_argument("--enable-head-ema-penalty", action="store_true", help="Penalize sustained DC bias of head pitch/yaw tracking error")
    parser.add_argument("--action-over-limit-threshold", type=float, default=None, help="Regularize normalized action magnitude above threshold (e.g. 0.95)")
    parser.add_argument("--enable-battery-sag", action="store_true", help="Simulate 2S LiPo internal voltage sag torque throttling")
    parser.add_argument("--encoder-bias-rad", type=float, default=0.0, help="Actor-only per-joint encoder zero offset std in radians (default: 0.0)")
    parser.add_argument("--imu-mount-max-rad", type=float, default=0.0, help="Actor-only randomized IMU mounting tilt bound in radians (default: 0.0)")
    parser.add_argument("--delay-joint-vel-obs", action="store_true", help="Apply 1-step Actor-only delay on joint velocity observations")
    parser.add_argument(
        "--stage3-mixed-spawn", action=argparse.BooleanOptionalAction, default=True,
        help="Mix full-course, approach, first-riser transfer, and supported-tread Stage 3 starts",
    )
    parser.add_argument("--stage3-flat-retention-prob", type=float, default=0.0,
                        help="Fraction of Stage 3 episodes retaining flat standing and walking (default: 0.0)")
    parser.add_argument(
        "--stage3-subcurriculum", action=argparse.BooleanOptionalAction, default=None,
        help="Train Stage 3 stairs at 4/6/8/10mm, gated by completed start cohorts (default: inherit on resume, otherwise disabled)",
    )

    args = parser.parse_args()
    if not 0.0 <= args.stage3_flat_retention_prob <= 1.0:
        parser.error("--stage3-flat-retention-prob must be in [0.0, 1.0]")

    max_iters = args.max_iterations
    if max_iters is None:
        max_iters = 1 if args.dry_run else 100

    train_ppo(
        model_path=args.model_path,
        save_path=args.save_path,
        best_save_path=args.best_save_path,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        max_iterations=max_iters,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        entropy_coef=args.entropy_coef,
        value_loss_coef=args.value_loss_coef,
        dry_run=args.dry_run,
        device=args.device,
        verbose=True,
        start_stage=args.start_stage,
        hold_iters=args.hold_iters,
        resume=args.resume,
        load_checkpoint=args.load_checkpoint,
        terrain_mode=args.terrain,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        snapshot_interval=args.snapshot_interval,
        stand_first=args.stand_first,
        friction_min=args.friction_min,
        friction_max=args.friction_max,
        target_kl=args.target_kl,
        min_lr=args.min_lr,
        max_lr=args.max_lr,
        entropy_coef_end=args.entropy_coef_end,
        max_log_std=args.max_log_std,
        randomize_pillars=args.randomize_pillars,
        pillar_density=args.pillar_density,
        pillar_jitter=args.pillar_jitter,
        pillar_refresh_interval=args.pillar_refresh_interval,
        squash_actions=args.squash_actions,
        symmetry_coef=args.symmetry_coef,
        max_action_delay=args.max_action_delay,
        zero_cmd_prob=args.zero_cmd_prob,
        turn_in_place_prob=args.turn_in_place_prob,
        curriculum_smoothness=args.curriculum_smoothness,
        enable_limp_fall=args.enable_limp_fall,
        limp_kp_scale=args.limp_kp_scale,
        enable_head_ema_penalty=args.enable_head_ema_penalty,
        action_over_limit_threshold=args.action_over_limit_threshold,
        enable_battery_sag=args.enable_battery_sag,
        encoder_bias_rad=args.encoder_bias_rad,
        imu_mount_max_rad=args.imu_mount_max_rad,
        delay_joint_vel_obs=args.delay_joint_vel_obs,
        stage3_mixed_spawn=args.stage3_mixed_spawn,
        stage3_flat_retention_prob=args.stage3_flat_retention_prob,
        stage3_subcurriculum=args.stage3_subcurriculum,
        min_resume_std=args.min_resume_std,
        reset_optimizer_on_resume=args.reset_optimizer_on_resume,
    )


if __name__ == "__main__":
    main()
