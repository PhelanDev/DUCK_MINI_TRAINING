"""Isaac Lab GPU PPO trainer, asset verifier, and RSL-RL bridge CLI for CyberDuck V2."""

import argparse
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import torch
import torch.optim as optim

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from robot.robot_spec import (  # noqa: E402
    CHECKPOINT_PREFIX, EXPECTED_JOINTS, ISAAC_URDF_PATH, JOINT_ORDER, REPO_ROOT, TOTAL_MASS_KG,
)
from sim.env.symmetry import compute_actor_symmetry_loss  # noqa: E402
from sim.isaac import (  # noqa: E402
    ISAAC_CONTRACT, ISAACLAB_AVAILABLE, build_robot_asset_spec,
    convert_rsl_rl_checkpoint, pack_v2_checkpoint_from_isaac,
)
from tools.train.train_ppo import (  # noqa: E402
    ActorCritic, RunningMeanStd, _atomic_torch_save, apply_timeout_bootstrap, compute_gae,
)

DEFAULT_ISAAC_SAVE_PATH = REPO_ROOT / "models" / "checkpoints" / f"{CHECKPOINT_PREFIX}_isaac_ppo.pt"


def verify_isaac_asset() -> int:
    """Validate floating-root URDF structure, inertial mass, and contract without isaaclab."""
    if not ISAAC_URDF_PATH.is_file():
        raise FileNotFoundError(f"Missing {ISAAC_URDF_PATH}; run tools/robot/export_v2_urdf.py --isaac")
    root = ET.parse(ISAAC_URDF_PATH).getroot()
    if root.find("link[@name='world']") is not None or root.findall("joint[@type='floating']"):
        raise ValueError("Isaac URDF must not contain dummy world link or floating joint")
    links = root.findall("link")
    if len(links) != 11 or links[0].get("name") != "trunk_base":
        raise ValueError(f"Expected 11 links rooted at trunk_base, found {len(links)}")
    revolutes = root.findall("joint[@type='revolute']")
    if [j.get("name") for j in revolutes] != list(JOINT_ORDER):
        raise ValueError("Isaac URDF joint order disagrees with robot_spec.JOINT_ORDER")
    for j in revolutes:
        spec, lim = EXPECTED_JOINTS[j.get("name")], j.find("limit")
        if float(lim.get("lower")) != spec["lower"] or float(lim.get("upper")) != spec["upper"]:
            raise ValueError(f"Joint limits mismatch on {j.get('name')}")
    if len(root.findall("joint[@type='fixed']")) != 2:
        raise ValueError("Expected 2 fixed foot joints")
    total_mass = sum(float(l.find("inertial/mass").get("value")) for l in links)
    if abs(total_mass - TOTAL_MASS_KG) > 1e-6:
        raise ValueError(f"Total mass {total_mass:.6f} kg != {TOTAL_MASS_KG:.6f} kg")
    asset_spec = build_robot_asset_spec()
    print(
        f"PASS: Isaac URDF {ISAAC_URDF_PATH.name} verified | root=trunk_base | links={len(links)} | "
        f"joints={len(revolutes)} | mass={total_mass:.3f}kg | obs={ISAAC_CONTRACT.obs_dim}D/{ISAAC_CONTRACT.critic_obs_dim}D | "
        f"fix_base={asset_spec['fix_base']} | merge_fixed_joints={asset_spec['merge_fixed_joints']}"
    )
    return 0


def run_isaac_ppo_training(args: argparse.Namespace) -> int:
    if not ISAACLAB_AVAILABLE:
        print(
            "[ERROR] Isaac Lab (`isaaclab`) is not installed in this Python environment. "
            "See docs/isaac_v2_migration.md for setup instructions.",
            file=sys.stderr,
        )
        return 1
    from isaaclab.app import AppLauncher
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app
    try:
        from sim.isaac.direct_env import CyberDuckV2Env, CyberDuckV2EnvCfg
        cfg = CyberDuckV2EnvCfg()
        cfg.scene.num_envs, cfg.max_action_delay_steps, cfg.seed = int(args.num_envs), int(args.max_action_delay), int(args.seed)
        env = CyberDuckV2Env(cfg=cfg)
        dev = env.device
        obs_rms = RunningMeanStd(shape=(ISAAC_CONTRACT.obs_dim,), min_std=0.10)
        critic_rms = RunningMeanStd(shape=(ISAAC_CONTRACT.critic_obs_dim,), min_std=0.10)
        model = ActorCritic(ISAAC_CONTRACT.obs_dim, ISAAC_CONTRACT.action_dim, critic_obs_dim=ISAAC_CONTRACT.critic_obs_dim, squash_actions=True).to(dev)
        optimizer = optim.Adam(model.parameters(), lr=float(args.learning_rate))
        obs_dict, _ = env.reset()
        steps, n_envs = int(args.rollout_steps), int(args.num_envs)
        obs_buf = torch.zeros((steps, n_envs, ISAAC_CONTRACT.obs_dim), device=dev)
        crit_buf = torch.zeros((steps, n_envs, ISAAC_CONTRACT.critic_obs_dim), device=dev)
        act_buf = torch.zeros((steps, n_envs, ISAAC_CONTRACT.action_dim), device=dev)
        lat_buf = torch.zeros_like(act_buf)
        logp_buf, rew_buf, done_buf, val_buf = (torch.zeros((steps, n_envs), device=dev) for _ in range(4))
        total_steps, t0 = 0, time.perf_counter()
        for it in range(1, int(args.max_iterations) + 1):
            for t in range(steps):
                raw_o, raw_c = obs_dict["policy"], obs_dict["critic"]
                obs_rms.update(raw_o)
                critic_rms.update(raw_c)
                norm_o, norm_c = obs_rms.normalize(raw_o), critic_rms.normalize(raw_c)
                with torch.no_grad():
                    act, logp, _, val, lat = model.get_action_and_value(norm_o, critic_obs=norm_c, return_pre_tanh=True)
                obs_buf[t], crit_buf[t], act_buf[t], lat_buf[t] = norm_o, norm_c, act, lat
                logp_buf[t], val_buf[t] = logp, val.squeeze(-1)
                obs_dict, rew, term, trunc, extras = env.step(act)
                time_outs = trunc & (~term)
                if time_outs.any():
                    term_c = extras.get("terminal_critic_obs", obs_dict["critic"])
                    with torch.no_grad():
                        rew = apply_timeout_bootstrap(rew, time_outs, model.forward_critic(critic_rms.normalize(term_c[time_outs])), gamma=0.99)
                rew_buf[t], done_buf[t] = rew, (term | trunc).float()
                total_steps += n_envs
            with torch.no_grad():
                next_val = model.forward_critic(critic_rms.normalize(obs_dict["critic"])).squeeze(-1)
            adv, ret = compute_gae(rew_buf, done_buf, val_buf, next_val)
            b_obs, b_crit = obs_buf.reshape(-1, ISAAC_CONTRACT.obs_dim), crit_buf.reshape(-1, ISAAC_CONTRACT.critic_obs_dim)
            b_act, b_lat = act_buf.reshape(-1, ISAAC_CONTRACT.action_dim), lat_buf.reshape(-1, ISAAC_CONTRACT.action_dim)
            b_logp, b_adv, b_ret = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            mb = max(1, (steps * n_envs) // 4)
            for _ in range(4):
                perm = torch.randperm(steps * n_envs, device=dev)
                for s in range(0, steps * n_envs, mb):
                    idx = perm[s : s + mb]
                    _, new_lp, ent, new_v = model.get_action_and_value(b_obs[idx], action=b_act[idx], critic_obs=b_crit[idx], pre_tanh_action=b_lat[idx])
                    ratio = torch.exp(new_lp - b_logp[idx])
                    pg_loss = torch.max(-b_adv[idx] * ratio, -b_adv[idx] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_loss = 0.5 * ((new_v.squeeze(-1) - b_ret[idx]) ** 2).mean()
                    loss = pg_loss + 0.5 * v_loss - 0.002 * ent.mean() + compute_actor_symmetry_loss(model.forward_actor, b_obs[idx]) * float(args.symmetry_coef)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            if it % 25 == 0 or it == int(args.max_iterations):
                print(f"[IsaacPPO {it:04d}/{args.max_iterations}] Reward={rew_buf.mean().item():+.3f} | Steps={total_steps} | {total_steps / max(time.perf_counter() - t0, 1e-6):.0f} FPS")
        ckpt = pack_v2_checkpoint_from_isaac(
            model.actor.state_dict(), critic_state_dict=model.critic.state_dict(), model_state_dict=model.state_dict(),
            obs_rms=obs_rms, critic_obs_rms=critic_rms, squash_actions=True, iterations=int(args.max_iterations),
            total_timesteps=total_steps, learning_rate=float(args.learning_rate), backend="isaac_lab",
        )
        _atomic_torch_save(ckpt, Path(args.save_path))
        print(f"Saved Isaac V2 checkpoint: {args.save_path}")
        env.close()
    finally:
        simulation_app.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CyberDuck V2 Isaac Lab Training & Asset CLI")
    parser.add_argument("--verify-asset", action="store_true", help="Verify Isaac URDF & contract without Isaac Lab")
    parser.add_argument("--convert-rsl-rl", type=str, default=None, help="Convert RSL-RL checkpoint to V2 schema")
    parser.add_argument("--save-path", type=str, default=str(DEFAULT_ISAAC_SAVE_PATH))
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim headless")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--max-iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--symmetry-coef", type=float, default=0.5)
    parser.add_argument("--max-action-delay", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.verify_asset:
        return verify_isaac_asset()
    if args.convert_rsl_rl is not None:
        convert_rsl_rl_checkpoint(args.convert_rsl_rl, output_path=args.save_path)
        print(f"Converted RSL-RL checkpoint -> {args.save_path}")
        return 0
    return run_isaac_ppo_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
