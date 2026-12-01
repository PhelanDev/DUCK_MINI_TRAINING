"""Isaac Lab ArticulationCfg and URDF spawner factory for CyberDuck V2."""

from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, Optional

from robot.robot_spec import BASE_HEIGHT_M, ISAAC_URDF_PATH, JOINT_ORDER
from sim.env.env_config import DEFAULT_NOMINAL_JOINT_POS
from sim.isaac.contract import ISAAC_CONTRACT


def build_robot_asset_spec(
    urdf_path: Path = ISAAC_URDF_PATH,
    usd_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return canonical Isaac Lab import and actuator configuration dictionary."""
    resolved_urdf = Path(urdf_path)
    resolved_usd_dir = Path(usd_dir) if usd_dir is not None else (ISAAC_URDF_PATH.parent / "usd")
    return {
        "asset_path": str(resolved_urdf),
        "usd_dir": str(resolved_usd_dir),
        "usd_file_name": "cyberduck_v2.usd",
        "fix_base": False,
        "merge_fixed_joints": False,
        "activate_contact_sensors": True,
        "self_collision": False,
        "urdf_joint_drive": {"stiffness": 0.0, "damping": 0.0},
        "init_pos": (0.0, 0.0, float(BASE_HEIGHT_M)),
        "init_joint_pos": dict(DEFAULT_NOMINAL_JOINT_POS),
        "actuator": {
            "joint_names_expr": list(JOINT_ORDER),
            "stiffness": 0.0,
            "damping": ISAAC_CONTRACT.joint_damping,
            "armature": ISAAC_CONTRACT.armature,
            "friction": ISAAC_CONTRACT.joint_friction,
            "effort_limit": ISAAC_CONTRACT.torque_limit,
            "velocity_limit": ISAAC_CONTRACT.max_velocity,
        },
    }


def make_cyberduck_v2_articulation_cfg(
    urdf_path: Path = ISAAC_URDF_PATH,
    usd_dir: Optional[Path] = None,
):
    """Build an Isaac Lab ArticulationCfg from the floating-root CyberDuck V2 URDF."""
    resolved_urdf = Path(urdf_path)
    if not resolved_urdf.is_file():
        raise FileNotFoundError(
            f"Isaac URDF asset not found at {resolved_urdf}; run tools/robot/export_v2_urdf.py --isaac"
        )
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
    except ImportError as exc:
        raise ImportError(
            "Isaac Lab (`isaaclab`) is not installed in this environment. "
            "See docs/isaac_v2_migration.md for setup instructions."
        ) from exc

    spec = build_robot_asset_spec(urdf_path=resolved_urdf, usd_dir=usd_dir)
    act_spec = spec["actuator"]
    field_names = {f.name for f in fields(ImplicitActuatorCfg)}
    actuator_kwargs: Dict[str, Any] = {
        "joint_names_expr": act_spec["joint_names_expr"],
        "stiffness": act_spec["stiffness"],
        "damping": act_spec["damping"],
        "armature": act_spec["armature"],
        "friction": act_spec["friction"],
    }
    if "joint_effort_limit" in field_names:
        actuator_kwargs["joint_effort_limit"] = act_spec["effort_limit"]
        actuator_kwargs["joint_velocity_limit"] = act_spec["velocity_limit"]
    else:
        actuator_kwargs["effort_limit_sim"] = act_spec["effort_limit"]
        actuator_kwargs["velocity_limit_sim"] = act_spec["velocity_limit"]

    return ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=spec["asset_path"],
            usd_dir=spec["usd_dir"],
            usd_file_name=spec["usd_file_name"],
            fix_base=spec["fix_base"],
            merge_fixed_joints=spec["merge_fixed_joints"],
            activate_contact_sensors=spec["activate_contact_sensors"],
            self_collision=spec["self_collision"],
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=spec["urdf_joint_drive"]["stiffness"],
                    damping=spec["urdf_joint_drive"]["damping"],
                ),
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=spec["init_pos"],
            joint_pos=spec["init_joint_pos"],
        ),
        actuators={"mg996r_servos": ImplicitActuatorCfg(**actuator_kwargs)},
    )
