"""Keep the SONIC interface, use T1 geometry, DOFs, neutral pose and actuator data."""

from pathlib import Path
import json, os
from gear_sonic.envs.manager_env.modular_tracking_env_cfg import ModularTrackingEnvCfg
from gear_sonic.envs.manager_env.robots import g1
from isaaclab.actuators import ImplicitActuatorCfg

A = Path(__file__).resolve().parents[1] / "assets/t1"


class T1EnvCfg(ModularTrackingEnvCfg):
    def __init__(self, **kw):
        super().__init__(**kw)
        robot = self.scene.robot
        robot.spawn.asset_path = str(A / "urdf/sonic.urdf")
        cache = (
            A
            / "usd"
            / os.getenv("T1_CACHE_GROUP", "train")
            / ("rank" + os.environ.get("LOCAL_RANK", "0"))
        )
        cache.mkdir(parents=True, exist_ok=True)
        robot.spawn.usd_dir = str(cache)
        robot.spawn.merge_fixed_joints = True
        rows = json.load(open(A / "motor_config_manifest.json"))["joints"]
        joints = {r["g1_joint"]: r for r in rows}
        il = json.load(open(A / "mapping.json"))["isaac_order"]
        assert [list(joints)[i] for i in g1.G1_MUJOCO_TO_ISAACLAB_DOF] == il
        robot.init_state.pos = (0.0, 0.0, 0.85)
        robot.init_state.joint_pos = {n: r["default_pos"] for n, r in joints.items()}
        robot.actuators = {
            n: ImplicitActuatorCfg(
                joint_names_expr=[n],
                effort_limit_sim=r["effort_limit_sim"],
                velocity_limit_sim=r["velocity_limit_sim"],
                stiffness=r["stiffness"],
                damping=r["damping"],
                armature=r["armature"],
            )
            for n, r in joints.items()
        }
        self.actions.joint_pos.scale = {n: r["action_scale"] for n, r in joints.items()}
        print("T1_ASSET", robot.spawn.asset_path, flush=True)
