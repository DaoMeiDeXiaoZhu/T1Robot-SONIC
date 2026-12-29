import json, os
from pathlib import Path
from isaaclab.managers import RewardTermCfg
from training.t1 import T1EnvCfg
from training.penalty import jitter_cost, joint_fidelity


class SmoothT1(T1EnvCfg):
    def __init__(self, **kw):
        super().__init__(**kw)
        # Evaluation always loads the existing T1 environment. This isolated subclass
        # only changes scalar reward terms during PPO rollouts.
        if os.environ.get("T1_COST") is None:
            return
        params = json.loads(Path(os.environ["T1_COST"]).read_text())
        self.rewards.jitter_excess = RewardTermCfg(
            func=jitter_cost,
            weight=-float(params["strength"]),
            params={"weights": params["weights"]},
        )
        self.rewards.joint_fidelity = RewardTermCfg(
            func=joint_fidelity, weight=float(params["track"])
        )
        print("LIVE_SMOOTH_COST", params, flush=True)
