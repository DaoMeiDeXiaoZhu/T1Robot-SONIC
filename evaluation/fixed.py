from training.smooth import SmoothT1


class Fixed(SmoothT1):
    def __init__(self, **kw):
        super().__init__(**kw)
        for name in [
            "physics_material",
            "add_joint_default_pos",
            "base_com",
            "randomize_rigid_body_mass",
        ]:
            setattr(self.events, name, None)
        for key in ["policy", "tokenizer", "privileged"]:
            term = getattr(self.observations, key, None)
            if hasattr(term, "enable_corruption"):
                term.enable_corruption = False
        print(
            "FIXED: evaluation without material, default joint, CoM or mass randomization",
            flush=True,
        )
