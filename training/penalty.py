"""Reference-conditioned jitter cost at the 50 Hz policy tick. No actor inputs added."""

import math, torch


def region(n):
    if "waist" in n:
        return "waist"
    if "ankle" in n:
        return "ankle"
    if "hip" in n or "knee" in n:
        return "leg"
    if "wrist" in n:
        return "wrist"
    return "arm"


def joint_weights(names, weights, q):
    tags = [region(n) for n in names]
    assert [tags.count(k) for k in ["waist", "leg", "ankle", "arm", "wrist"]] == [
        3,
        8,
        4,
        8,
        6,
    ]
    per = [weights[k] / tags.count(k) for k in tags]
    return q.new_tensor(per)[None, :] / sum(weights.values())


def cost(x, h, w):
    # Two time scales suppress alternating samples as well as slower oscillation.
    # A reference curvature envelope allows rapid changes without requiring exact phase.
    dx = (x[0] - 2 * x[1] + x[2]).abs()
    dh = torch.maximum((h[0] - 2 * h[1] + h[2]).abs(), (h[1] - 2 * h[2] + h[3]).abs())
    dx2 = (x[0] - 2 * x[2] + x[4]).abs()
    dh2 = (h[0] - 2 * h[2] + h[4]).abs()
    a = torch.relu(dx - 1.2 * dh - math.radians(0.075)) / math.radians(0.65)
    b = torch.relu(dx2 - 1.2 * dh2 - math.radians(0.16)) / math.radians(1.25)
    return (
        (0.65 * a.square() / (1 + a.square()) + 0.35 * b.square() / (1 + b.square()))
        * w
    ).sum(1)


class History:
    def __init__(self, q, r, names, weights):
        self.w = joint_weights(names, weights, q)
        self.x = [q.clone() for _ in range(4)]
        self.h = [r.clone() for _ in range(4)]
        self.age = torch.zeros(len(q), device=q.device, dtype=torch.long)
        self.ids = torch.full_like(self.age, -1)
        self.at = torch.full_like(self.age, -1)

    def update(self, q, r, ids, at, ep):
        stable = (ep > 1) & (ids == self.ids) & ((at - self.at) == 1)
        self.age = torch.where(stable, self.age + 1, 0)
        self.ids.copy_(ids)
        self.at.copy_(at)
        value = cost([q] + self.x, [r] + self.h, self.w)
        self.x = [q.detach().clone()] + self.x[:3]
        self.h = [r.detach().clone()] + self.h[:3]
        return torch.where(self.age >= 4, value, 0.0)


def jitter_cost(env, weights):
    c = env.command_manager.get_term("motion")
    q, r = c.robot_joint_pos, c.joint_pos
    if not hasattr(env, "_sonic_smooth_history"):
        env._sonic_smooth_history = History(q, r, c.robot.joint_names, weights)
    return env._sonic_smooth_history.update(
        q,
        r,
        c.motion_ids,
        c.motion_start_time_steps + c.time_steps,
        env.episode_length_buf,
    )


def joint_fidelity(env):
    c = env.command_manager.get_term("motion")
    return torch.exp(-((c.robot_joint_pos - c.joint_pos) / 0.26).square()).mean(dim=1)
