"""PyRoki solve using explicit robot link roles, plus MotionLib conversion."""

from pathlib import Path
import json, os, sys, tempfile
import numpy as np
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def setup(config):
    sys.path.insert(0, os.environ["T1_PROTO"])
    from . import solver as m
    import jax.numpy as jnp, pyroki as pk, yourdfpy

    ur = (ROOT / config["urdf"]).resolve()
    u = yourdfpy.URDF.load(ur, load_meshes=False)
    robot = pk.Robot.from_urdf(u)
    active = list(robot.joints.actuated_names)
    if config["profile"] == "t1":
        rows = {
            v["t1_joint"]: v
            for v in json.loads(
                (ROOT / "assets/t1/motor_config_manifest.json").read_text()
            )["joints"]
        }
        assert set(active) == rows.keys()
        robot = pk.Robot.from_urdf(
            u, default_joint_cfg=[rows[n]["default_pos"] for n in active]
        )
        np.testing.assert_allclose(
            robot.joints.lower_limits,
            [rows[n]["limit_lower"] for n in active],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            robot.joints.upper_limits,
            [rows[n]["limit_upper"] for n in active],
            atol=1e-6,
        )
        names = list(rows)
    else:
        names = config.get("joint_order", active)
        assert len(names) == len(set(names)) and set(names) == set(active)
        if config.get("rest"):
            robot = pk.Robot.from_urdf(
                u, default_joint_cfg=[config["rest"][n] for n in active]
            )
    xml = ET.parse(ur)
    joints = [xml.find(f'.//joint[@name="{n}"]') for n in names]
    if not all(j is not None and j.get("type") == "revolute" for j in joints):
        raise ValueError("Expected bounded revolute joints")
    axes = np.array([np.fromstring(j.find("axis").get("xyz"), sep=" ") for j in joints])
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1, atol=1e-5)
    order = [active.index(n) for n in names]
    low = np.array(robot.joints.lower_limits)[order]
    high = np.array(robot.joints.upper_limits)[order]
    m.T1MINI_LINK_NAMES = list(robot.links.names)
    m.TORSO = config["torso"]
    m.SCALE, m.UPPER = float(config["scale_xy"]), float(config["scale_upper_z"])
    m.JOINTS_TO_MOVE_LESS["soma"] = config["regularize"]
    assert m.TORSO in m.T1MINI_LINK_NAMES and set(config["regularize"]) <= set(active)
    human = list(json.loads((ROOT / "configs/robots/t1.json").read_text())["links"])
    ids = jnp.array(
        [m.T1MINI_LINK_NAMES.index(config["links"][role]) for role in human]
    )
    assert len(set(ids.tolist())) == 15
    m.human_retarget_names = human
    m.t1mini_joint_retarget_indices = ids
    mask = jnp.zeros((15, 15))
    for a, b, w in m.direct_pairs:
        i, j = human.index(a), human.index(b)
        mask = mask.at[i, j].set(w).at[j, i].set(w)
    pairs = list(zip(*np.nonzero(np.array(mask))))
    m.edges = tuple(
        jnp.asarray(p) for p in (*zip(*pairs), [pairs.index((j, i)) for i, j in pairs])
    )
    weights = m.RetargetingWeights(
        local_alignment=1.0,
        global_alignment=4.0,
        root_smoothness=1.0,
        joint_smoothness=4.0,
        self_collision=0.0,
        joint_rest_penalty=1.0,
        joint_vel_limit=50.0,
        foot_contact=30.0,
        foot_tilt=1.0,
    )

    def solve(z):
        n = len(z["positions"])
        size = max(256, 2 ** (n - 1).bit_length())
        with tempfile.NamedTemporaryFile(suffix=".npy") as f:
            np.save(f, z)
            f.flush()
            pos, ori, lc, rc, count, fps = m.load_motion_data(
                f.name, "soma", 1, size, 30.0
            )
        assert n == count and abs(float(fps) - 30) < 0.01
        rt, qs = m.solve_retargeting(
            robot, None, pos, ori, lc, rc, ids, mask, weights, 1, fps, "soma"
        )
        q = np.array(qs[:n])[:, order]
        pose = np.array(rt.wxyz_xyz[:n])
        assert (
            q.shape == (n, len(names))
            and pose.shape == (n, 7)
            and np.isfinite(q).all()
            and np.isfinite(pose).all()
        )
        excess = float(max(0, np.max(low - q), np.max(q - high)))
        q = np.clip(q, low, high).astype("f")
        quat = pose[:, [1, 2, 3, 0]]
        assert np.max(np.abs(np.linalg.norm(quat, axis=1) - 1)) < 1e-3
        aa = np.empty((n, len(names) + 1, 3), np.float32)
        aa[:, 0] = Rotation.from_quat(quat).as_rotvec()
        aa[:, 1:] = q[:, :, None] * axes
        return dict(
            fps=30,
            joint_names=names,
            smpl_joints=np.zeros((n, 24, 3), np.float32),
            pose_aa=aa,
            dof=q,
            root_rot=quat,
            root_trans_offset=pose[:, 4:].copy(),
        ), excess

    return solve
