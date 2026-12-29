# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted for Booster T1 Mini (29 DoF) retargeting.
# SPDX-License-Identifier: Apache-2.0

"""Modified for T1 and sparse symmetric edge costs. See NOTICE.md."""

from typing import Tuple, TypedDict
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as onp
import pyroki as pk

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from protomotions.utils.retargeting_fps import fps_from_mapping  # noqa: E402
from protomotions.utils.retargeting_keypoints import soma_pelvis_keypoint_on_hips  # noqa: E402

TORSO = "torso_pitch_link"
SCALE, UPPER = 0.85, 0.75
edges = None
T1MINI_LINK_NAMES = None
N_retarget = 15
N_AUX = 3

# --- Per-source settings, keyed by --source-type ------------------------------

# Rotation taking the source pelvis frame to the robot pelvis frame. It is only
# used to initialise the solver's root orientation. SOMA's Hips faces its local
# -y (its +x is the character's left), so the robot, which faces +x, needs a
# -90 deg turn about z; SMPL's pelvis already faces +x.
SOURCE_ROOT_TO_ROBOT_ROOT = {
    "soma": ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "smpl": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
}

# Joints held near their rest angle with the joint_rest_penalty weight; every
# other joint gets 0.02. Waist pitch and pelvis pitch both tilt the torso. With
# only the small weight on waist pitch, the solver put all of a SOMA source's
# forward lean into the waist: it sat at its 0.52 rad stop in ~90% of frames,
# with the pelvis tipped back against the source's. Holding it moves the lean
# back to the pelvis. On SMPL sources holding it was not a clear win (the pelvis
# then tipped ~11 deg further forward than the source's and the knees bent
# more), so SMPL keeps the original set.
JOINTS_TO_MOVE_LESS = {
    "soma": [
        "torso_roll_joint",
        "torso_pitch_joint",
        "arm_right_wrist_pitch_joint",
        "arm_left_wrist_pitch_joint",
    ],
    "smpl": [
        "torso_roll_joint",
        "arm_right_wrist_pitch_joint",
        "arm_left_wrist_pitch_joint",
    ],
}

# for the local bones alignment cost
direct_pairs = [
    # ("pelvis", "left_shoulder", 1.0),
    # ("pelvis", "right_shoulder", 1.0),
    ("left_shoulder", "left_elbow", 1.0),
    ("right_shoulder", "right_elbow", 1.0),
    ("left_elbow", "left_wrist", 1.0),
    ("right_elbow", "right_wrist", 1.0),
    ("left_hip", "left_knee", 1.0),
    ("right_hip", "right_knee", 1.0),
    ("left_knee", "left_ankle", 1.0),
    ("right_knee", "right_ankle", 1.0),
    ("left_ankle", "left_foot", 1.0),
    ("right_ankle", "right_foot", 1.0),
]


def get_humanoid_retarget_indices() -> jnp.ndarray:
    human_retarget_names = []
    t1mini_joint_retarget_indices = []

    # NOTE: the order matters here.
    for human_name, robot_name in [
        ("pelvis", "base_link"),  # T1Mini floating base / pelvis
        ("left_hip", "leg_left_hip_pitch_link"),
        ("right_hip", "leg_right_hip_pitch_link"),
        ("left_knee", "leg_left_knee_link"),
        ("right_knee", "leg_right_knee_link"),
        ("left_ankle", "leg_left_ankle_roll_link"),
        ("right_ankle", "leg_right_ankle_roll_link"),
        ("left_foot", "leg_left_foot_link"),
        ("right_foot", "leg_right_foot_link"),
        ("left_shoulder", "arm_left_shoulder_pitch_link"),
        ("right_shoulder", "arm_right_shoulder_pitch_link"),
        ("left_elbow", "arm_left_elbow_link"),
        ("right_elbow", "arm_right_elbow_link"),
        ("left_wrist", "arm_left_wrist_yaw_link"),
        ("right_wrist", "arm_right_wrist_yaw_link"),
    ]:
        human_retarget_names.append(human_name)
        t1mini_joint_retarget_indices.append(T1MINI_LINK_NAMES.index(robot_name))

    t1mini_joint_retarget_indices = jnp.array(t1mini_joint_retarget_indices)

    return human_retarget_names, t1mini_joint_retarget_indices


human_retarget_names, t1mini_joint_retarget_indices = None, None


def load_motion_data(
    motion_path,
    source_type,
    subsample_factor,
    target_raw_frames,
    fallback_input_fps=30.0,
):
    """Load and process motion data from a keypoints file.

    Args:
        motion_path: Path to the motion file
        source_type: Source type ('smpl' or 'soma')
        subsample_factor: Subsampling factor
        target_raw_frames: Target number of raw frames before subsampling
        fallback_input_fps: FPS to use for legacy keypoint files without metadata

    Returns:
        Tuple of (simplified_keypoints, keypoint_orientations, left_foot_contact, right_foot_contact, num_timesteps, input_fps)
    """
    print(f"Loading motion from: {motion_path}")
    motion_data = onp.load(motion_path, allow_pickle=True).item()
    input_fps = fps_from_mapping(motion_data, fallback_input_fps)

    # Compute target subsampled frames from raw frames and subsample factor
    target_subsampled_frames = len(list(range(0, target_raw_frames, subsample_factor)))

    raw_positions = motion_data["positions"]
    raw_orientations = motion_data["orientations"]
    if source_type == "soma":
        # The robot matches the pelvis keypoint with its pelvis origin, so undo
        # keypoint_utils' 7 cm shift of it behind the Hips joint.
        raw_positions = soma_pelvis_keypoint_on_hips(raw_positions, raw_orientations)
    raw_left_foot_contacts = motion_data[
        "left_foot_contacts"
    ]  # [T, 2] - ankle, toebase
    raw_right_foot_contacts = motion_data[
        "right_foot_contacts"
    ]  # [T, 2] - ankle, toebase
    original_raw_frames = raw_positions.shape[0]

    print(f"Original motion length: {original_raw_frames} frames.")

    # Calculate the original number of frames after subsampling for display purposes
    assert original_raw_frames > 0
    original_subsampled_display_count = raw_positions[::subsample_factor].shape[0]
    # Display frames are the minimum of original's useful frames and the buffer's capacity
    num_timesteps = min(original_subsampled_display_count, target_subsampled_frames)

    print(
        f"Motion will be displayed for {num_timesteps} subsampled frames (original subsampled count: {original_subsampled_display_count})."
    )

    # Pad or trim raw data to target_raw_frames for the solver's fixed-size input
    if original_raw_frames >= target_raw_frames:
        processed_positions = raw_positions[:target_raw_frames]
        processed_orientations = raw_orientations[:target_raw_frames]
        processed_left_foot_contacts = raw_left_foot_contacts[:target_raw_frames]
        processed_right_foot_contacts = raw_right_foot_contacts[:target_raw_frames]
    else:
        padding_count = target_raw_frames - original_raw_frames

        last_pos_frame = raw_positions[-1:]
        pos_padding = onp.repeat(last_pos_frame, padding_count, axis=0)
        processed_positions = onp.concatenate((raw_positions, pos_padding), axis=0)

        last_orient_frame = raw_orientations[-1:]
        orient_padding = onp.repeat(last_orient_frame, padding_count, axis=0)
        processed_orientations = onp.concatenate(
            (raw_orientations, orient_padding), axis=0
        )

        last_left_contact_frame = raw_left_foot_contacts[-1:]
        left_contact_padding = onp.repeat(
            last_left_contact_frame, padding_count, axis=0
        )
        processed_left_foot_contacts = onp.concatenate(
            (raw_left_foot_contacts, left_contact_padding), axis=0
        )

        last_right_contact_frame = raw_right_foot_contacts[-1:]
        right_contact_padding = onp.repeat(
            last_right_contact_frame, padding_count, axis=0
        )
        processed_right_foot_contacts = onp.concatenate(
            (raw_right_foot_contacts, right_contact_padding), axis=0
        )

    # Process contact labels BEFORE subsampling for better smoothing
    # Replace OR with average of ankle and toe contacts
    left_foot_contacts_avg = onp.mean(
        processed_left_foot_contacts.astype(float), axis=1
    )[:, None]
    right_foot_contacts_avg = onp.mean(
        processed_right_foot_contacts.astype(float), axis=1
    )[:, None]

    # Apply cross-fade (sliding window average) to smooth contact transitions
    window_size = 5

    def apply_crossfade(contact_flags):
        smoothed = onp.zeros_like(contact_flags)
        for i in range(len(contact_flags)):
            start_idx = max(0, i - window_size // 2)
            end_idx = min(len(contact_flags), i + window_size // 2 + 1)
            smoothed[i] = onp.mean(contact_flags[start_idx:end_idx])
        return smoothed

    left_foot_contacts_smoothed = apply_crossfade(left_foot_contacts_avg)
    right_foot_contacts_smoothed = apply_crossfade(right_foot_contacts_avg)

    # Subsample the processed (padded/trimmed) data for the solver's buffer
    simplified_keypoints = processed_positions[::subsample_factor]

    # Scale keypoints to roughly match the robot's size
    if source_type == "smpl":
        simplified_keypoints_root = simplified_keypoints[:, 0, :]
        simplified_keypoints_local = (
            simplified_keypoints - simplified_keypoints_root[:, None, :]
        )
        simplified_keypoints_lower_body_local = simplified_keypoints_local[:, 1:9, :]
        simplified_keypoints_lower_body_local = (
            simplified_keypoints_lower_body_local
            * onp.array([0.95, 0.95, 0.90])[None, None, :]
        )

        simplified_keypoints_upper_body_local = simplified_keypoints_local[
            :, 9 : N_retarget + N_AUX, :
        ]
        simplified_keypoints_upper_body_local = (
            simplified_keypoints_upper_body_local
            * onp.array([0.95, 0.95, 0.85])[None, None, :]
        )

        simplified_keypoints_local = onp.concatenate(
            [
                simplified_keypoints_lower_body_local,
                simplified_keypoints_upper_body_local,
            ],
            axis=1,
        )

        simplified_keypoints_root = (
            simplified_keypoints_root * onp.array([0.95, 0.95, 0.90])[None, :]
        )
        simplified_keypoints = (
            simplified_keypoints_root[:, None, :] + simplified_keypoints_local
        )
        simplified_keypoints = onp.concatenate(
            [simplified_keypoints_root[:, None, :], simplified_keypoints], axis=1
        )

    elif source_type == "soma":
        # T1Mini standing root ~0.85 m (vs G1 ~0.80). Start slightly above G1's
        # SOMA scales; tune after visual acceptance if knees bend too much.
        simplified_keypoints_root = simplified_keypoints[:, 0, :]
        simplified_keypoints_local = (
            simplified_keypoints - simplified_keypoints_root[:, None, :]
        )
        simplified_keypoints_lower_body_local = simplified_keypoints_local[:, 1:9, :]
        simplified_keypoints_lower_body_local = (
            simplified_keypoints_lower_body_local
            * onp.array([SCALE, SCALE, SCALE])[None, None, :]
        )

        simplified_keypoints_upper_body_local = simplified_keypoints_local[
            :, 9 : N_retarget + N_AUX, :
        ]
        simplified_keypoints_upper_body_local = (
            simplified_keypoints_upper_body_local
            * onp.array([SCALE, SCALE, UPPER])[None, None, :]
        )

        simplified_keypoints_local = onp.concatenate(
            [
                simplified_keypoints_lower_body_local,
                simplified_keypoints_upper_body_local,
            ],
            axis=1,
        )

        simplified_keypoints_root = (
            simplified_keypoints_root * onp.array([SCALE, SCALE, SCALE])[None, :]
        )
        simplified_keypoints = (
            simplified_keypoints_root[:, None, :] + simplified_keypoints_local
        )
        simplified_keypoints = onp.concatenate(
            [simplified_keypoints_root[:, None, :], simplified_keypoints], axis=1
        )
    else:
        raise ValueError(f"Invalid source type: {source_type}")

    keypoint_orientations = processed_orientations[::subsample_factor]

    # Subsample the smoothed contact flags
    left_foot_contact = left_foot_contacts_smoothed[::subsample_factor]
    right_foot_contact = right_foot_contacts_smoothed[::subsample_factor]

    expected_pos_shape = (target_subsampled_frames, N_retarget + N_AUX, 3)
    expected_orient_shape = (target_subsampled_frames, N_retarget + N_AUX, 3, 3)
    expected_contact_or_shape = (target_subsampled_frames, 1)
    assert simplified_keypoints.shape == expected_pos_shape, (
        f"Expected positions shape {expected_pos_shape}, got {simplified_keypoints.shape}"
    )
    assert keypoint_orientations.shape == expected_orient_shape, (
        f"Expected orientations shape {expected_orient_shape}, got {keypoint_orientations.shape}"
    )
    assert left_foot_contact.shape == expected_contact_or_shape, (
        f"Expected left foot contacts OR shape {expected_contact_or_shape}, got {left_foot_contact.shape}"
    )
    assert right_foot_contact.shape == expected_contact_or_shape, (
        f"Expected right foot contacts OR shape {expected_contact_or_shape}, got {right_foot_contact.shape}"
    )

    return (
        simplified_keypoints,
        keypoint_orientations,
        left_foot_contact,
        right_foot_contact,
        num_timesteps,
        input_fps,
    )


class RetargetingWeights(TypedDict):
    local_alignment: float
    """Local alignment weight, by matching the relative joint/keypoint positions and angles."""
    global_alignment: float
    """Global alignment weight, by matching the keypoint positions to the robot."""
    root_smoothness: float
    """Root smoothness weight, to penalize the robot's root from jittering too much."""
    joint_smoothness: float
    """Joint smoothness weight, to penalize the robot's joints from jittering too much."""
    self_collision: float
    """Self collision weight, to prevent the robot from colliding with itself."""
    joint_rest_penalty: float
    """Joint rest penalty weight, to penalize certain joints from moving too much."""
    joint_vel_limit: float
    """Joint velocity limit weight, to prevent joint velocities from exceeding limits."""
    foot_contact: float
    """Foot contact weight, to penalize foot movement when in contact."""
    foot_tilt: float
    """Foot tilt weight, to prevent excessive foot tilting when in contact."""


@jaxls.Cost.create_factory
def joint_vel_limit_cost(
    var_values: jaxls.VarValues,
    var_joints_curr: jaxls.Var[jnp.ndarray],
    var_joints_prev: jaxls.Var[jnp.ndarray],
    max_vel: float,
    dt: float,
    weight: float,
) -> jax.Array:
    """Joint velocity limit cost to prevent excessive joint velocities."""
    joints_curr = var_values[var_joints_curr]
    joints_prev = var_values[var_joints_prev]

    # Calculate joint velocity
    joint_vel = (joints_curr - joints_prev) / dt

    # Apply penalty when velocity exceeds limit
    excess_vel = jnp.maximum(jnp.abs(joint_vel) - max_vel, 0.0)

    return excess_vel.flatten() * weight


@jaxls.Cost.create_factory
def foot_contact_cost(
    var_values: jaxls.VarValues,
    var_Ts_world_root_curr: jaxls.SE3Var,
    var_Ts_world_root_prev: jaxls.SE3Var,
    var_robot_cfg_curr: jaxls.Var[jnp.ndarray],
    var_robot_cfg_prev: jaxls.Var[jnp.ndarray],
    robot: pk.Robot,
    left_foot_contact: jnp.ndarray,  # [1] - average of ankle and toebase contact (cross-faded)
    right_foot_contact: jnp.ndarray,  # [1] - average of ankle and toebase contact (cross-faded)
    t1mini_joint_retarget_indices: jnp.ndarray,
    foot_indices: jnp.ndarray,  # [4] - left_ankle_idx, right_ankle_idx, left_foot_idx, right_foot_idx
    weight: float,
) -> jax.Array:
    """When either ankle or toe is in contact, penalize velocity of both ankle and toe,
    and also penalize ankle and toe being at different z heights."""
    T_world_root_curr = var_values[var_Ts_world_root_curr]
    T_world_root_prev = var_values[var_Ts_world_root_prev]
    robot_cfg_curr = var_values[var_robot_cfg_curr]
    robot_cfg_prev = var_values[var_robot_cfg_prev]

    # Get current and previous link positions
    T_root_link_curr = jaxlie.SE3(robot.forward_kinematics(cfg=robot_cfg_curr))
    T_root_link_prev = jaxlie.SE3(robot.forward_kinematics(cfg=robot_cfg_prev))
    T_world_link_curr = T_world_root_curr @ T_root_link_curr
    T_world_link_prev = T_world_root_prev @ T_root_link_prev

    # Unpack foot indices
    left_ankle_idx, right_ankle_idx, left_foot_idx, right_foot_idx = foot_indices

    left_ankle_robot_idx = t1mini_joint_retarget_indices[left_ankle_idx]
    right_ankle_robot_idx = t1mini_joint_retarget_indices[right_ankle_idx]
    left_foot_robot_idx = t1mini_joint_retarget_indices[left_foot_idx]
    right_foot_robot_idx = t1mini_joint_retarget_indices[right_foot_idx]

    # Get current and previous robot foot positions
    robot_positions_curr = T_world_link_curr.translation()
    robot_positions_prev = T_world_link_prev.translation()

    left_ankle_curr = robot_positions_curr[left_ankle_robot_idx]
    right_ankle_curr = robot_positions_curr[right_ankle_robot_idx]
    left_foot_curr = robot_positions_curr[left_foot_robot_idx]
    right_foot_curr = robot_positions_curr[right_foot_robot_idx]

    left_ankle_prev = robot_positions_prev[left_ankle_robot_idx]
    right_ankle_prev = robot_positions_prev[right_ankle_robot_idx]
    left_foot_prev = robot_positions_prev[left_foot_robot_idx]
    right_foot_prev = robot_positions_prev[right_foot_robot_idx]

    # Calculate velocities (position differences between timesteps)
    left_ankle_vel = left_ankle_curr - left_ankle_prev
    right_ankle_vel = right_ankle_curr - right_ankle_prev
    left_foot_vel = left_foot_curr - left_foot_prev
    right_foot_vel = right_foot_curr - right_foot_prev

    # Calculate z-height differences between ankle and toe (current timestep)
    left_ankle_toe_z_diff = left_ankle_curr[2] - left_foot_curr[2]
    right_ankle_toe_z_diff = right_ankle_curr[2] - right_foot_curr[2]

    # Apply contact weighting - when either ankle or toe is in contact, penalize velocities
    left_contact_weight = left_foot_contact[0]  # OR of ankle and toe contact
    right_contact_weight = right_foot_contact[0]  # OR of ankle and toe contact

    # Velocity penalty costs (penalize movement when in contact)
    left_ankle_vel_cost = left_contact_weight * left_ankle_vel
    right_ankle_vel_cost = right_contact_weight * right_ankle_vel
    left_foot_vel_cost = left_contact_weight * left_foot_vel
    right_foot_vel_cost = right_contact_weight * right_foot_vel

    # Z-height consistency costs (ankle and toe should be at similar z when in contact)
    left_z_consistency_cost = left_contact_weight * left_ankle_toe_z_diff
    right_z_consistency_cost = right_contact_weight * right_ankle_toe_z_diff

    return (
        jnp.concatenate(
            [
                left_ankle_vel_cost.flatten(),
                right_ankle_vel_cost.flatten(),
                left_foot_vel_cost.flatten(),
                right_foot_vel_cost.flatten(),
                jnp.array([left_z_consistency_cost]),  # scalar, so wrap in array
                jnp.array([right_z_consistency_cost]),  # scalar, so wrap in array
            ]
        )
        * weight
    )


@jaxls.Cost.create_factory
def foot_tilt_cost(
    var_values: jaxls.VarValues,
    var_Ts_world_root: jaxls.SE3Var,
    var_robot_cfg: jaxls.Var[jnp.ndarray],
    robot: pk.Robot,
    left_foot_contact: jnp.ndarray,  # [1] - average of ankle and toebase contact (cross-faded)
    right_foot_contact: jnp.ndarray,  # [1] - average of ankle and toebase contact (cross-faded)
    t1mini_joint_retarget_indices: jnp.ndarray,
    foot_indices: jnp.ndarray,  # [4] - left_ankle_idx, right_ankle_idx, left_foot_idx, right_foot_idx
    weight: float,
) -> jax.Array:
    """Cost to penalize foot tilting when in contact - keep z axis up."""
    T_world_root = var_values[var_Ts_world_root]
    robot_cfg = var_values[var_robot_cfg]
    T_root_link = jaxlie.SE3(robot.forward_kinematics(cfg=robot_cfg))
    T_world_link = T_world_root @ T_root_link

    # Unpack foot indices - we need the ankle indices for orientation
    left_ankle_idx, right_ankle_idx, _, _ = foot_indices

    left_ankle_robot_idx = t1mini_joint_retarget_indices[left_ankle_idx]
    right_ankle_robot_idx = t1mini_joint_retarget_indices[right_ankle_idx]

    # Get foot orientations (rotation matrices)
    left_foot_ori = T_world_link.rotation().as_matrix()[left_ankle_robot_idx]
    right_foot_ori = T_world_link.rotation().as_matrix()[right_ankle_robot_idx]

    # Penalize tilting: z-axis should point up (rotation_matrix[2,2] should be close to 1)
    left_contact_weight = left_foot_contact[0]  # OR of ankle and toe contact
    right_contact_weight = right_foot_contact[0]  # OR of ankle and toe contact

    left_tilt_residual = left_contact_weight * (left_foot_ori[2, 2] - 1.0)
    right_tilt_residual = right_contact_weight * (right_foot_ori[2, 2] - 1.0)

    return (
        jnp.concatenate(
            [
                jnp.array([left_tilt_residual]),  # scalar, so wrap in array
                jnp.array([right_tilt_residual]),  # scalar, so wrap in array
            ]
        )
        * weight
    )


@jdc.jit
def solve_retargeting(
    robot: pk.Robot,
    robot_coll: pk.collision.RobotCollision | None,
    target_keypoints: jnp.ndarray,
    target_orientations: jnp.ndarray,
    left_foot_contact: jnp.ndarray,
    right_foot_contact: jnp.ndarray,
    t1mini_joint_retarget_indices: jnp.ndarray,
    g1_retarget_mask: jnp.ndarray,
    weights: RetargetingWeights,
    subsample_factor: int = 1,
    input_fps: float = 30.0,
    source_type: jdc.Static[str] = "smpl",
) -> Tuple[jaxlie.SE3, jnp.ndarray]:
    """Solve the simplified retargeting problem.

    source_type selects the per-source settings above (it must match the
    keypoint files).
    """

    n_retarget = len(t1mini_joint_retarget_indices)
    timesteps = target_keypoints.shape[0]
    source_root_to_robot_root = jnp.array(SOURCE_ROOT_TO_ROBOT_ROOT[source_type])

    # Robot properties.
    # - Joints that should move less for natural humanoid motion.
    joints_to_move_less = jnp.array(
        [
            robot.joints.actuated_names.index(name)
            for name in JOINTS_TO_MOVE_LESS[source_type]
        ]
    )

    # Compute foot indices for contact cost
    foot_indices = jnp.array(
        [
            human_retarget_names.index("left_ankle"),
            human_retarget_names.index("right_ankle"),
            human_retarget_names.index("left_foot"),
            human_retarget_names.index("right_foot"),
        ]
    )

    # Variables.
    class SimplifiedJointsScaleVarT1Mini(
        jaxls.Var[jax.Array], default_factory=lambda: jnp.ones((len(edges[0]),))
    ): ...

    var_joints = robot.joint_var_cls(jnp.arange(timesteps))
    var_Ts_world_root = jaxls.SE3Var(jnp.arange(timesteps))
    var_joints_scale = SimplifiedJointsScaleVarT1Mini(jnp.zeros(timesteps))

    # Initialize root position and orientation using source root at each timestep t,
    # turned into the robot pelvis convention.
    def init_one(rot, pos):
        return jaxlie.SE3.from_rotation_and_translation(
            jaxlie.SO3.from_matrix(rot @ source_root_to_robot_root), pos
        )

    root_init_values = jax.vmap(init_one)(
        target_orientations[:, 0], target_keypoints[:, 0]
    )
    edge_i, edge_j, flip = edges
    # Costs.
    costs: list[jaxls.Cost] = []

    # local bones alignment cost
    @jaxls.Cost.create_factory
    def retargeting_cost(
        var_values: jaxls.VarValues,
        var_Ts_world_root: jaxls.SE3Var,
        var_robot_cfg: jaxls.Var[jnp.ndarray],
        var_joints_scale: SimplifiedJointsScaleVarT1Mini,
        keypoints: jnp.ndarray,
    ) -> jax.Array:
        """Retargeting factor, with a focus on:
        - matching the relative joint/keypoint positions (vectors).
        - and matching the relative angles between the vectors.
        """
        robot_cfg = var_values[var_robot_cfg]
        T_root_link = jaxlie.SE3(robot.forward_kinematics(cfg=robot_cfg))
        T_world_root = var_values[var_Ts_world_root]
        T_world_link = T_world_root @ T_root_link

        # Input keypoints are already in the right format
        target_pos = keypoints[:N_retarget, :]  # (N_retarget, 3)
        robot_pos = T_world_link.translation()[jnp.array(t1mini_joint_retarget_indices)]

        # NxN grid of relative positions.
        delta_target = target_pos[edge_i] - target_pos[edge_j]
        delta_robot = robot_pos[edge_i] - robot_pos[edge_j]
        w = g1_retarget_mask[edge_i, edge_j]
        residual_position_delta = (
            delta_target - delta_robot * var_values[var_joints_scale][:, None]
        ) * w[:, None]
        nt = delta_target / jnp.linalg.norm(delta_target + 1e-6, axis=-1, keepdims=True)
        nr = delta_robot / jnp.linalg.norm(delta_robot + 1e-6, axis=-1, keepdims=True)
        residual_angle_delta = (1 - (nt * nr).sum(axis=-1)) * w
        residual = (
            jnp.concatenate(
                [residual_position_delta.flatten(), residual_angle_delta.flatten()]
            )
            * weights["local_alignment"]
        )
        return residual

    @jaxls.Cost.create_factory
    def scale_regularization(
        var_values: jaxls.VarValues,
        var_joints_scale: SimplifiedJointsScaleVarT1Mini,
    ) -> jax.Array:
        """Regularize the scale of the retargeted joints."""
        # Close to 1.
        res_0 = (var_values[var_joints_scale] - 1.0).flatten() * 1.0
        # Symmetric.
        res_1 = (
            var_values[var_joints_scale] - var_values[var_joints_scale][flip]
        ).flatten() * 100.0
        # Non-negative.
        res_2 = jnp.clip(-var_values[var_joints_scale], min=0).flatten() * 100.0
        return jnp.concatenate([res_0, res_1, res_2])

    @jaxls.Cost.create_factory
    def pc_alignment_cost(
        var_values: jaxls.VarValues,
        var_Ts_world_root: jaxls.SE3Var,
        var_robot_cfg: jaxls.Var[jnp.ndarray],
        var_joints_scale: SimplifiedJointsScaleVarT1Mini,
        keypoints: jnp.ndarray,
    ) -> jax.Array:
        """Soft cost to align the target keypoints to the robot, in the world frame."""
        # position_scale = var_values[var_joints_scale][..., None]

        T_world_root = var_values[var_Ts_world_root]
        robot_cfg = var_values[var_robot_cfg]
        T_root_link = jaxlie.SE3(robot.forward_kinematics(cfg=robot_cfg))
        T_world_link = T_world_root @ T_root_link
        link_pos = T_world_link.translation()[t1mini_joint_retarget_indices]

        # hand_aux_link 1
        left_wrist = human_retarget_names.index("left_wrist")
        left_wrist_idx = t1mini_joint_retarget_indices[left_wrist]
        link_pos_left_wrist = T_world_link.translation()[left_wrist_idx]
        link_rot_mat_left_wrist = T_world_link.rotation().as_matrix()[left_wrist_idx]
        left_hand_aux_pos = link_pos_left_wrist + link_rot_mat_left_wrist @ jnp.array(
            [0.0, 0.0, 0.10]
        )

        right_wrist = human_retarget_names.index("right_wrist")
        right_wrist_idx = t1mini_joint_retarget_indices[right_wrist]
        link_pos_right_wrist = T_world_link.translation()[right_wrist_idx]
        link_rot_mat_right_wrist = T_world_link.rotation().as_matrix()[right_wrist_idx]
        right_hand_aux_pos = (
            link_pos_right_wrist
            + link_rot_mat_right_wrist @ jnp.array([0.0, 0.0, 0.10])
        )

        # torso aux link
        torso_idx = T1MINI_LINK_NAMES.index(TORSO)
        link_pos_torso = T_world_link.translation()[torso_idx]
        link_rot_mat_torso = T_world_link.rotation().as_matrix()[torso_idx]
        # TODO: this is quite heuristic... the source key points are on pelvis which is lower
        # we use torso here to prevent odd waist rotations
        # but then we need 0.07m height offset...

        # x=0.18 matches the SMPL source pelvis_aux (0.2 * 0.9x scaling = 0.18);
        # the SOMA one is 0.155 * 0.8 = 0.124 in front of the pelvis, so this leads it.
        # z=0.03 to encourage forward torso tilt; note source
        # pelvis_aux is at pelvis height which is even lower, also encourages forward torso tilt.
        torso_aux_pos = link_pos_torso + link_rot_mat_torso @ jnp.array(
            [0.18, 0.0, 0.03]
        )

        link_pos_with_aux = jnp.concatenate(
            [
                link_pos,
                left_hand_aux_pos[None, :],
                right_hand_aux_pos[None, :],
                # left_hand_aux_pos_2[None, :],
                # right_hand_aux_pos_2[None, :],
                torso_aux_pos[None, :],
            ],
            axis=0,
        )  # (N_retarget + N_AUX, 3)

        keypoint_pos = keypoints  # Already in the right format

        # TODO: downweight hand aux a bit?
        keypoint_pos = keypoint_pos.at[-2, :].set(keypoint_pos[-2, :] / 4.0)
        link_pos_with_aux = link_pos_with_aux.at[-2, :].set(
            link_pos_with_aux[-2, :] / 4.0
        )
        keypoint_pos = keypoint_pos.at[-3, :].set(keypoint_pos[-3, :] / 4.0)
        link_pos_with_aux = link_pos_with_aux.at[-3, :].set(
            link_pos_with_aux[-3, :] / 4.0
        )

        # TODO: downweight elbows a bit?
        keypoint_pos = keypoint_pos.at[-6, :].set(keypoint_pos[-6, :] / 4.0)
        link_pos_with_aux = link_pos_with_aux.at[-6, :].set(
            link_pos_with_aux[-6, :] / 4.0
        )
        keypoint_pos = keypoint_pos.at[-7, :].set(keypoint_pos[-7, :] / 4.0)
        link_pos_with_aux = link_pos_with_aux.at[-7, :].set(
            link_pos_with_aux[-7, :] / 4.0
        )

        return (link_pos_with_aux - keypoint_pos).flatten() * weights[
            "global_alignment"
        ]  # (N_retarget + N_AUX) * 3

    @jaxls.Cost.create_factory
    def root_smoothness(
        var_values: jaxls.VarValues,
        var_Ts_world_root: jaxls.SE3Var,
        var_Ts_world_root_prev: jaxls.SE3Var,
    ) -> jax.Array:
        """Smoothness cost for the robot root pose."""
        return (
            var_values[var_Ts_world_root].inverse() @ var_values[var_Ts_world_root_prev]
        ).log().flatten() * weights["root_smoothness"]

    costs = [
        # Costs that are relatively self-contained to the robot.
        retargeting_cost(
            var_Ts_world_root,
            var_joints,
            var_joints_scale,
            target_keypoints,
        ),
        scale_regularization(var_joints_scale),
        pk.costs.limit_cost(
            jax.tree.map(lambda x: x[None], robot),
            var_joints,
            100.0,
        ),
        pk.costs.smoothness_cost(
            robot.joint_var_cls(jnp.arange(1, timesteps)),
            robot.joint_var_cls(jnp.arange(0, timesteps - 1)),
            weights["joint_smoothness"],
        ),
        root_smoothness(
            jaxls.SE3Var(jnp.arange(1, timesteps)),
            jaxls.SE3Var(jnp.arange(0, timesteps - 1)),
        ),
        pc_alignment_cost(
            var_Ts_world_root,
            var_joints,
            var_joints_scale,
            target_keypoints,
        ),
        pk.costs.rest_cost(
            var_joints,
            var_joints.default_factory()[None],
            jnp.full(
                var_joints.default_factory().shape, 0.02
            )  # small rest cost for all joints
            .at[joints_to_move_less]
            .set(weights["joint_rest_penalty"])[
                None
            ],  # large rest cost for joints that should move less
        ),
        joint_vel_limit_cost(
            robot.joint_var_cls(jnp.arange(1, timesteps)),
            robot.joint_var_cls(jnp.arange(0, timesteps - 1)),
            20.0,  # max velocity in rad/s
            subsample_factor / input_fps,  # dt in seconds (accounting for subsampling)
            weights["joint_vel_limit"],
        ),
        # pk.costs.self_collision_cost(
        #     jax.tree.map(lambda x: x[None], robot),
        #     jax.tree.map(lambda x: x[None], robot_coll),
        #     var_joints,
        #     margin=0.01,
        #     weight=weights["self_collision"],
        # ),
    ]

    # Add foot contact costs for each timestep (using v2) - start from t=1 since we need previous timestep
    t = jnp.arange(1, timesteps)
    batched_robot = jax.tree.map(lambda x: x[None], robot)
    ii = jnp.asarray(t1mini_joint_retarget_indices)[None]
    fi = foot_indices[None]
    costs.append(
        foot_contact_cost(
            jaxls.SE3Var(t),
            jaxls.SE3Var(t - 1),
            robot.joint_var_cls(t),
            robot.joint_var_cls(t - 1),
            batched_robot,
            left_foot_contact[1:],
            right_foot_contact[1:],
            ii,
            fi,
            weights["foot_contact"],
        )
    )
    costs.append(
        foot_tilt_cost(
            var_Ts_world_root,
            var_joints,
            batched_robot,
            left_foot_contact,
            right_foot_contact,
            ii,
            fi,
            weights["foot_tilt"],
        )
    )
    solution = (
        jaxls.LeastSquaresProblem(
            costs, [var_joints, var_Ts_world_root, var_joints_scale]
        )
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make(
                [
                    var_joints,  # Use default initialization for joints
                    var_Ts_world_root.with_value(
                        root_init_values
                    ),  # Use source root initialization
                    var_joints_scale,  # Use default initialization for joint scale
                ]
            ),
            termination=jaxls.TerminationConfig(max_iterations=800),
            verbose=False,
        )
    )

    return solution[var_Ts_world_root], solution[var_joints]
