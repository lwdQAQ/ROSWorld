"""Arm differential IK plus independent Allegro joint position targets."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear

from mouse import rotation_matrix
from robot_scene import ARM_JOINTS, HAND_JOINTS, TIP_LOCAL

# Fixed reset posture, calibrated offline once, independent of task and devices.
# No policy-time IK park or target alignment is used.
RESET_ARM_RAD = [
    -0.2,
    -1.4855396,
    -0.3627185,
    -2.85,
    -0.9642288,
    1.3626765,
    0.8,
]


def skew(vector: np.ndarray) -> np.ndarray:
    x, y, z = vector
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def bounded_wrist_step(
    jacobian: np.ndarray,
    error: np.ndarray,
    joints: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_step: float,
    damping: float,
) -> np.ndarray:
    """Solve a wrist increment inside the actual arm joint and speed limits.

    Position has priority over holding the current wrist orientation. In
    particular, a saturated elbow joint must not turn a requested descent
    into an upward wrist motion.
    """
    minimum = np.maximum(-max_step, lower + 0.002 - joints)
    maximum = np.minimum(max_step, upper - 0.002 - joints)
    minimum = np.minimum(minimum, max_step)
    maximum = np.maximum(maximum, -max_step)
    fixed = maximum - minimum < 1e-9
    answer = np.zeros_like(joints)
    answer[fixed] = np.clip(0, minimum[fixed], maximum[fixed])
    if fixed.all():
        return answer

    orientation_weight = 0.1
    weighted_jacobian = np.vstack(
        (jacobian[:3], orientation_weight * jacobian[3:], damping * np.eye(len(joints)))
    )
    weighted_error = np.r_[
        error[:3], orientation_weight * error[3:], np.zeros(len(joints))
    ]
    free = ~fixed
    residual = weighted_error - weighted_jacobian[:, fixed] @ answer[fixed]
    answer[free] = lsq_linear(
        weighted_jacobian[:, free],
        residual,
        bounds=(minimum[free], maximum[free]),
        method="bvls",
        tol=1e-8,
    ).x
    return answer


class ArmHandController:
    def __init__(self, robot_view, tip_view, wrist_view=None, config=None) -> None:
        config = config or {}
        self.settings = config.get("controller", {})
        self.tip_local = np.asarray(config.get("tip_local_m", TIP_LOCAL))
        self.robot, self.tip_view = robot_view, tip_view
        self.arm_ids = np.array([robot_view.get_dof_index(n) for n in ARM_JOINTS])
        hand_names = config.get(
            "hand_joint_names",
            [] if config.get("backend") == "franka_probe" else HAND_JOINTS,
        )
        self.hand_ids = np.array(
            [robot_view.get_dof_index(n) for n in hand_names], dtype=int
        )
        self.tip_body = robot_view.get_body_index(
            config.get("tip_body_name", "index_link_3")
        )
        self.wrist_view = wrist_view
        self.wrist_body = robot_view.get_body_index("panda_link8")
        self.control_frame = "tip"
        limits = robot_view.get_dof_limits()[0]
        self.lower, self.upper = limits[:, 0], limits[:, 1]
        if config.get("hand_metadata_path"):
            import json
            from pathlib import Path

            metadata = json.loads(Path(config["hand_metadata_path"]).read_text())
            for name, index in zip(hand_names, self.hand_ids):
                self.lower[index], self.upper[index] = metadata["joint_limits_rad"][
                    name
                ]
        self.hand_target = np.array(
            config.get(
                "reset_hand_rad",
                []
                if not hand_names
                else [
                    0,
                    0,
                    0,
                    0,
                    0,
                    1.2,
                    1.2,
                    1.2,
                    0,
                    1.2,
                    1.2,
                    1.2,
                    0.4,
                    0.6,
                    1.0,
                    1.0,
                ],
            ),
            dtype=float,
        )
        if self.hand_target.shape != self.hand_ids.shape:
            raise ValueError("Reset hand targets must match the active hand joints")
        initial = robot_view.get_joint_positions()[0]
        initial[self.arm_ids] = config.get("reset_arm_rad", RESET_ARM_RAD)
        initial[self.hand_ids] = self.hand_target
        for name, relation in config.get("mimic_joints", {}).items():
            initial[robot_view.get_dof_index(name)] = (
                initial[robot_view.get_dof_index(relation["joint"])]
                * relation["multiplier"]
                + relation["offset"]
            )
        robot_view.set_joint_positions(initial[None, :])  # Only initial/reset state.
        robot_view.set_joint_velocities(np.zeros_like(initial)[None, :])
        robot_view.set_joint_position_targets(initial[None, :])
        self.arm_hold = initial[self.arm_ids].copy()
        self.goal = None
        self.orientation = None
        self.last_target = initial.copy()

    def select_fingertip(self, finger, view, local):
        """Change the IK contact frame to a vendor distal link, without teleporting."""
        self.tip_view = view
        self.tip_local = np.asarray(local, dtype=float)
        self.tip_body = self.robot.get_body_index(finger + "_link_3")
        self.control_frame = "tip"
        self.goal = None
        self.orientation = None

    def tip_pose(self) -> tuple[np.ndarray, np.ndarray]:
        positions, quaternions = self.tip_view.get_world_poses()
        rotation = rotation_matrix(tuple(quaternions[0]))
        return positions[0] + rotation @ self.tip_local, rotation

    def set_target(
        self,
        position: np.ndarray,
        orientation: np.ndarray | None = None,
        hand_targets: np.ndarray | None = None,
    ) -> None:
        self.control_frame = "tip"
        self.goal = np.asarray(position, dtype=float)
        if orientation is not None:
            self.orientation = orientation
        if hand_targets is not None:
            self.hand_target = np.asarray(hand_targets, dtype=float)

    def wrist_pose(self) -> tuple[np.ndarray, np.ndarray]:
        positions, quaternions = self.wrist_view.get_world_poses()
        return positions[0], rotation_matrix(tuple(quaternions[0]))

    def set_wrist_target(self, position, orientation, hand_targets) -> None:
        self.control_frame = "wrist"
        self.goal = np.asarray(position, dtype=float)
        self.orientation = np.asarray(orientation, dtype=float)
        self.hand_target = np.asarray(hand_targets, dtype=float)

    def freeze_arm(self):
        """Keep the last arm command, including its steady gravity compensation."""
        self.arm_hold = self.last_target[self.arm_ids].copy()
        self.goal = None

    def step(self) -> dict:
        q = self.robot.get_joint_positions()[0]
        target = q.copy()
        target[self.arm_ids] = self.arm_hold
        tip_position, tip_rotation = self.tip_pose()
        if self.control_frame == "wrist":
            position, rotation = self.wrist_pose()
            body = self.wrist_body
        else:
            position, rotation, body = tip_position, tip_rotation, self.tip_body
        if self.goal is not None:
            jac = self.robot.get_jacobians()[0, body - 1, :, :][:, self.arm_ids].copy()
            if self.control_frame == "tip":
                radius = rotation @ self.tip_local
                jac[:3] -= skew(radius) @ jac[3:]
            ori = self.orientation if self.orientation is not None else rotation
            error = np.r_[
                self.goal - position, Rotation.from_matrix(ori @ rotation.T).as_rotvec()
            ]
            position_limit = self.settings.get("position_error_clip_m", 0.015)
            rotation_limit = self.settings.get("rotation_error_clip_rad", 0.15)
            joint_limit = self.settings.get("joint_step_clip_rad", 0.005)
            error[:3] = np.clip(error[:3], -position_limit, position_limit)
            error[3:] = np.clip(error[3:], -rotation_limit, rotation_limit)
            damping = self.settings.get("ik_damping", 0.002)
            if self.control_frame == "wrist" or self.settings.get(
                "bounded_tip_ik", False
            ):
                delta = bounded_wrist_step(
                    jac,
                    error,
                    q[self.arm_ids],
                    self.lower[self.arm_ids],
                    self.upper[self.arm_ids],
                    joint_limit,
                    damping,
                )
            else:
                delta = jac.T @ np.linalg.solve(
                    jac @ jac.T + np.eye(6) * damping**2, error
                )
                delta = np.clip(delta, -joint_limit, joint_limit)
            target[self.arm_ids] = q[self.arm_ids] + delta
        target[self.hand_ids] = self.hand_target
        target = np.clip(target, self.lower + 0.002, self.upper - 0.002)
        self.robot.set_joint_position_targets(target[None, :])
        self.last_target = target.copy()
        return {
            "joint_positions_rad": q.tolist(),
            "joint_targets_rad": target.tolist(),
            "tip_m": tip_position.tolist(),
            "control_frame": self.control_frame,
            "control_position_m": position.tolist(),
            "control_goal_m": None if self.goal is None else self.goal.tolist(),
            "control_orientation_matrix": None
            if self.orientation is None
            else self.orientation.tolist(),
            "tip_goal_m": self.goal.tolist()
            if self.control_frame == "tip" and self.goal is not None
            else None,
            "hand_targets_rad": self.hand_target.tolist(),
        }
