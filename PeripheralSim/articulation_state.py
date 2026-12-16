"""Private recovery of measured joint state and independent actuator targets."""

import numpy as np


def drive_state(view):
    action = view.get_applied_actions()
    return {
        name: np.asarray(getattr(action, field)).tolist()
        for name, field in (
            ("position_targets", "joint_positions"),
            ("velocity_targets", "joint_velocities"),
            ("efforts", "joint_efforts"),
        )
    }


def restore_joint_state(view, positions, velocities, drives=None):
    """Restore without turning the measured displacement into a new PD target.

    Isaac's position/velocity setters also overwrite the corresponding drive
    targets. Restore all drive values *after* both measured-state setters.
    Legacy passive-peripheral checkpoints use their neutral spring targets.
    """
    q = np.asarray(positions, dtype=np.float32)
    v = np.asarray(velocities, dtype=np.float32)
    if q.shape != v.shape or not np.isfinite(q).all() or not np.isfinite(v).all():
        raise ValueError("Invalid measured articulation state")
    targets = {}
    for name in ("position_targets", "velocity_targets", "efforts"):
        value = np.asarray(drives[name], dtype=np.float32) if drives is not None else np.zeros_like(q)
        if value.shape != q.shape or not np.isfinite(value).all():
            raise ValueError("Invalid articulation drive state: " + name)
        targets[name] = value
    view.set_joint_positions(q)
    view.set_joint_velocities(v)
    view.set_joint_position_targets(targets["position_targets"])
    view.set_joint_velocity_targets(targets["velocity_targets"])
    view.set_joint_efforts(targets["efforts"])
