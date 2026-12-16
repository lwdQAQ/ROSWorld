"""Generic articulation collection; no peripheral geometry or device-event control."""

import json
import numpy as np
from articulation_state import drive_state, restore_joint_state
from scipy.spatial.transform import Rotation

from robot_protocol import arm_commands, model_protocol, parse_plan
from robot_contact import finger_reference_poses, hand_contact_forces
from robot_model import is_dual_inspire


def arm_proprioception(env, side):
    view, control = env.robots[side], env.controls[side]
    info = env.arm_infos[side]
    wrist, rotation = control.wrist_pose()
    tip, tip_rotation = control.tip_pose()
    q = view.get_joint_positions()[0]
    ids = control.hand_ids
    return {
        "backend": info["backend"],
        "hand_joint_names": info["hand_joint_names"],
        "wrist_position_m": wrist.tolist(),
        "wrist_quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().tolist(),
        "fingertip_position_m": tip.tolist(),
        "fingertip_quaternion_xyzw": Rotation.from_matrix(tip_rotation)
        .as_quat()
        .tolist(),
        "active_finger": "probe" if info["backend"] == "franka_probe" else "index",
        "fingertip_tool": info["fingertip_tool"],
        "self_collisions": info["self_collisions"],
        "hand_contact_forces_N": hand_contact_forces(env, side),
        "arm_positions_rad": q[control.arm_ids].tolist(),
        "hand_positions_rad": q[ids].tolist(),
        "hand_target_rad": control.hand_target.tolist(),
        "hand_limits_rad": np.c_[
            control.lower[ids] + 0.002, control.upper[ids] - 0.002
        ].tolist(),
        "fingertip_contact_force_N": env.tips[side]
        .get_net_contact_forces(dt=env.physics_dt)[0]
        .tolist(),
    }


def dual_proprioception(env):
    robot = {
        "backend": "dual_franka",
        "arms": {side: arm_proprioception(env, side) for side in ("left", "right")},
    }
    if is_dual_inspire(robot):
        for side, arm in robot["arms"].items():
            for name in (
                "active_finger", "fingertip_position_m",
                "fingertip_quaternion_xyzw", "fingertip_contact_force_N",
            ):
                arm.pop(name)
            arm["finger_reference_poses"] = finger_reference_poses(env, side)
    return robot


def dual_robot_step(env, action):
    # Validate all arms before changing either controller or advancing physics.
    action = parse_plan(
        json.dumps({"actions": [action]}), **model_protocol(dual_proprioception(env))
    )["actions"][0]
    if action["skill"] != "robot_step":
        raise ValueError("Expected robot_step")
    commands = arm_commands(action)
    starts = {}
    for side, command in commands.items():
        control = env.controls[side]
        frame = command.get("frame", "wrist")
        position, rotation = (
            control.tip_pose() if frame == "tip" else control.wrist_pose()
        )
        starts[side] = (
            position,
            rotation,
            env.robots[side].get_joint_positions()[0, control.hand_ids].copy(),
        )
    env.active_skill = "policy_motor_command:" + "+".join(sorted(commands))
    count = max(1, round(action["seconds"] * 30))
    for index in range(count):
        fraction = (index + 1) / count
        for side, command in commands.items():
            control = env.controls[side]
            position, rotation, hand = starts[side]
            delta = np.asarray(command["arm_delta"])
            setter = (
                control.set_target
                if command.get("frame", "wrist") == "tip"
                else control.set_wrist_target
            )
            setter(
                position + delta[:3] * fraction,
                Rotation.from_rotvec(delta[3:] * fraction).as_matrix() @ rotation,
                hand + (np.asarray(command["hand_targets"]) - hand) * fraction,
            )
        # One shared clock. Unselected arms keep their previous targets.
        env.advance(action["seconds"] / count)
    return {
        "executed": True,
        "commanded_arms": sorted(commands),
        "robot": dual_proprioception(env),
    }


def controller_step(env):
    if not env.is_dual:
        return env.control.step()
    return {"arms": {side: control.step() for side, control in env.controls.items()}}


def trajectory_arms(env):
    return {
        side: {
            "hand_contact_forces_N": hand_contact_forces(env, side),
            "joint_velocities_rad_s": env.robots[side]
            .get_joint_velocities()[0]
            .tolist(),
            "tip_contact_force_N": env.tips[side]
            .get_net_contact_forces(dt=env.physics_dt)[0]
            .tolist(),
        }
        for side in env.controls
    }


def controller_snapshot(control):
    names = (
        "goal",
        "orientation",
        "arm_hold",
        "hand_target",
        "control_frame",
        "last_target",
    )
    return {
        name: {"array": value.tolist()}
        if isinstance(value := getattr(control, name), np.ndarray)
        else value
        for name in names
    }


def checkpoint_arms(env):
    return {
        side: {
            "q": view.get_joint_positions().tolist(),
            "v": view.get_joint_velocities().tolist(),
            "drives": drive_state(view),
            "joint_order": view.dof_names,
            "controller": controller_snapshot(env.controls[side]),
        }
        for side, view in env.robots.items()
    }


def restore_arms(env, states):
    if set(states) != set(env.robots):
        raise ValueError("Checkpoint arm identities differ from the configured robot")
    # Check both identities before mutating either articulation.
    for side, state in states.items():
        if state["joint_order"] != env.robots[side].dof_names:
            raise ValueError("Checkpoint joint order mismatch: " + side)
    for side, state in states.items():
        view, control = env.robots[side], env.controls[side]
        for name, value in state["controller"].items():
            setattr(
                control,
                name,
                np.asarray(value["array"])
                if isinstance(value, dict) and "array" in value
                else value,
            )
        drives = state.get("drives", {
            "position_targets": control.last_target[None, :].tolist(),
            "velocity_targets": np.zeros_like(state["v"]).tolist(),
            "efforts": np.zeros_like(state["q"]).tolist(),
        })
        restore_joint_state(view, state["q"], state["v"], drives)
        if not np.allclose(view.get_joint_positions(), state["q"], atol=1e-5):
            raise RuntimeError("Restored arm state failed verification: " + side)
