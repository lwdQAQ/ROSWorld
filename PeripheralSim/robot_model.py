"""Robot model identification and own-body observation fields."""


def robot_kind(robot):
    if robot.get("backend") == "dual_franka":
        arms = robot.get("arms", {})
        if set(arms) == {"left", "right"}:
            backends = {arm["backend"] for arm in arms.values()}
            if len(backends) == 1:
                return "dual_" + next(iter(backends))
        return "dual_franka"
    return robot.get("backend", "unknown")


def is_single_probe(robot):
    return robot_kind(robot) == "franka_probe" and "arms" not in robot


def is_dual_inspire(robot):
    return robot_kind(robot) == "dual_franka_inspire"


def joint_order(robot):
    if "arms" in robot:
        return {
            side: arm.get("hand_joint_names", []) for side, arm in robot["arms"].items()
        }
    if robot.get("hand_limits_rad") == []:
        return []
    return robot.get(
        "hand_joint_names",
        [
            f"{finger}_joint_{i}"
            for finger in ("index", "middle", "ring", "thumb")
            for i in range(4)
        ],
    )


def model_state(robot):
    """Publish probe sensors without fields inherited from an articulated hand."""
    if not is_single_probe(robot):
        return robot
    fields = (
        "fingertip_position_m",
        "fingertip_quaternion_xyzw",
        "arm_positions_rad",
        "fingertip_contact_force_N",
        "self_collisions",
    )
    return {key: robot[key] for key in fields if key in robot}


def model_feedback(value):
    """Apply the same sensor boundary to robot state nested in action history."""
    if isinstance(value, dict):
        return {
            key: model_state(item)
            if key == "robot" and isinstance(item, dict)
            else model_feedback(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [model_feedback(item) for item in value]
    return value


def model_observation(robot):
    fields = {"robot_proprioception": model_state(robot)}
    if not is_single_probe(robot):
        fields["hand_joint_order"] = joint_order(robot)
    return fields
