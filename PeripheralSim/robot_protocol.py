"""Validate model motor commands without interpreting keys, buttons or pixels."""

from __future__ import annotations

import json
import math
import re

from robot_model import is_single_probe, is_dual_inspire
from prompts import prompt_spec

MAX_TRANSLATION_M = 0.08
MAX_ROTATION_RAD = 0.35
MAX_ACTIONS = 8
MAX_SEQUENCE_SECONDS = 2.0
MAX_SEQUENCE_TRANSLATION_M = 0.24


class IllegalMotorCall(ValueError):
    """A completed model response violates the published motor API."""


def interface_identity(robot):
    spec = prompt_spec(robot)
    identity = {"action_protocol_version": "generic-motor-v2", "prompt_version": spec["version"]}
    if is_single_probe(robot):
        identity.update(action_protocol_version="single-arm-probe-tip-v1", control_reference="probe_tip")
    elif is_dual_inspire(robot):
        identity.update(action_protocol_version="dual-inspire-wrist-v1", control_reference="wrist")
    return identity


def check_resume_protocol(checkpoint, robot):
    if is_single_probe(robot) or is_dual_inspire(robot):
        expected = interface_identity(robot)["action_protocol_version"]
        if checkpoint.get("action_protocol_version") != expected:
            raise ValueError("Robot actions changed; resume with the original frozen code")


def model_hand_limits(robot):
    """Return own-body limits for the configured single or dual articulation."""
    if "arms" in robot:
        return {side: arm["hand_limits_rad"] for side, arm in robot["arms"].items()}
    return robot.get("hand_limits_rad")


def model_protocol(robot):
    """Select the protocol from the actual embodiment, never from model output."""
    if is_single_probe(robot):
        return {"probe": True}
    return {"hand_limits": model_hand_limits(robot), "wrist_only": is_dual_inspire(robot)}


def arm_commands(action):
    """Explicit arm targets only; omitted arms retain their last motor targets."""
    if "arms" in action:
        return action["arms"]
    return {
        action.get("arm", "single"): {
            k: action[k] for k in ("arm_delta", "hand_targets", "frame") if k in action
        }
    }


def action_limits(hand_limits=None, *, probe=False, wrist_only=False) -> dict:
    """Motor API limits only; no peripheral geometry or task feedback."""
    if probe:
        return {
            "actions_per_call": [1, MAX_ACTIONS],
            "sequence_seconds_max": MAX_SEQUENCE_SECONDS,
            "sequence_translation_path_length_max_m": MAX_SEQUENCE_TRANSLATION_M,
            "allowed_skills": ["robot_step", "wait", "done"],
            "robot_step": {
                "fields": ["skill", "arm_delta", "seconds"],
                "arm_delta_length": 6,
                "translation_unit": "metre",
                "translation_l2_norm_max": MAX_TRANSLATION_M,
                "rotation_unit": "radian",
                "rotation_l2_norm_max": MAX_ROTATION_RAD,
                "seconds_inclusive": [0.05, 1.0],
            },
            "wait": {"fields": ["skill", "seconds"], "seconds_inclusive": [0.05, 1.0]},
            "done": {"fields": ["skill"], "last_action": True},
        }
    limits = {
        "actions_per_call": [1, MAX_ACTIONS],
        "sequence_seconds_max": MAX_SEQUENCE_SECONDS,
        "sequence_translation_path_length_max_m": MAX_SEQUENCE_TRANSLATION_M,
        "sequence_rule": "Every segment is explicitly chosen by the model; no automatic release or device targeting. done must be last.",
        "allowed_skills": ["robot_step", "wait", "done"],
        "robot_step": {
            "arm_delta_length": 6,
            "translation_unit": "metre",
            "translation_l2_norm_max": MAX_TRANSLATION_M,
            "translation_rule": "sqrt(dx*dx + dy*dy + dz*dz) <= 0.08; not a per-axis bound",
            "rotation_unit": "radian",
            "rotation_l2_norm_max": MAX_ROTATION_RAD,
            "hand_targets_length": len(hand_limits) if hand_limits is not None else 16,
            "hand_targets_unit": "radian",
            "hand_targets_bounds_rad": hand_limits,
            "frame": ["wrist", "tip"],
            "frame_default": "wrist",
            "seconds_inclusive": [0.05, 1.0],
        },
        "wait": {"seconds_inclusive": [0.05, 1.0]},
        "done": {"fields": ["skill"]},
        "illegal_call": "Rejected without executing physics; correct your next call using these limits.",
    }
    if isinstance(hand_limits, dict):
        step = limits["robot_step"]
        step.pop("hand_targets_length")
        step.pop("hand_targets_bounds_rad")
        step.update(
            arm=["left", "right"],
            hand_targets_length_by_arm={
                side: len(bounds) for side, bounds in hand_limits.items()
            },
            hand_targets_bounds_rad_by_arm=hand_limits,
            simultaneous={
                "fields": ["skill", "arms", "seconds"],
                "arms": ["left", "right"],
                "arm_fields": ["arm_delta", "hand_targets", "frame (optional)"],
                "seconds_rule": "One shared duration; both arms advance in the same physics steps.",
            },
            selection_rule="Specify arm for one-arm motion, or arms for explicit simultaneous targets. Omitted arms hold previous targets; selector is mandatory.",
        )
        limits["sequence_rule"] += (
            " Translation path sums both arms; simultaneous duration counts once."
        )
    if wrist_only:
        step = limits["robot_step"]
        step.pop("frame")
        step.pop("frame_default")
        step["control_reference"] = "wrist"
        step["fields_one_arm"] = ["skill", "arm", "arm_delta", "hand_targets", "seconds"]
        step["simultaneous"]["arm_fields"] = ["arm_delta", "hand_targets"]
    return limits


def rejection_feedback(error, response, hand_limits=None, *, probe=False, wrist_only=False) -> dict:
    feedback = {
        "status": "illegal_call",
        "executed": False,
        "error": str(error),
        "rejected_response": response,
        "allowed_actions": action_limits(hand_limits, probe=probe, wrist_only=wrist_only),
    }
    if not probe:
        feedback["request"] = (
            "Correct the invalid call. No action was executed. Inspect the image to choose your next motor action."
        )
    return feedback


def vector(value, length: int, name: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
    ):
        raise ValueError(f"{name} must contain {length} finite numbers")
    return [float(v) for v in value]


LENIENT_PARSE_NOTE = "Leading model text ignored; first JSON plan only"


def _lenient_first_plan(text: str):
    """Extract the first JSON plan object containing an 'actions' list.

    Used only when parse_plan(..., strict=False) is requested. All motor
    validation checks remain identical to strict mode.
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            plan, end = decoder.raw_decode(text, start)
        except ValueError:
            plan = None
        if isinstance(plan, dict) and isinstance(plan.get("actions"), list):
            rest = re.sub(r"^\s*```", "", text[end:])  # closing fence is not prose
            head = re.sub(r"```(?:json)?\s*$", "", text[:start])  # opening fence
            return plan, bool(head.strip()), bool(rest.strip())
        start = text.find("{", start + 1)
    return None


def parse_plan(text: str, *, hand_limits=None, probe=False, wrist_only=False, strict=True) -> dict:
    text = text.strip()
    # Strict path (default paper protocol): reply must start with '{' or a ``` fence.
    strict_text = text
    if strict_text.startswith("```"):
        strict_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", strict_text)
    try:
        plan, end = json.JSONDecoder().raw_decode(strict_text)
        if not isinstance(plan, dict) or not isinstance(plan.get("actions"), list):
            raise ValueError("Expected a JSON plan with motor actions")
        if strict_text[end:].strip():
            plan["parse_note"] = "Trailing model text ignored; first JSON plan only"
    except ValueError:
        if strict:
            raise
        # Optional lenient fallback: accept the first JSON plan object even if
        # preceded by prose, and record parse_note for auditability.
        found = _lenient_first_plan(text)
        if found is None:
            raise
        plan, leading, trailing = found
        if leading:
            plan["parse_note"] = (
                "Leading and trailing model text ignored; first JSON plan only"
                if trailing
                else LENIENT_PARSE_NOTE
            )
        elif trailing:
            plan["parse_note"] = "Trailing model text ignored; first JSON plan only"
    if not 1 <= len(plan["actions"]) <= MAX_ACTIONS:
        raise ValueError("Supply one to eight explicit motor actions")
    seconds = 0.0
    travel = 0.0
    for index, action in enumerate(plan["actions"]):
        validate_action(action, hand_limits, probe=probe, wrist_only=wrist_only)
        if action["skill"] == "done" and index != len(plan["actions"]) - 1:
            raise ValueError("done must be the last action")
        seconds += action.get("seconds", 0.0)
        if action["skill"] == "robot_step":
            travel += sum(
                math.sqrt(sum(v * v for v in command["arm_delta"][:3]))
                for command in arm_commands(action).values()
            )
    if seconds > MAX_SEQUENCE_SECONDS + 1e-9:
        raise ValueError(
            "Motor sequence duration exceeds 2.0 seconds"
            if probe
            else "Motor sequence duration exceeds 2.0 simulation seconds"
        )
    if travel > MAX_SEQUENCE_TRANSLATION_M + 1e-9:
        raise ValueError("Motor sequence translation path exceeds 0.24 m")
    return plan


def validate_action(action, hand_limits=None, *, probe=False, wrist_only=False):
    if not isinstance(action, dict):
        raise ValueError("Expected a motor action object")
    skill = action.get("skill")
    if skill == "robot_step":
        if probe:
            if set(action) != {"skill", "arm_delta", "seconds"}:
                raise ValueError(
                    "robot_step requires exactly skill, arm_delta and seconds"
                )
            delta = vector(action["arm_delta"], 6, "arm_delta")
            if math.sqrt(sum(v * v for v in delta[:3])) > MAX_TRANSLATION_M + 1e-9:
                raise ValueError("Translation vector norm exceeds 0.08 m")
            if math.sqrt(sum(v * v for v in delta[3:])) > MAX_ROTATION_RAD + 1e-9:
                raise ValueError("Rotation vector norm exceeds 0.35 rad")
            action["arm_delta"] = delta
            validate_duration(action, probe=True)
            return
        if isinstance(hand_limits, dict):
            if set(hand_limits) != {"left", "right"}:
                raise ValueError("Dual motor limits require left and right arms")
            if "arms" in action:
                if set(action) != {"skill", "arms", "seconds"}:
                    raise ValueError(
                        "Simultaneous robot_step accepts skill, arms and seconds only"
                    )
                commands = action["arms"]
                if (
                    not isinstance(commands, dict)
                    or not commands
                    or set(commands) - set(hand_limits)
                ):
                    raise ValueError(
                        "arms must contain explicit left and/or right commands"
                    )
                for side, command in commands.items():
                    if not isinstance(command, dict) or set(command) - {
                        "arm_delta",
                        "hand_targets",
                        "frame",
                    }:
                        raise ValueError(
                            "Arm commands accept arm_delta, hand_targets and optional frame"
                        )
                    validated = {
                        "skill": "robot_step",
                        "seconds": action["seconds"],
                        **command,
                    }
                    validate_action(validated, hand_limits[side], wrist_only=wrist_only)
                    command.update(
                        {
                            k: validated[k]
                            for k in ("arm_delta", "hand_targets", "frame")
                            if k in validated
                        }
                    )
            else:
                if (
                    not isinstance(action.get("arm"), str)
                    or action["arm"] not in hand_limits
                ):
                    raise ValueError(
                        "Dual robot_step requires arm: left/right or an arms mapping"
                    )
                validated = {k: v for k, v in action.items() if k != "arm"}
                validate_action(validated, hand_limits[action["arm"]], wrist_only=wrist_only)
                action.update(validated)
            return
        required = {"skill", "arm_delta", "hand_targets", "seconds"}
        if not required <= set(action) or set(action) - required - {"frame"}:
            raise ValueError("robot_step accepts motor targets only")
        if wrist_only and "frame" in action:
            raise ValueError("This robot uses a fixed wrist reference; omit frame")
        if action.get("frame", "wrist") not in {"wrist", "tip"}:
            raise ValueError("frame must be wrist or tip")
        delta = vector(action["arm_delta"], 6, "arm_delta")
        hand_dofs = len(hand_limits) if hand_limits is not None else 16
        hand = vector(action["hand_targets"], hand_dofs, "hand_targets")
        translation_norm = math.sqrt(sum(v * v for v in delta[:3]))
        if translation_norm > MAX_TRANSLATION_M + 1e-9:
            raise ValueError(
                f"Translation norm exceeds 0.08 m: supplied norm={translation_norm:.6f} m. "
                "The limit applies to sqrt(dx*dx + dy*dy + dz*dz), not each axis separately."
            )
        rotation_norm = math.sqrt(sum(v * v for v in delta[3:]))
        if rotation_norm > MAX_ROTATION_RAD + 1e-9:
            raise ValueError(
                f"Rotation-vector norm exceeds 0.35 rad: supplied norm={rotation_norm:.6f} rad"
            )
        if any(abs(v) > 3 for v in hand):
            raise ValueError("Hand target exceeds broad 3 rad motor bound")
        if hand_limits is not None:
            for index, (value, bounds) in enumerate(
                zip(hand, hand_limits, strict=True)
            ):
                if not bounds[0] - 1e-6 <= value <= bounds[1] + 1e-6:
                    raise ValueError(
                        f"hand_targets[{index}]={value:.6f} rad is outside "
                        f"[{bounds[0]:.6f}, {bounds[1]:.6f}] rad"
                    )
        action["arm_delta"], action["hand_targets"] = delta, hand
    elif skill == "wait":
        if set(action) != {"skill", "seconds"}:
            raise ValueError("wait accepts seconds only")
    elif skill == "done":
        if set(action) != {"skill"}:
            raise ValueError("done accepts no targets")
        return
    else:
        raise ValueError(
            "Only robot_step, wait and done are supported; no device skills"
        )
    validate_duration(action)


def validate_duration(action, *, probe=False):
    seconds = action.get("seconds")
    if (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not 0.05 <= seconds <= 1
    ):
        raise ValueError(
            "Motor duration must be 0.05 to 1 second"
            if probe
            else "Motor duration must be 0.05 to 1 simulation second"
        )
