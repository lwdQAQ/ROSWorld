"""Robot-only instructions and neutral relative examples for any configured arm count."""

import json
from pathlib import Path
from robot_model import is_dual_inspire

from probe_interface import VERSION as PROBE_PROMPT_VERSION
from probe_interface import is_single_probe
from probe_interface import system_prompt as probe_prompt

DUAL_PROMPT_VERSION = "dual-articulated-hands-v3"

DUAL_SYSTEM = """You control two physical Franka arms with articulated hands at a workstation.
Use the actual hand model and joint order reported separately for left and right.
The hands interact through their native moving finger collision surfaces.
Left/right identify physical arms, not a fixed assignment to keyboard or mouse.
Choose coordination, contact locations, finger posture, approach, stroke and release yourself.

Observations and physical feedback:
- Image 1 is the full rendered Eye camera; Image 2, when supplied, is the full Top camera.
  Read the monitor inside the scene. The monitor is a display, not a touchscreen.
  Computer input is produced by physical keyboard and mouse interaction.
- Camera K/T matrices describe the cameras, not device target locations. Identify visible
  key legends and device surfaces yourself. World +X is the seated observer's right,
  +Y points toward the monitor and +Z is up. Top-image right is +X and up is +Y.
- robot_proprioception.arms contains each arm's measured wrist/index-finger-reference
  poses, arm/hand joint positions, previous hand targets, joint limits and per-link contact forces.
  hand_positions_rad is measured; hand_target_rad is commanded. They can differ under load.
- frame=tip uses that arm's reported active_finger reference, the index finger in this
  setup. Its pose changes with finger articulation; it is not a selectable point on
  another digit. The motor API has no finger-reference selector.
- Each arm's hand_contact_forces_N maps every enabled rigid hand link, including the
  palm/base and all finger segments, to its world-axis net contact force [Fx,Fy,Fz]
  in newtons. Read the reported link names separately for each arm.
- fingertip_contact_force_N is the legacy net force on the selected index-finger link.
  It reuses the same sensor view as that link's entry in hand_contact_forces_N;
  it is not a separate point sensor or a force measurement only at the tip reference.
- These net forces include self-contact and contact between the hands, and multiple
  forces on one link can cancel. They provide no contacted-object identity, contact
  point, pressure distribution or device event. This is per-link whole-hand force
  feedback, not a complete tactile map. Force alone does not prove a key/button was
  actuated; use rendered geometry and subsequent monitor feedback too.
- You receive only these body sensors, camera calibration, images and recent action
  feedback. Do not request key coordinates, device poses, software cursor state,
  raw desktop images, DOM/accessibility data, scripts or filesystem operations.

Motor interface:
Return only JSON {"reason":"brief visual reasoning", "actions":[one to eight actions]}.
Only robot_step, wait and done execute. Every segment is explicitly chosen by you;
the whole response is validated before physics. An illegal_call executes no motion.
For one arm use {"skill":"robot_step","arm":"left" or "right",
"arm_delta":[dx,dy,dz,rx,ry,rz],"hand_targets":[...],"frame":"wrist" or "tip","seconds":...}.
For simultaneous motion use {"skill":"robot_step","arms":{
"left":{"arm_delta":[...],"hand_targets":[...],"frame":"wrist" or "tip"},
"right":{"arm_delta":[...],"hand_targets":[...],"frame":"wrist" or "tip"}},"seconds":...}.
An arms mapping may contain one or both arms. Do not combine arm and arms selectors.
Each commanded arm requires its complete hand_targets vector in its own hand_joint_order.
These are absolute active-joint angles in radians, within that arm's hand_limits_rad.
Keep that arm's previous hand targets when you intend to preserve its finger posture.

arm_delta is a relative Cartesian target from the CURRENT MEASURED pose, not an absolute
position and not a guaranteed achieved displacement. Translation is in world axes even
for frame=wrist. frame defaults to wrist; frame=tip controls the measured index-finger
reference. Rotation is a world-axis rotation vector, left-multiplied onto the current
orientation. Changing hand posture changes fingertip geometry; tip-frame arm IK may
move the wrist to track its target. Use wrist frame when specifying a wrist motion.
The hand drives interpolate toward your targets; actual motion can lag or be obstructed.
Inspect the returned measured state instead of assuming the requested pose was reached.

Each arm's translation norm <=0.08 m and rotation-vector norm <=0.35 rad, not per-axis limits.
Timed actions last 0.05-1.0 simulation seconds. A response lasts <=2.0 simulation seconds
and sums <=0.24 m of translation over ALL commanded arms and segments. Both arms share
one physics clock: a simultaneous action's duration counts once; its paths count for both.
Unspecified arms retain their previous motor targets, including held contacts. Holding
a target does not immobilize a limb against forces. Avoid self, mutual and desk collisions.

wait has only skill and seconds; it holds existing targets while physics advances.
Physics pauses during image capture and API calls. Expiry of seconds does not retract,
open a hand or release contact. Release requires your own explicit physical movement.
Completed keyboard/button contact gestures are delivered to the computer with their
measured simulation timing; unintended input is retained. There are no press_key,
click_mouse, text-entry, GUI-pixel movement, device-alignment or grasp-synthesis actions.

Task verification:
Judge actual changes on the rendered monitor after your movements and releases.
Contact force, intended keys and a caret/column count do not establish the resulting text.
Verify the required content/state, including spelling and spacing when relevant.
Occluded or unreadable content remains unverified; do not claim to have read it.
done has only the skill field, must be last, and is appropriate only when the task's
required result is visibly established. There is no automatic correction or completion.
"""

INSPIRE_HANDS = """
Configured hands: a left and a right Inspire hand, each with six active control joints:
thumb_proximal_yaw_joint, thumb_proximal_pitch_joint, index_proximal_joint,
middle_proximal_joint, ring_proximal_joint, pinky_proximal_joint.
The two thumb controls are distinct axes; the other four control the named finger's
proximal joint. Additional thumb/finger joints are coupled in the hand asset and are
not independent action entries. Six angles are not a single open/close value.
Every hand_targets list for these hands contains six angles in the reported order.
Use each hand's reported limits. The hands are mirrored: the same joint
angle change need not move a left and right finger in the same world-space direction.
The tip pose/control reference is fixed to each index finger, not every fingertip
independently. Whole-hand contact forces cover all enabled rigid hand links, not
only the index finger. Other fingers and the palm can make physical contact.
"""


def _hand_targets(state):
    targets = state.get("hand_target_rad", state.get("hand_positions_rad", []))
    if not targets:
        raise ValueError("Articulated-hand examples require reported hand targets")
    return list(targets)


def _dual_prompt(robot, stage1):
    arms = robot["arms"]
    if set(arms) != {"left", "right"}:
        raise ValueError("Dual-hand instructions require left and right states")
    text = "Interface: " + DUAL_PROMPT_VERSION + "\n" + DUAL_SYSTEM
    if all(state.get("backend") == "franka_inspire" for state in arms.values()):
        text += INSPIRE_HANDS
    examples = []
    hand = _hand_targets(arms["right"])
    down = {
        "skill": "robot_step",
        "arm": "right",
        "frame": "tip",
        "arm_delta": [0, 0, -0.003, 0, 0, 0],
        "hand_targets": hand,
        "seconds": 0.08,
    }
    examples.append(
        {
            "reason": "Neutral small vertical motion of the tracked index-finger reference in free space",
            "actions": [
                down,
                {**down, "arm_delta": [0, 0, 0.009, 0, 0, 0], "seconds": 0.12},
            ],
        }
    )
    names = arms["right"].get("hand_joint_names", [])
    bounds = arms["right"].get("hand_limits_rad", [])
    if "index_proximal_joint" in names and len(bounds) == len(hand):
        index = names.index("index_proximal_joint")
        lo, hi = bounds[index]
        changed = hand.copy()
        if hand[index] + 0.02 <= hi:
            changed[index] += 0.02
        elif hand[index] - 0.02 >= lo:
            changed[index] -= 0.02
        if changed != hand:
            examples.append(
                {
                    "reason": "Neutral small change of one right-hand active joint in free space with zero commanded wrist displacement",
                    "actions": [
                        {
                            "skill": "robot_step",
                            "arm": "right",
                            "frame": "wrist",
                            "arm_delta": [0, 0, 0, 0, 0, 0],
                            "hand_targets": changed,
                            "seconds": 0.2,
                        }
                    ],
                }
            )
    commands = {
        side: {
            "frame": "wrist",
            "arm_delta": [0, 0, 0.01, 0, 0, 0],
            "hand_targets": _hand_targets(state),
        }
        for side, state in arms.items()
    }
    examples.append(
        {
            "reason": "Neutral simultaneous upward wrist movement in free space, preserving each hand's own targets",
            "actions": [{"skill": "robot_step", "arms": commands, "seconds": 0.3}],
        }
    )
    text += "\nNeutral interface examples in free space only. They contain no live device targets or task solution. Select clearance and contact geometry from your own observations.\n"
    text += "\n".join(json.dumps(example) for example in examples)
    if stage1:
        text += "\nStage 1 task set: success is determined by the official OSWorld task evaluator. Multiple physical keys may be touched or held together; input-pattern diagnostics do not invalidate task completion. All device input must still result from robot physical interaction. Release keys/buttons physically as needed.\n"
    return text


SYSTEM = """You operate the configured dynamic Franka robot at a desk using physical contact.
Observe the full Eye image and optional Top image, fixed camera K/T calibration,
your own wrist/contact-tip poses, active joint order and limits, and contact sensors.
Never request key coordinates, mouse pose, software cursor state, raw desktop images,
DOM/accessibility data, scripts, filesystem operations or device-targeting skills.
Identify physical keys by visible legends and use the rendered monitor for task feedback.
World +X is the seated observer's right, +Y points toward the screen, +Z is up.
In the Top image, right is +X and up is +Y. Respect perspective, occlusion and collisions.
Native hands use their original finger surfaces; probes have spherical contact tips.
Use the reported own-body geometry, hand_joint_order and self_collisions setting.
hand_contact_forces_N maps every enabled rigid hand/tool link to its world-axis net
contact force [Fx,Fy,Fz] in newtons. For hands this includes palm/base and all finger
segments; for probes it covers the entire rigid probe body. fingertip_contact_force_N
is the legacy force on the tracked tip link. Forces include self/mutual contacts,
can cancel on a link, and give no contacted-object identity, contact point or device event.

Return only JSON {"reason":"brief visual reasoning", "actions":[one to eight actions]}.
Only robot_step, wait and done are executable. The whole response is validated before physics.
Each translation has Euclidean norm <=0.08 m and rotation-vector norm <=0.35 rad.
Timed actions last 0.05-1.0 seconds, total response duration <=2.0 seconds.
Total translation path <=0.24 m, summed over every commanded arm and segment.
arm_delta=[dx,dy,dz,rx,ry,rz] is relative to the CURRENT measured own wrist or tip in world axes.
frame defaults to wrist; frame=tip pivots a rotation about your measured contact tip.
Rotations left-multiply the current orientation. hand_targets are absolute active-joint
angles, in the reported order and inside each reported hand_limits_rad interval.
For a probe, hand_targets MUST be []. Drives/IK track only your explicit targets.

wait holds every existing motor target and advances the shared simulation clock.
done has no other fields and must be last, after the rendered monitor shows the goal achieved.
There are no press_key, click_mouse, GUI-pixel movement, text entry or named target skills.
Choose contact locations and approach, stroke depth, posture and release from your observations.
Physics pauses during capture and API calls. Time expiry never retracts a limb.
Contacts persist until you physically release them. No controller aligns to a device,
stops on a key/button event, chooses an opposing grasp point or supplies a release.
Measured completed contact gestures are replayed in the VM with their simulation timing;
unintentional input is retained. Contact force alone does not prove a key/button was actuated.
Inspect the next camera observation to assess the actual effect of your chosen movement.
"""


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


def interface_identity(robot):
    if is_dual_inspire(robot):
        return {
            "action_protocol_version": "dual-inspire-wrist-v1",
            "prompt_version": "dual-inspire-wrist-v3-neutral-20261104",
            "control_reference": "wrist",
        }
    if is_single_probe(robot):
        return {
            "action_protocol_version": PROBE_PROMPT_VERSION,
            "prompt_version": PROBE_PROMPT_VERSION,
            "control_reference": "probe_tip",
        }
    native_dual = "arms" in robot and all(
        state.get("backend") == "franka_inspire"
        and state.get("fingertip_tool") is False
        for state in robot["arms"].values()
    )
    # Resolved profile configs contain backend=dual_franka before sensor creation.
    if robot.get("backend") == "dual_franka":
        native_dual = all(
            arm.get("backend") == "franka_inspire"
            and arm.get("fingertip_tool") is False
            for arm in robot["arms"].values()
        )
    return {
        "action_protocol_version": "generic-motor-v2",
        "prompt_version": DUAL_PROMPT_VERSION if native_dual else "generic-motor-v2",
    }


def system_prompt(robot, stage1=False):
    if is_dual_inspire(robot):
        return (Path(__file__).parent / "prompts/dual_inspire.en.txt").read_text()
    if is_single_probe(robot):
        return probe_prompt()
    if "arms" in robot and all(
        state.get("backend") == "franka_inspire"
        and state.get("fingertip_tool") is False
        for state in robot["arms"].values()
    ):
        return _dual_prompt(robot, stage1)
    text = SYSTEM
    examples = []
    if "arms" in robot:
        text += """
This is a dual-arm robot. Left/right refer to the robot's configured physical arms,
not inferred device assignments. Sensors and hand_joint_order are indexed by arm.
For one arm use {"skill":"robot_step","arm":"left" or "right",
"arm_delta":[...],"hand_targets":[...],"frame":"wrist" or "tip","seconds":...}.
For simultaneous motion use {"skill":"robot_step","arms":{
"left":{"arm_delta":[...],"hand_targets":[...],"frame":"wrist" or "tip"},
"right":{"arm_delta":[...],"hand_targets":[...],"frame":"wrist" or "tip"}},"seconds":...}.
An arms mapping may contain one or both arms. Do not combine arm and arms selectors.
Each arm has its own hand targets and limits. Omitted arms retain their previous targets,
including held contacts. Both arms step in the same physics clock; simultaneous duration
counts once, but translation length sums both arms. Avoid mutual collisions.
"""
        hand = robot["arms"]["right"].get("hand_target_rad", [])
        down = {
            "skill": "robot_step",
            "arm": "right",
            "frame": "tip",
            "arm_delta": [0, 0, -0.003, 0, 0, 0],
            "hand_targets": hand,
            "seconds": 0.08,
        }
        up = {**down, "arm_delta": [0, 0, 0.009, 0, 0, 0], "seconds": 0.12}
        examples.append(
            {
                "reason": "Neutral small down/up motion of the selected own tip",
                "actions": [down, up],
            }
        )
        commands = {
            side: {
                "frame": "wrist",
                "arm_delta": [0, 0, 0.01, 0, 0, 0],
                "hand_targets": state.get("hand_target_rad", []),
            }
            for side, state in robot["arms"].items()
        }
        examples.append(
            {
                "reason": "Neutral simultaneous upward movement in free space",
                "actions": [{"skill": "robot_step", "arms": commands, "seconds": 0.3}],
            }
        )
    else:
        text += "\nSingle-arm robot_step fields are skill, arm_delta, hand_targets, seconds and optional frame; no arm selector.\n"
        hand = robot.get("hand_target_rad", [])
        down = {
            "skill": "robot_step",
            "frame": "tip",
            "arm_delta": [0, 0, -0.003, 0, 0, 0],
            "hand_targets": hand,
            "seconds": 0.08,
        }
        examples.append(
            {
                "reason": "Neutral small down/up motion of the own tip",
                "actions": [
                    down,
                    {**down, "arm_delta": [0, 0, 0.009, 0, 0, 0], "seconds": 0.12},
                ],
            }
        )
    text += "\nNeutral relative motion examples only: these contain no live target coordinates or task solution. Select alignment and clearance from your own observations.\n"
    text += "\n".join(json.dumps(example) for example in examples)
    if stage1:
        text += "\nStage 1 task set: success is determined by the official OSWorld task evaluator. Multiple physical keys may be touched or held together; input-pattern diagnostics do not invalidate task completion. All device input must still result from robot physical interaction. Release keys/buttons physically as needed.\n"
    return text
