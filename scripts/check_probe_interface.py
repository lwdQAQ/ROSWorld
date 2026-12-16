"""Offline protocol, request-boundary and motor-routing checks; no VM or model calls."""

# Local entry point: resolve repository modules before importing them.
# ruff: noqa: E402

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "PeripheralSim"), str(ROOT), str(ROOT / "OSWorld")]

from motor_prompt import interface_identity, system_prompt
from probe_interface import (
    EXAMPLES,
    VERSION,
    check_resume_protocol,
    is_single_probe,
    model_state,
)
from probe_interface import (
    system_prompt as probe_prompt,
)
from robot_protocol import (
    IllegalMotorCall,
    action_limits,
    model_protocol,
    parse_plan,
    rejection_feedback,
)

from generation.config import load_embodiment

PROFILES = (
    "franka_probe",
    "franka_inspire",
    "dual_franka_probe",
    "dual_franka_inspire",
)


def sensor(config):
    if config["backend"] == "dual_franka":
        return {
            "backend": "dual_franka",
            "arms": {s: sensor(a) for s, a in config["arms"].items()},
        }
    names = config.get("hand_joint_names", [])
    metadata = (
        json.loads(Path(config["hand_metadata_path"]).read_text()) if names else {}
    )
    return {
        "backend": config["backend"],
        "fingertip_tool": config["fingertip_tool"],
        "fingertip_position_m": [0.42, -0.2, 0.08],
        "fingertip_quaternion_xyzw": [0, 0, 0, 1],
        "fingertip_contact_force_N": [1, 2, 3],
        "wrist_position_m": [0.42, -0.2, 0.255],
        "wrist_quaternion_xyzw": [0, 0, 0, 1],
        "arm_positions_rad": config["reset_arm_rad"],
        "hand_joint_names": names,
        "hand_target_rad": config.get("reset_hand_rad", []),
        "hand_positions_rad": config.get("reset_hand_rad", []),
        "hand_limits_rad": [metadata["joint_limits_rad"][n] for n in names],
        "hand_contact_forces_N": {"probe": [1, 2, 3]},
        "fingers": {"probe": {"contact_force_N": [1, 2, 3]}},
        "self_collisions": config["self_collisions"],
    }


def movement(**changes):
    return {
        "skill": "robot_step",
        "arm_delta": [0.01, 0, 0, 0, 0, 0],
        "seconds": 0.2,
        **changes,
    }


class ProbeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robots = {
            p: sensor(load_embodiment(ROOT / "configs/common" / (p + ".yaml"))["robot"])
            for p in PROFILES
        }

    def test_profile_selection_and_legacy_actions(self):
        for name, robot in self.robots.items():
            with self.subTest(profile=name):
                self.assertEqual(is_single_probe(robot), name == "franka_probe")
                identity = interface_identity(robot)
                if name == "franka_probe":
                    self.assertEqual(identity["action_protocol_version"], VERSION)
                    self.assertEqual(system_prompt(robot), probe_prompt())
                    self.assertEqual(system_prompt(robot, stage1=True), probe_prompt())
                    continue
                if name == "dual_franka_inspire":
                    self.assertEqual(
                        identity["action_protocol_version"], "dual-inspire-wrist-v1"
                    )
                    action = {
                        "skill": "robot_step",
                        "seconds": 0.2,
                        "arms": {
                            s: {
                                "arm_delta": [0, 0, 0.01, 0, 0, 0],
                                "hand_targets": a["hand_target_rad"],
                            }
                            for s, a in robot["arms"].items()
                        },
                    }
                    parsed = parse_plan(
                        json.dumps({"actions": [action]}), **model_protocol(robot)
                    )
                    self.assertEqual(parsed["actions"][0], action)
                    self.assertIn(
                        "hand_targets", json.dumps(action_limits(**model_protocol(robot)))
                    )
                    continue
                self.assertEqual(
                    identity["action_protocol_version"], "generic-motor-v2"
                )
                if "arms" in robot:
                    action = {
                        "skill": "robot_step",
                        "seconds": 0.2,
                        "arms": {
                            s: {
                                "frame": "wrist",
                                "arm_delta": [0, 0, 0.01, 0, 0, 0],
                                "hand_targets": a["hand_target_rad"],
                            }
                            for s, a in robot["arms"].items()
                        },
                    }
                else:
                    action = movement(
                        frame="wrist", hand_targets=robot["hand_target_rad"]
                    )
                parsed = parse_plan(
                    json.dumps({"actions": [action]}), **model_protocol(robot)
                )
                self.assertEqual(parsed["actions"][0], action)
                self.assertIn(
                    "hand_targets", json.dumps(action_limits(**model_protocol(robot)))
                )

    def test_final_prompt_and_document(self):
        for language in ["en", "zh"]:
            text = probe_prompt(language)
            for obsolete in [
                "hand_targets",
                "frame",
                "wrist",
                "simulation",
                "150",
                "仿真",
                "腕部",
            ]:
                self.assertNotIn(obsolete, text)
            doc = (ROOT / "docs/SINGLE_ARM_PROBE_TIP_V1.md").read_text()
            self.assertIn(text.rstrip(), doc)
        self.assertIn(
            "physical interaction with the keyboard\nand mouse on the desk",
            probe_prompt(),
        )
        self.assertIn("通过与桌面上的键盘和鼠标进行物理交互", probe_prompt("zh"))
        for example in EXAMPLES:
            plan = parse_plan(json.dumps(example), probe=True)
            for action in plan["actions"]:
                self.assertEqual(set(action), {"skill", "arm_delta", "seconds"})

    def test_limits_and_rejected_legacy_fields(self):
        accepted = {
            "actions": [
                movement(arm_delta=[0.08, 0, 0, 0.35, 0, 0], seconds=1),
                {"skill": "wait", "seconds": 1},
            ]
        }
        parse_plan(json.dumps(accepted), probe=True)
        for field, value in [
            ("frame", "tip"),
            ("frame", "wrist"),
            ("hand_targets", []),
            ("arm", "right"),
            ("arms", {}),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                parse_plan(
                    json.dumps({"actions": [movement(**{field: value})]}), probe=True
                )
        invalid = [
            [movement(arm_delta=[0.08, 0.04, 0, 0, 0, 0])],
            [movement(arm_delta=[0, 0, 0, 0.3, 0.3, 0])],
            [movement(arm_delta=[float("nan"), 0, 0, 0, 0, 0])],
            [movement(seconds=0.01)],
            [movement(seconds=True)],
            [
                movement(seconds=1),
                movement(seconds=1),
                {"skill": "wait", "seconds": 0.05},
            ],
            [movement(arm_delta=[0.08, 0, 0, 0, 0, 0]) for _ in range(4)],
            [movement(seconds=0.05) for _ in range(9)],
            [{"skill": "done"}, movement()],
        ]
        for actions in invalid:
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                parse_plan(json.dumps({"actions": actions}), probe=True)
        feedback = rejection_feedback(ValueError("invalid"), "bad response", probe=True)
        schema = json.dumps(feedback["allowed_actions"])
        self.assertNotIn("frame", schema)
        self.assertNotIn("hand_targets", schema)

    def test_request_boundary_and_max_effort(self):
        from PIL import Image
        from robot_agent import RobotAgent, model_numbers

        robot = self.robots["franka_probe"]
        for api_format in ["responses", "chat_completions"]:
            with (
                self.subTest(api_format=api_format),
                tempfile.TemporaryDirectory() as folder,
            ):
                output = Path(folder)
                image = output / "camera.png"
                Image.new("RGB", (2, 2)).save(image)
                captured = []

                def responses(base, headers, payload):
                    captured.append(payload)
                    return json.dumps(EXAMPLES[1])

                def chat(url, headers, payload):
                    captured.append(payload)
                    return SimpleNamespace(
                        raise_for_status=lambda: None,
                        json=lambda: {
                            "choices": [
                                {"message": {"content": json.dumps(EXAMPLES[1])}}
                            ]
                        },
                    )

                settings = {
                    "OPENAI_API_KEY": "offline-placeholder",
                    "OPENAI_BASE_URL": "https://offline.invalid",
                    "OSWORLD_API_FORMAT": api_format,
                    "ROSWORLD_REASONING_EFFORT": "max",
                    "ROSWORLD_API_IMAGE_FORMAT": "png",
                    "ROSWORLD_COMPACT_API_TRACE": "0",
                }
                with (
                    patch.dict(os.environ, settings),
                    patch(
                        "requests.sessions.Session.send",
                        side_effect=AssertionError(
                            "Network access during offline check"
                        ),
                    ),
                    patch("mm_agents.openai_responses.call_responses", responses),
                    patch("mm_agents.api_trace.post_json", chat),
                ):
                    agent = RobotAgent("offline-model", output)
                    agent.record(movement(), {"executed": True, "robot": robot})
                    original_history = copy.deepcopy(agent.history)
                    plan = agent.predict(
                        "Complete the task",
                        image,
                        robot,
                        {"role": "workstation"},
                        image,
                        {},
                    )
                    self.assertEqual(plan, EXAMPLES[1])
                    payload = captured[0]
                    content = payload["messages"][1]["content"]
                    public = json.loads(content[0]["text"])
                    public_text = json.dumps(public)
                    for obsolete in [
                        "hand_targets",
                        "hand_joint_order",
                        "hand_limits_rad",
                        "wrist",
                        '"frame"',
                        '"fingers"',
                    ]:
                        self.assertNotIn(obsolete, public_text)
                    self.assertEqual(
                        public["robot_proprioception"],
                        model_numbers(model_state(robot)),
                    )
                    self.assertEqual(content[1]["text"], "Image 1: Eye.")
                    self.assertEqual(content[3]["text"], "Image 2: Top.")
                    self.assertEqual(len(public["history"]), len(original_history))
                    self.assertEqual(agent.history, [])
                    effort = (
                        payload["reasoning"]["effort"]
                        if api_format == "responses"
                        else payload["reasoning_effort"]
                    )
                    self.assertEqual(effort, "max")
                    saved = json.loads((output / "model_interface.json").read_text())
                    self.assertEqual(saved["action_protocol_version"], VERSION)
                    self.assertEqual(
                        saved["system_prompt_sha256"],
                        hashlib.sha256(
                            (output / "system_prompt.txt").read_bytes()
                        ).hexdigest(),
                    )
                    bad = json.dumps({"actions": [movement(frame="wrist")]})
                    if api_format == "responses":
                        target = "mm_agents.openai_responses.call_responses"
                        reply = bad
                    else:
                        target = "mm_agents.api_trace.post_json"
                        reply = SimpleNamespace(
                            raise_for_status=lambda: None,
                            json=lambda: {"choices": [{"message": {"content": bad}}]},
                        )
                    with (
                        patch(target, return_value=reply),
                        self.assertRaises(IllegalMotorCall),
                    ):
                        agent.predict("Complete the task", image, robot, {}, image, {})

    def test_probe_controller_routes_to_tip_and_rebases(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        # Execute the real environment dispatch method without constructing Isaac.
        tree = ast.parse((ROOT / "PeripheralSim/robot_env.py").read_text())
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "RobotEnvironment"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "robot_step"
        )
        ns = {"json": json, "np": np}
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), "robot_env.py", "exec"),
            ns,
        )

        class Control:
            def __init__(self):
                self.position = np.array([0.42, -0.2, 0.08])
                self.rotation = Rotation.from_rotvec([0, 0, 0.3]).as_matrix()
                self.targets = []

            def tip_pose(self):
                return self.position.copy(), self.rotation.copy()

            def wrist_pose(self):
                raise AssertionError("Probe routed to wrist")

            def set_target(self, position, rotation):
                self.targets.append((position.copy(), rotation.copy()))
                self.position, self.rotation = position, rotation

        control = Control()
        durations = []
        env = SimpleNamespace(
            is_dual=False,
            config={"backend": "franka_probe"},
            control=control,
            advance=durations.append,
            proprioception=lambda: self.robots["franka_probe"],
        )
        start, rotation = control.tip_pose()
        action = movement(arm_delta=[0.01, 0.02, 0, 0.2, 0, 0])
        result = ns["robot_step"](env, action)
        self.assertTrue(result["executed"])
        np.testing.assert_allclose(control.position, start + [0.01, 0.02, 0])
        np.testing.assert_allclose(
            control.rotation, Rotation.from_rotvec([0.2, 0, 0]).as_matrix() @ rotation
        )
        self.assertEqual(len(control.targets), 6)
        self.assertAlmostEqual(sum(durations), 0.2)
        second_start = control.position.copy()
        ns["robot_step"](env, movement())
        np.testing.assert_allclose(control.position, second_start + [0.01, 0, 0])
        count = len(control.targets)
        with self.assertRaises(ValueError):
            ns["robot_step"](env, movement(frame="wrist"))
        self.assertEqual(len(control.targets), count)

    def test_resume_protocol_identity(self):
        robot = self.robots["franka_probe"]
        for checkpoint in [{}, {"action_protocol_version": "generic-motor-v2"}]:
            with self.assertRaises(ValueError):
                check_resume_protocol(checkpoint, robot)
        check_resume_protocol({"action_protocol_version": VERSION}, robot)
        check_resume_protocol({}, self.robots["dual_franka_probe"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
