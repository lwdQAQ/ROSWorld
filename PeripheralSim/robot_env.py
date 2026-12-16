"""Dynamic arm/hand environment; device events are sampled only after PhysX steps."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import numpy as np
from articulation_state import drive_state, restore_joint_state
from keyboard import Keyboard, KeyEvent
from mouse import Mouse, rotation_matrix
from robot_control import ArmHandController
from robot_arms import controller_step, trajectory_arms, checkpoint_arms
from robot_contact import create_hand_contact_views, hand_contact_forces
from robot_scene import (
    ROOT,
    build_robot_scene,
)


class RobotEnvironment:
    def __init__(
        self,
        app,
        output: Path,
        bridge=None,
        config=None,
        episode_id="robot-osworld",
        resume_state=None,
    ) -> None:
        import omni.usd
        from omni.isaac.core import World
        from omni.isaac.core.articulations import ArticulationView
        from omni.isaac.core.prims import RigidPrimView
        from omni.isaac.sensor import Camera

        self.app, self.output, self.bridge = app, output, bridge
        self.settings = config or {}
        self.is_dual = self.settings.get("robot", {}).get("backend") == "dual_franka"
        self.skill_settings = self.settings.get("skills", {})
        scene_settings = self.settings.get("scene", {})
        self.physics_hz = scene_settings.get("physics_hz", 480)
        self.render_hz = scene_settings.get("render_hz", 60)
        self.physics_dt = 1 / self.physics_hz
        self.frame_callback = None
        output.mkdir(parents=True, exist_ok=True)
        scene_path = output / "scene.usda"
        self.config = build_robot_scene(scene_path, self.settings)
        omni.usd.get_context().open_stage(str(scene_path))
        for _ in range(5):
            app.update()
        self.stage = omni.usd.get_context().get_stage()
        self.world = World(
            physics_dt=self.physics_dt,
            rendering_dt=1 / self.render_hz,
            stage_units_in_meters=1,
        )
        self.arm_infos = self.config["robots"]
        self.primary_arm = "right" if self.is_dual else "single"
        self.arm_settings = (
            self.settings["robot"]["arms"]
            if self.is_dual
            else {"single": self.settings.get("robot", {})}
        )
        self.robots = {
            side: self.world.scene.add(
                ArticulationView(
                    prim_paths_expr=info["path"],
                    name="robot_" + side,
                    reset_xform_properties=False,
                )
            )
            for side, info in self.arm_infos.items()
        }
        self.robot = self.robots[self.primary_arm]
        # Keep private legacy/audit aliases on the right. Public dual observations use both arms.
        primary_backend = self.config["backend"]
        self.config.update(self.arm_infos[self.primary_arm])
        self.config["backend"] = primary_backend
        self.keys = self.world.scene.add(
            ArticulationView(
                prim_paths_expr="/World/Keyboard",
                name="keys",
                reset_xform_properties=False,
            )
        )
        self.mouse_joints = self.world.scene.add(
            ArticulationView(
                prim_paths_expr="/World/Mouse",
                name="mouse",
                reset_xform_properties=False,
            )
        )
        # Contact schemas must be authored before starting physics/tensor views.
        self.is_natural = False
        filters = (
            {
                "contact_filter_prim_paths_expr": [
                    "/World/Mouse/Body",
                    "/World/Mouse/LeftButton",
                    "/World/Mouse/RightButton",
                ]
            }
            if self.is_natural
            else {}
        )
        self.tip = RigidPrimView(
            prim_paths_expr=self.config["tip_link"],
            name="tip",
            reset_xform_properties=False,
            track_contact_forces=True,
            **filters,
        )
        self.is_probe = self.arm_infos[self.primary_arm]["backend"] == "franka_probe"
        self.finger_views = {"probe" if self.is_probe else "index": self.tip}
        self.mouse_body = RigidPrimView(
            prim_paths_expr="/World/Mouse/Body",
            name="mouse_body",
            reset_xform_properties=False,
        )
        self.wrist = RigidPrimView(
            prim_paths_expr=self.arm_infos[self.primary_arm]["path"] + "/panda_link8",
            name="wrist",
            reset_xform_properties=False,
        )
        self.tips = {self.primary_arm: self.tip}
        self.wrists = {self.primary_arm: self.wrist}
        for side, info in self.arm_infos.items():
            if side == self.primary_arm:
                continue
            self.tips[side] = RigidPrimView(
                prim_paths_expr=info["tip_link"],
                name=side + "_tip",
                reset_xform_properties=False,
                track_contact_forces=True,
            )
            self.wrists[side] = RigidPrimView(
                prim_paths_expr=info["path"] + "/panda_link8",
                name=side + "_wrist",
                reset_xform_properties=False,
            )
        self.hand_contact_views = create_hand_contact_views(
            self.stage, self.arm_infos, self.tips, RigidPrimView
        )
        self.world.reset()
        for side, view in self.robots.items():
            info = self.arm_infos[side]
            expected_dofs = len(info["arm_joint_names"]) + len(
                info.get("all_hand_joint_names", info["hand_joint_names"])
            )
            if view.num_dof != expected_dofs:
                raise RuntimeError(
                    f"{side}: expected {expected_dofs} joints, got {view.num_dof}"
                )
        for side in self.robots:
            if side != self.primary_arm:
                self.tips[side].initialize()
                self.wrists[side].initialize()
        for view in self.finger_views.values():
            view.initialize()
        for side, views in self.hand_contact_views.items():
            for view in views.values():
                if view is not self.tips[side]:
                    view.initialize()
        self.mouse_body.initialize()
        self.wrist.initialize()
        robot_settings = self.arm_settings[self.primary_arm].copy()
        robot_settings["tip_body_name"] = self.config["tip_link"].rsplit("/", 1)[-1]
        self.control = ArmHandController(
            self.robot, self.tip, self.wrist, robot_settings
        )
        self.controls = {self.primary_arm: self.control}
        for side in self.robots:
            if side == self.primary_arm:
                continue
            settings = self.arm_settings[side].copy()
            settings["tip_body_name"] = self.arm_infos[side]["tip_link"].rsplit("/", 1)[
                -1
            ]
            self.controls[side] = ArmHandController(
                self.robots[side], self.tips[side], self.wrists[side], settings
            )
        self.natural = None
        self.active_finger = "probe" if self.is_probe else "index"
        self.camera = Camera(
            prim_path="/World/Camera",
            resolution=(1280, 720),
            frequency=self.render_hz,
        )
        self.screen_camera = Camera(
            prim_path="/World/ScreenCamera",
            resolution=(1920, 1080),
            frequency=self.render_hz,
        )
        self.camera.initialize()
        self.screen_camera.initialize()
        self.eye_camera = Camera(
            prim_path="/World/EyeCamera",
            resolution=self.config["eye_camera"]["resolution"],
            frequency=self.render_hz,
        )
        self.eye_camera.initialize()
        self.top_camera = None
        if scene_settings.get("top_camera", {}).get("enabled", False):
            self.top_camera = Camera(
                prim_path="/World/TopCamera",
                resolution=self.config["top_camera"]["resolution"],
                frequency=self.render_hz,
            )
            self.top_camera.initialize()
        self.key_metadata = json.loads(
            Path(
                self.settings.get("assets", {})
                .get("keyboard", {})
                .get(
                    "metadata_path",
                    ROOT / "assets/keyboard/keyboard.json",
                )
            ).read_text()
        )
        self.key_by_id = {k["key_id"]: k for k in self.key_metadata["keys"]}
        offset = np.asarray(
            self.settings.get("assets", {})
            .get("keyboard", {})
            .get("position_m", [0, 0, 0])
        )
        for key in self.key_by_id.values():
            key["position_m"] = (np.asarray(key["position_m"]) + offset).tolist()
        self.key_ids = {
            name: self.keys.get_dof_index("Joint_" + name) for name in self.key_by_id
        }
        self.keyboard = Keyboard(
            list(self.key_by_id),
            episode_id=episode_id,
            **self.settings.get("assets", {}).get("keyboard", {}).get("device", {}),
        )
        metadata = json.loads(
            Path(
                self.settings.get("assets", {})
                .get("mouse", {})
                .get("metadata_path", ROOT / "assets/mouse/mouse.json")
            ).read_text()
        )
        params = metadata["parameters"]
        self.mouse = Mouse(
            episode_id=episode_id,
            dpi=params["dpi"],
            sensor_offset_m=tuple(params["sensor_position_m"]),
            tracking_height_m=params["sensor_tracking_height_m"],
            detents_per_turn=params["wheel_detents_per_turn"],
            detent_torque_Nm=params["wheel_detent_torque_Nm"],
        )
        mouse_device = (
            self.settings.get("assets", {}).get("mouse", {}).get("device", {})
        )
        if mouse_device:
            self.mouse = Mouse(
                episode_id=episode_id,
                **{
                    "dpi": metadata["parameters"]["dpi"],
                    "sensor_offset_m": tuple(
                        metadata["parameters"]["sensor_position_m"]
                    ),
                    "tracking_height_m": metadata["parameters"][
                        "sensor_tracking_height_m"
                    ],
                    "detents_per_turn": metadata["parameters"][
                        "wheel_detents_per_turn"
                    ],
                    "detent_torque_Nm": metadata["parameters"][
                        "wheel_detent_torque_Nm"
                    ],
                    **mouse_device,
                },
            )
        self.button_ids = {
            name: self.mouse_joints.get_dof_index(path.rsplit("/", 1)[-1])
            for name, path in metadata["buttons"].items()
        }
        self.wheel_id = self.mouse_joints.get_dof_index("WheelSpin")
        if os.getenv("ROSWORLD_MINIMAL_IO", "0") == "1":
            self.trace = open(os.devnull, "w")
        else:
            self.trace = (output / "trajectory.jsonl").open("a" if resume_state else "w")
        self.event_log = (output / "device_events.jsonl").open(
            "a" if resume_state else "w"
        )
        self.events = []
        self.mouse_pending = []
        self.key_pending = []
        # (sim_time, wall monotonic) of the last edge handed to the bridge stream.
        self._last_edge = None
        self.step_index = 0
        self.sim_start = self.world.current_time
        self.active_skill = "initialize"
        self.last_depths = {}
        self.pointer = None
        self.video = None
        self.audit_step = 0
        self.audit_total_steps = None
        if bridge:
            bridge.install_mouse_backend()
        if resume_state is None:
            self.advance(scene_settings.get("settle_s", 0.5))
        # Distal-link +X is the stylus axis: aim it vertically down for clearance.
        self.orientation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
        self.config["arm_joint_orders"] = {
            side: view.dof_names for side, view in self.robots.items()
        }
        self.config["joint_order"] = self.robot.dof_names
        self.config["reset_arm_joint_positions_rad"] = self.control.arm_hold.tolist()
        self.video_log = None
        # Runtime video disabled by the user; observations and journals remain.
        if resume_state is not None:
            # Start the camera/render pipeline on the initial scene, then restore
            # saved bodies. No physics step is applied to the restored state.
            self.world.step(render=True)
            self.restore_checkpoint(resume_state)
        print(
            "Robot initialized",
            self.robot.dof_names,
            "tip",
            self.control.tip_pose()[0],
            flush=True,
        )

    def _streamed(self) -> bool:
        return bool(self.bridge) and self.bridge.input_timing == "completed_gesture"

    def _flush_key_pending(self) -> None:
        """Hand pending physical events to the bridge in true chronological order.

        completed_gesture: keyboard and mouse events go into one ordered bridge
        stream (no IO here); same-tick ties keep keyboard first. Only accepted
        events are popped, so a rejected event stays pending (and checkpointed).
        """
        while self.key_pending or (self._streamed() and self.mouse_pending):
            use_key = bool(self.key_pending) and not (
                self._streamed()
                and self.mouse_pending
                and self.mouse_pending[0].sim_time < self.key_pending[0].sim_time
            )
            if not use_key:
                self.bridge.send_mouse(self.mouse_pending[0])
                self._last_edge = (self.mouse_pending[0].sim_time, time.monotonic())
                self.mouse_pending.pop(0)
                continue
            event = self.key_pending[0]
            record = {
                "device": "keyboard",
                **asdict(event),
                "wall_time": time.monotonic(),
            }
            if self.bridge:
                record.update(self.bridge.send(event))
            # The bridge has accepted this event, even when its gesture is buffered.
            self._last_edge = (event.sim_time, time.monotonic())
            self.key_pending.pop(0)
            self.events.append(record)
            self.event_log.write(json.dumps(record) + "\n")
            print("DEVICE", record, flush=True)

    def flush_input(self) -> dict | None:
        """Freeze point: every physical edge up to now reaches the guest."""
        self._flush_key_pending()
        if not self._streamed():
            return None
        now = self.world.current_time - self.sim_start
        started = time.monotonic()
        result = self.bridge.flush(until_sim_time=now)
        policy = self.settings.get("vm", {}).get("observation_reaction", "legacy_wall")
        if result and self._last_edge is not None and policy == "legacy_wall":
            # Replay gives the guest exactly the sim time since the last edge. Isaac
            # runs ~10x slower than real time, so earlier immediate delivery gave
            # the guest ~10x that wall time to react before the screenshot. Keep at
            # least that reaction time so no observation shows an earlier screen.
            sim_edge, wall_edge = self._last_edge
            extra = (started - wall_edge) - (now - sim_edge)
            if extra > 0:
                time.sleep(min(extra, 120.0))
            result["reaction_floor_extra_s"] = max(0.0, extra)
        if result:
            self.event_log.write(json.dumps({"device": "input_flush", "sim_time": now,
                                             "wall_time": time.monotonic(), **result}) + "\n")
        return result

    def advance(self, seconds: float, stop_condition=None) -> None:
        self._flush_key_pending()
        for _ in range(round(seconds * self.physics_hz)):
            if stop_condition is not None and stop_condition():
                break
            state = controller_step(self)
            if self.frame_callback is not None:
                self.frame_callback(self, state)
            angle = float(self.mouse_joints.get_joint_positions()[0, self.wheel_id])
            self.mouse_joints.set_joint_efforts(
                np.array([[self.mouse.wheel_torque(angle)]], dtype=np.float32),
                joint_indices=np.array([self.wheel_id]),
            )
            self.world.step(render=False)
            now = self.world.current_time - self.sim_start
            qkeys = self.keys.get_joint_positions()[0]
            depths = {k: -float(qkeys[i]) for k, i in self.key_ids.items()}
            self.last_depths = depths
            self.key_pending.extend(self.keyboard.update(depths, now))
            pos, quat = self.mouse_body.get_world_poses()
            qm = self.mouse_joints.get_joint_positions()[0]
            mouse_events = self.mouse.update(
                tuple(pos[0]),
                tuple(quat[0]),
                {b: -float(qm[i]) for b, i in self.button_ids.items()},
                float(qm[self.wheel_id]),
                now,
            )
            self.mouse_pending.extend(mouse_events)
            for event in mouse_events:
                record = {
                    "device": "mouse",
                    **asdict(event),
                    "wall_time": time.monotonic(),
                }
                self.events.append(record)
                self.event_log.write(json.dumps(record) + "\n")
                if self.pointer is not None and event.kind == "move":
                    width, height = self.settings.get("vm", {}).get(
                        "screen_size", [1920, 1080]
                    )
                    self.pointer = [
                        max(0, min(width - 1, self.pointer[0] + event.dx)),
                        max(0, min(height - 1, self.pointer[1] + event.dy)),
                    ]
            # Capture both devices' edges from this physics tick before any IO.
            self._flush_key_pending()
            mouse_batch_ticks = max(
                1,
                round(
                    self.physics_hz
                    * self.settings.get("scene", {}).get("mouse_batch_s", 0.05)
                ),
            )
            if (
                not self._streamed()
                and self.step_index % mouse_batch_ticks == mouse_batch_ticks - 1
                and self.mouse_pending
            ):
                if self.bridge:
                    self.event_log.write(
                        json.dumps(
                            {
                                "device": "mouse_transport",
                                **self.bridge.send_mouse_batch(self.mouse_pending),
                            }
                        )
                        + "\n"
                    )
                self.mouse_pending.clear()
            contact = self.tip.get_net_contact_forces(dt=self.physics_dt)[0].tolist()
            if self.natural is not None:
                self.natural.sample_contacts()
            self.trace.write(
                json.dumps(
                    {
                        "sim_time": now,
                        "wall_time": time.monotonic(),
                        "skill": self.active_skill,
                        **state,
                        **(
                            {"arm_sensors": trajectory_arms(self)}
                            if self.is_dual
                            else {}
                        ),
                        "joint_velocities_rad_s": self.robot.get_joint_velocities()[
                            0
                        ].tolist(),
                        "tip_contact_force_N": contact,
                        "hand_contact_forces_N": hand_contact_forces(self, self.primary_arm),
                        "active_finger": self.active_finger,
                        "finger_contact_forces_N": {
                            finger: view.get_net_contact_forces(dt=self.physics_dt)[
                                0
                            ].tolist()
                            for finger, view in self.finger_views.items()
                        },
                        "key_depths_m": depths,
                        "mouse_position_m": pos[0].tolist(),
                        "mouse_quaternion_wxyz": quat[0].tolist(),
                        "mouse_joint_positions": qm.tolist(),
                        "tracking": self.mouse.tracking,
                    }
                )
                + "\n"
            )
            render_ticks = self.physics_hz // self.render_hz
            if self.step_index % render_ticks == render_ticks - 1:
                self.world.render()
            video_ticks = max(
                1, round(self.physics_hz / getattr(self, "audit_video_fps", 30))
            )
            if (
                self.video is not None
                and self.step_index % video_ticks == video_ticks - 1
            ):
                rgba = self.eye_camera.get_rgba()
                if rgba is not None and rgba.size:
                    from audit_video import review_frame

                    self.video.stdin.write(
                        review_frame(
                            np.asarray(rgba, dtype=np.uint8),
                            self.audit_step,
                            self.audit_total_steps,
                        ).tobytes()
                    )
            self.step_index += 1

    def move_tip(
        self, target, speed: float = 0.12, settle_s: float = 0.25, stop_condition=None
    ) -> dict:
        trajectory_hz = (
            self.settings.get("robot", {})
            .get("controller", {})
            .get("trajectory_hz", 30)
        )
        target = np.asarray(target, dtype=float)
        start = self.control.tip_pose()[0]
        duration = max(0.1, float(np.linalg.norm(target - start)) / speed)
        count = max(1, round(duration * trajectory_hz))
        for index in range(count):
            if stop_condition is not None and stop_condition():
                break
            self.control.set_target(
                start + (target - start) * (index + 1) / count, self.orientation
            )
            if stop_condition is None:
                self.advance(1 / trajectory_hz)
            else:
                self.advance(1 / trajectory_hz, stop_condition=stop_condition)
        if stop_condition is not None and stop_condition():
            actual = self.control.tip_pose()[0]
            self.control.set_target(actual, self.orientation)
            return {
                "target_m": target.tolist(),
                "actual_m": actual.tolist(),
                "stopped_on_condition": True,
            }
        self.advance(settle_s, stop_condition=stop_condition)
        controller = self.settings.get("robot", {}).get("controller", {})
        for _ in range(round(controller.get("ik_settle_timeout_s", 0) * 60)):
            if stop_condition is not None and stop_condition():
                break
            actual, rotation = self.control.tip_pose()
            angle = np.arccos(
                np.clip((np.trace(self.orientation @ rotation.T) - 1) / 2, -1, 1)
            )
            if np.linalg.norm(actual - target) <= controller.get(
                "tip_success_tolerance_m", 0.015
            ) and angle <= controller.get("orientation_success_tolerance_rad", np.inf):
                break
            self.advance(1 / 60, stop_condition=stop_condition)
        actual = self.control.tip_pose()[0]
        if stop_condition is not None and stop_condition():
            self.control.set_target(actual, self.orientation)
            return {
                "target_m": target.tolist(),
                "actual_m": actual.tolist(),
                "stopped_on_condition": True,
            }
        error = float(np.linalg.norm(actual - target))
        angle = None
        if "orientation_success_tolerance_rad" in controller:
            rotation = self.control.tip_pose()[1]
            angle = float(
                np.arccos(
                    np.clip((np.trace(self.orientation @ rotation.T) - 1) / 2, -1, 1)
                )
            )
        print(
            "MOVE",
            target.tolist(),
            "actual",
            actual.tolist(),
            "error",
            error,
            flush=True,
        )
        if error > self.settings.get("robot", {}).get("controller", {}).get(
            "tip_success_tolerance_m", 0.015
        ):
            raise RuntimeError(
                f"IK could not reach fingertip target (error {error:.4f} m)"
            )
        if (
            angle is not None
            and angle > controller["orientation_success_tolerance_rad"]
        ):
            raise RuntimeError(
                f"IK could not reach fingertip orientation (error {angle:.4f} rad)"
            )
        return {
            "target_m": target.tolist(),
            "actual_m": actual.tolist(),
            "error_m": error,
            "orientation_error_rad": angle,
        }

    def model_camera_calibration(self, role: str) -> dict:
        """Fixed camera geometry only, with no device or GUI target information."""
        from pxr import UsdGeom
        from camera_calibration import pinhole_intrinsics

        camera = self.eye_camera if role == "eye" else self.top_camera
        declared = (
            self.config["eye_camera"]
            if role == "eye"
            else self.settings["scene"]["top_camera"]
        )
        usd_camera = UsdGeom.Camera.Get(
            self.stage, "/World/EyeCamera" if role == "eye" else "/World/TopCamera"
        )
        return {
            **declared,
            "intrinsics_matrix_3x3": pinhole_intrinsics(
                usd_camera,
                camera.get_resolution(),
            ).tolist(),
            "world_to_camera_matrix_4x4": np.asarray(
                camera.get_view_matrix_ros()
            ).tolist(),
            "projection_rule": "For a world point p, q=T*[p_x,p_y,p_z,1]; h=K*q[:3]; pixel=(h[0]/h[2],h[1]/h[2]). Pixels refer to this full camera image, not the guest desktop.",
        }

    def proprioception(self) -> dict:
        """Robot sensors only: no device pose, key coordinates or pointer state."""
        from scipy.spatial.transform import Rotation

        if self.is_dual:
            from robot_arms import dual_proprioception

            return dual_proprioception(self)
        wrist, rotation = self.control.wrist_pose()
        tip, tip_rotation = self.control.tip_pose()
        q = self.robot.get_joint_positions()[0]
        ids = self.control.hand_ids
        return {
            "wrist_position_m": wrist.tolist(),
            "wrist_quaternion_xyzw": Rotation.from_matrix(rotation).as_quat().tolist(),
            "fingertip_position_m": tip.tolist(),
            "fingertip_quaternion_xyzw": Rotation.from_matrix(tip_rotation)
            .as_quat()
            .tolist(),
            "active_finger": self.active_finger,
            "fingertip_tool": self.config["fingertip_tool"],
            "self_collisions": self.config["self_collisions"],
            "hand_contact_forces_N": hand_contact_forces(self, self.primary_arm),
            "fingers": {
                finger: {
                    "distal_position_m": view.get_world_poses()[0][0].tolist(),
                    "distal_quaternion_wxyz": view.get_world_poses()[1][0].tolist(),
                    "contact_force_N": view.get_net_contact_forces(dt=self.physics_dt)[
                        0
                    ].tolist(),
                }
                for finger, view in self.finger_views.items()
            },
            "backend": self.config["backend"],
            "hand_joint_names": self.config["hand_joint_names"],
            "arm_positions_rad": q[self.control.arm_ids].tolist(),
            "hand_positions_rad": q[ids].tolist(),
            "hand_target_rad": self.control.hand_target.tolist(),
            "hand_limits_rad": np.c_[
                self.control.lower[ids] + 0.002, self.control.upper[ids] - 0.002
            ].tolist(),
            "fingertip_contact_force_N": self.tip.get_net_contact_forces(
                dt=self.physics_dt
            )[0].tolist(),
        }

    def robot_step(self, action: dict) -> dict:
        """Execute a motor command without looking up any peripheral target."""
        from robot_protocol import parse_plan
        from scipy.spatial.transform import Rotation

        if self.is_dual:
            from robot_arms import dual_robot_step

            return dual_robot_step(self, action)
        if self.config["backend"] == "franka_probe":
            from probe_interface import execute_motion

            return execute_motion(self, action)
        hand_limits = np.c_[
            self.control.lower[self.control.hand_ids] + 0.002,
            self.control.upper[self.control.hand_ids] - 0.002,
        ].tolist()
        action = parse_plan(json.dumps({"actions": [action]}), hand_limits=hand_limits)[
            "actions"
        ][0]
        if action["skill"] != "robot_step":
            raise ValueError("Expected robot_step")
        hand = np.asarray(action["hand_targets"])
        ids = self.control.hand_ids
        if np.any(hand < self.control.lower[ids] + 0.002 - 1e-6) or np.any(
            hand > self.control.upper[ids] - 0.002 + 1e-6
        ):
            raise ValueError("Hand targets violate the reported joint limits")
        frame = action.get("frame", "wrist")
        start, rotation = (
            self.control.tip_pose() if frame == "tip" else self.control.wrist_pose()
        )
        delta = np.asarray(action["arm_delta"])
        self.active_skill = "policy_motor_command:" + frame
        # Integrate from measured wrist pose, not a named key or mouse goal.
        # Hand PD targets are independent of arm IK.
        initial_hand = self.robot.get_joint_positions()[0, ids].copy()
        count = max(1, round(action["seconds"] * 30))
        for index in range(count):
            fraction = (index + 1) / count
            setter = (
                self.control.set_target
                if frame == "tip"
                else self.control.set_wrist_target
            )
            setter(
                start + delta[:3] * fraction,
                Rotation.from_rotvec(delta[3:] * fraction).as_matrix() @ rotation,
                initial_hand + (hand - initial_hand) * fraction,
            )
            self.advance(action["seconds"] / count)
        return {"executed": True, "robot": self.proprioception()}

    def mouse_pose(self) -> tuple[np.ndarray, np.ndarray]:
        position, quaternion = self.mouse_body.get_world_poses()
        return position[0], rotation_matrix(tuple(quaternion[0]))

    def capture_paused_state(self) -> dict:
        """Audit an API pause without stepping physics or changing control targets.

        Recovery retains this live environment (including PhysX solver state).
        This JSON is diagnostic, not a portable VM/PhysX cold-start checkpoint.
        """
        if self.keyboard.held or self.mouse.held or self.mouse_pending or self.key_pending:
            raise RuntimeError("API recovery requires released and flushed inputs")
        if self.bridge:
            self.bridge.require_valid_timing()
            if self.bridge.input_pending:
                raise RuntimeError("API recovery cannot contain an unfinished gesture")
        position, quaternion = self.mouse_body.get_world_poses()
        return {
            "step_index": self.step_index,
            "sim_time": self.world.current_time - self.sim_start,
            "pointer_estimate": None if self.pointer is None else self.pointer.copy(),
            **({"arms": checkpoint_arms(self)} if self.is_dual else {}),
            "robot_joint_positions_rad": self.robot.get_joint_positions()[0].tolist(),
            "robot_joint_velocities_rad_s": self.robot.get_joint_velocities()[
                0
            ].tolist(),
            "controller": {
                "frame": self.control.control_frame,
                "goal": None
                if self.control.goal is None
                else self.control.goal.tolist(),
                "orientation": None
                if self.control.orientation is None
                else self.control.orientation.tolist(),
                "arm_hold": self.control.arm_hold.tolist(),
                "hand_target": self.control.hand_target.tolist(),
            },
            "mouse_position_m": position[0].tolist(),
            "mouse_quaternion_wxyz": quaternion[0].tolist(),
            "mouse_joint_positions": self.mouse_joints.get_joint_positions()[
                0
            ].tolist(),
            "keyboard_joint_positions": self.keys.get_joint_positions()[0].tolist(),
            "keyboard_event_seq": self.keyboard.seq,
            "mouse_event_seq": self.mouse.seq,
        }

    def snapshot(
        self,
        name: str,
        *,
        allow_held: bool = False,
        feedback_config=None,
        persist: bool = True,
    ) -> dict:
        from PIL import Image
        from scene import update_screen

        self._flush_key_pending()
        if not allow_held and (self.keyboard.held or self.mouse.held):
            raise RuntimeError(
                f"Cannot request a new model decision with residual physical input: keys={sorted(self.keyboard.held)}, buttons={sorted(self.mouse.held)}"
            )
        if self.bridge:
            self.bridge.require_valid_timing()
            # Freeze point: the observed screen must reflect every edge up to now.
            self.flush_input()
            if self.mouse_pending:
                self.event_log.write(
                    json.dumps(
                        {
                            "device": "mouse_transport",
                            **self.bridge.send_mouse_batch(self.mouse_pending),
                        }
                    )
                    + "\n"
                )
                self.mouse_pending.clear()
            if not allow_held and self.bridge.input_pending:
                raise RuntimeError("Cannot plan with an incomplete VM input gesture")
            def jpeg_bytes(data):
                image = Image.open(BytesIO(data)).convert("RGB")
                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=95)
                return buffer.getvalue()

            vm_image = self.output / (f"{name}_vm.jpg" if persist else ".replay_freeze_vm.jpg")
            if feedback_config is not None:
                from generation.runtime.feedback import (
                    FeedbackTimeout,
                    wait_for_stable_screen,
                )

                audit = self.output / f"{name}_feedback.json"
                try:
                    data, feedback = wait_for_stable_screen(
                        lambda remaining: self.bridge.screenshot(
                            retries=1, timeout_s=min(600, remaining)
                        ),
                        feedback_config,
                    )
                except FeedbackTimeout as error:
                    audit.write_text(json.dumps(error.report, indent=2) + "\n")
                    raise
                audit.write_text(json.dumps(feedback, indent=2) + "\n")
                vm_image.write_bytes(jpeg_bytes(data))
            else:
                vm_image.write_bytes(jpeg_bytes(self.bridge.recoverable_screenshot()))
            update_screen(self.stage, vm_image)
            if not persist:
                vm_image.unlink(missing_ok=True)
        for _ in range(12):
            self.world.render()
        if not persist:
            return {}
        outputs = {}
        cameras = [
            ("scene", self.camera),
            ("screen", self.screen_camera),
            ("eye", self.eye_camera),
        ]
        if self.top_camera is not None:
            cameras.append(("top", self.top_camera))
        for label, camera in cameras:
            path = self.output / f"{name}_{label}.jpg"
            Image.fromarray(camera.get_rgba().astype(np.uint8)).convert("RGB").save(
                path, format="JPEG", quality=95
            )
            outputs[label] = str(path)
        return outputs

    def checkpoint_state(self):
        """Private recovery state, never included in policy observations."""
        from dataclasses import asdict

        def device(obj, names):
            result = {}
            for name in names:
                value = getattr(obj, name)
                if isinstance(value, np.ndarray):
                    value = {"array": value.tolist()}
                elif isinstance(value, set):
                    value = {"set": sorted(value)}
                elif isinstance(value, float) and not np.isfinite(value):
                    value = {"nonfinite": str(value)}
                result[name] = value
            return result

        # Undelivered edges are persisted below (key_pending/mouse_pending and the
        # bridge stream) and delivered at the next freeze point, at most once.
        # Delivering here would split timed replays at every action boundary.
        if self.settings.get("vm", {}).get("flush_input_on_checkpoint", False):
            self.flush_input()
        position, rotation = self.mouse_body.get_world_poses()
        self.trace.flush()
        self.event_log.flush()
        import os

        os.fsync(self.trace.fileno())
        os.fsync(self.event_log.fileno())
        return {
            **({"arms": checkpoint_arms(self)} if self.is_dual else {}),
            "robot_q": self.robot.get_joint_positions().tolist(),
            "robot_v": self.robot.get_joint_velocities().tolist(),
            "key_q": self.keys.get_joint_positions().tolist(),
            "key_v": self.keys.get_joint_velocities().tolist(),
            "key_drives": drive_state(self.keys),
            "mouse_q": self.mouse_joints.get_joint_positions().tolist(),
            "mouse_v": self.mouse_joints.get_joint_velocities().tolist(),
            "mouse_drives": drive_state(self.mouse_joints),
            "mouse_position": position.tolist(),
            "mouse_rotation": rotation.tolist(),
            "mouse_velocity": self.mouse_body.get_velocities().tolist(),
            "controller": device(
                self.control,
                ["goal", "orientation", "arm_hold", "hand_target", "control_frame"],
            ),
            "keyboard": device(self.keyboard, ["held", "pending", "seq", "last_time"]),
            "mouse": device(
                self.mouse,
                [
                    "held",
                    "pending",
                    "seq",
                    "last_time",
                    "sensor_previous",
                    "rotation_previous",
                    "move_remainder",
                    "wheel_previous",
                    "wheel_remainder",
                    "tracking",
                ],
            ),
            "sim_time": self.world.current_time - self.sim_start,
            "step_index": self.step_index,
            "mouse_pending": [asdict(e) for e in self.mouse_pending],
            "key_pending": [asdict(e) for e in self.key_pending],
            "pointer": self.pointer,
            "bridge": None
            if not self.bridge
            else {
                "last_seq": self.bridge.last_seq,
                "mouse_seq": self.bridge.mouse_seq,
                "held": sorted(self.bridge.held),
                "key_sources": dict(self.bridge.key_sources),
                "mouse_held": sorted(self.bridge.mouse_held),
                "input_stream": device(
                    self.bridge.stream,
                    ["events", "held", "guest_held", "guest_since", "last_flush_time", "last_time"],
                ),
                "timing_quality": self.bridge.timing_quality,
            },
            "log_sizes": {
                name: (self.output / name).stat().st_size
                for name in ["trajectory.jsonl", "device_events.jsonl"]
            },
        }

    def restore_checkpoint(self, state):
        from mouse import MouseEvent

        def restore(obj, values):
            for name, value in values.items():
                if isinstance(value, dict) and "array" in value:
                    value = np.asarray(value["array"])
                elif isinstance(value, dict) and "set" in value:
                    value = {
                        tuple(x) if isinstance(x, list) else x for x in value["set"]
                    }
                elif isinstance(value, dict) and "nonfinite" in value:
                    value = float(value["nonfinite"])
                setattr(obj, name, value)

        if self.is_dual:
            from robot_arms import restore_arms

            if "arms" not in state:
                raise ValueError("Dual-arm checkpoints must contain both arms")
            restore_arms(self, state["arms"])
        for view, prefix in [
            *([(self.robot, "robot")] if not self.is_dual else []),
            (self.keys, "key"),
            (self.mouse_joints, "mouse"),
        ]:
            if prefix in ("key", "mouse"):
                # Measured button depression must not become its spring target.
                # Legacy peripheral checkpoints retain neutral drive targets.
                restore_joint_state(
                    view,
                    state[prefix + "_q"],
                    state[prefix + "_v"],
                    state.get(prefix + "_drives"),
                )
                continue
            view.set_joint_positions(np.asarray(state[prefix + "_q"], dtype=np.float32))
            view.set_joint_velocities(
                np.asarray(state[prefix + "_v"], dtype=np.float32)
            )
        self.mouse_joints.set_world_poses(
            np.asarray(state["mouse_position"]), np.asarray(state["mouse_rotation"])
        )
        self.mouse_body.set_velocities(np.asarray(state["mouse_velocity"]))
        if not self.is_dual:
            restore(self.control, state["controller"])
        restore(self.keyboard, state["keyboard"])
        restore(self.mouse, state["mouse"])
        self.step_index = state["step_index"]
        self.sim_start = self.world.current_time - state["sim_time"]
        self.pointer = state["pointer"]
        self.mouse_pending = [MouseEvent(**e) for e in state["mouse_pending"]]
        self._last_edge = None  # wall times from another process are not comparable
        self.key_pending = [KeyEvent(**e) for e in state.get("key_pending", [])]
        if self.bridge:
            b = state["bridge"]
            self.bridge.last_seq = b["last_seq"]
            self.bridge.mouse_seq = b["mouse_seq"]
            self.bridge.held = set(b["held"])
            if "key_sources" in b:
                self.bridge.key_sources = dict(b["key_sources"])
            else:
                from vm_bridge import guest_key

                # Existing held gestures keep their original mapping until release.
                # New presses use distinct keypad keys. Never renumber old events.
                self.bridge.key_sources = {}
                for physical in self.keyboard.held:
                    key = guest_key(physical)
                    if physical == "NumpadEnter":
                        key = "enter"
                    elif key.startswith("KP_"):
                        key = physical[6:]
                    self.bridge.key_sources[physical] = key
            self.bridge.mouse_held = set(b["mouse_held"])
            from input_timing import InputStream, migrate_legacy_gestures

            if "input_stream" in b:
                stream = InputStream()
                restore(stream, b["input_stream"])
            else:
                # Legacy per-device gestures: merge them into one ordered stream.
                legacy = {}
                for name in ("key_gesture", "mouse_gesture"):
                    holder = type("Legacy", (), {})()
                    restore(holder, b.get(name, {}))
                    legacy[name] = vars(holder)
                stream = migrate_legacy_gestures(legacy["key_gesture"], legacy["mouse_gesture"])
            self.bridge.stream = stream
            self.bridge.timing_quality = b["timing_quality"]
        if not np.allclose(
            self.robot.get_joint_positions(), state["robot_q"], atol=1e-5
        ):
            raise RuntimeError("Restored robot state failed verification")

    def close(self, preserve_input=False) -> None:
        self.trace.close()
        self.event_log.close()
        if self.video is not None:
            self.video.stdin.close()
            self.video.wait(timeout=30)
            self.video_log.close()
        if self.bridge and not preserve_input:
            try:
                if (not self._streamed() and self.mouse_pending
                        and self.bridge.timing_quality["passed"]):
                    self.bridge.send_mouse_batch(self.mouse_pending)
            finally:
                self.bridge.release_all()
        if os.getenv("ROSWORLD_MINIMAL_IO", "0") != "1":
            self.stage.GetRootLayer().Save()
