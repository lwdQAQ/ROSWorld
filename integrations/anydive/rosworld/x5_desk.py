from dataclasses import asdict
import json
import yaml
from x5_spec import ROBODOJO_CONTROL_HZ
from pathlib import Path
import time
import numpy as np
from robot_env import RobotEnvironment, Keyboard, Mouse, ROOT, build_robot_scene
from x5 import Dual, mount


class Desk(RobotEnvironment):
    def __init__(self, app, output, bridge, config, episode_id, backend):
        from pxr import Usd
        root, controller = backend
        sim = yaml.safe_load((root/'env_cfg/sim/sim_config.yml').read_text())
        hz = round(1 / sim['dt'])
        if not np.isclose(hz * sim['dt'], 1) or hz % ROBODOJO_CONTROL_HZ:
            raise ValueError('X5 physics must divide into whole control intervals')
        config['scene']['physics_hz'] = hz
        import omni.usd
        from omni.isaac.core import World
        from omni.isaac.core.articulations import ArticulationView
        from omni.isaac.core.prims import RigidPrimView
        from omni.isaac.sensor import Camera

        self.app, self.output, self.bridge = app, output, None
        self.settings = config or {}
        self.is_dual = True
        self.skill_settings = self.settings.get("skills", {})
        scene_settings = self.settings.get("scene", {})
        self.physics_hz = scene_settings.get("physics_hz", 480)
        self.render_hz = scene_settings.get("render_hz", 60)
        self.physics_dt = 1 / self.physics_hz
        self.frame_callback = None
        output.mkdir(parents=True, exist_ok=True)
        scene_path = output / "scene.usda"
        self.config = build_robot_scene(scene_path, self.settings)
        stage = Usd.Stage.Open(str(scene_path))
        stage.RemovePrim(self.config['robots']['single']['path'])
        mount(stage, root)
        stage.GetRootLayer().Save()
        del stage
        omni.usd.get_context().open_stage(str(scene_path))
        for _ in range(5):
            app.update()
        self.stage = omni.usd.get_context().get_stage()
        self.world = World(
            physics_dt=self.physics_dt,
            rendering_dt=1 / self.render_hz,
            stage_units_in_meters=1,
        )
        self.robots = {side: self.world.scene.add(ArticulationView(
            prim_paths_expr='/World/'+side, name=side, reset_xform_properties=False))
            for side in ('left','right')}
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
        self.mouse_body = RigidPrimView(
            prim_paths_expr="/World/Mouse/Body",
            name="mouse_body",
            reset_xform_properties=False,
        )
        self.world.reset()
        self.mouse_body.initialize()
        import sys
        sys.path[:0] = [str(root), str(root/'third_party/curobo')]
        self.dual = Dual(self, root, controller)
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
        self.event_log = (output/'device_events.jsonl').open('w')
        self.events = []
        self.mouse_pending = []
        self.key_pending = []
        self._last_edge = None
        self.step_index = 0
        self.sim_start = self.world.current_time
        self.active_skill = "initialize"
        self.last_depths = {}
        self.pointer = None
        self.video = None
        self.audit_step = 0
        self.audit_total_steps = None
        self.advance(scene_settings.get('settle_s', .5))
        print('X5 initial', self.dual.motion.state(), flush=True)

    def advance(self, seconds):
        for _ in range(round(seconds*self.physics_hz)):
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
            self.step_index += 1

    def close(self):
        self.dual.solver.close()
        self.event_log.close()
        if self.bridge:
            self.bridge.release_all()
