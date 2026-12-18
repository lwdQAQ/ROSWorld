"""Resolve hierarchical YAML configs into a validated, portable run specification."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs"
SKILLS = {
    "press_key",
    "move_mouse",
    "move_mouse_to_region",
    "click_mouse",
    "wait",
    "grasp_mouse",
    "release_mouse",
}


def merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read(path: Path, config_root: Path, stack: tuple = ()) -> dict:
    import yaml

    path = path.resolve()
    if not path.is_relative_to(config_root.resolve()):
        raise ValueError(f"Config reference escapes config directory: {path}")
    if path in stack:
        raise ValueError(f"Cyclic config inheritance: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"Expected a schema_version: 1 mapping: {path}")
    parent = data.pop("extends", None)
    if parent:
        data = merge(_read(config_root / parent, config_root, (*stack, path)), data)
    return data


def _load_components(path, config_root, overrides, require_task):
    path = Path(path)
    if not path.is_absolute() and not path.is_file():
        path = config_root / path
    job = merge(_read(path, config_root), overrides or {})
    job.setdefault("planner", "planners/scripted.yaml")
    if not require_task and "task" in job:
        raise ValueError("Embodiment profiles must not define a task; use load_job")
    names = ("robot", "scene", "vm", "collection", "planner")
    for name in (*names, *(("task",) if require_task else ())):
        job[name] = _read(config_root / job[name], config_root)
    for name in ("assets", "skills"):
        job[name] = {
            key: _read(config_root / ref, config_root) for key, ref in job[name].items()
        }
    # Resource paths are relative to the project, never to the caller's cwd.
    if job["robot"]["backend"] == "dual_franka":
        job["robot"]["arms"] = {
            side: _read(config_root / reference, config_root)
            for side, reference in job["robot"]["arms"].items()
        }
    vm_override = os.getenv("ROSWORLD_VM_BASE_IMAGE", "").strip()
    if vm_override and job["vm"].get("enabled"):
        job["vm"]["image_path"] = vm_override
    components = [
        *job["assets"].values(),
        job["robot"],
        *job["robot"].get("arms", {}).values(),
        job["vm"],
    ]
    if require_task:
        components.append(job["task"])
    for component in components:
        for key, value in list(component.items()):
            if key.endswith("_path"):
                resource = Path(value)
                resource = resource if resource.is_absolute() else ROOT / resource
                if not resource.is_file():
                    raise ValueError(f"Missing resource {key}: {resource}")
                component[key] = str(resource.resolve())
    validate(job, require_task=require_task)
    return job


def load_job(path: str | Path, config_root: Path = CONFIG_ROOT, overrides=None) -> dict:
    return _load_components(path, config_root, overrides, require_task=True)


def load_embodiment(
    path: str | Path, config_root: Path = CONFIG_ROOT, overrides=None
) -> dict:
    """Resolve robot, scene, assets and skills without inventing a task."""
    return _load_components(path, config_root, overrides, require_task=False)


def _positive(value, name, integer=False):
    types = (int,) if integer else (int, float)
    if type(value) not in types or not math.isfinite(value) or value <= 0:
        raise ValueError(
            f"{name} must be a positive {'integer' if integer else 'number'}"
        )


def _vector(value, length, name):
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
    ):
        raise ValueError(f"{name} must have {length} finite values")


def _validate_robot(robot):
    if robot["backend"] not in {
        "franka_probe",
        "franka_inspire",
    }:
        raise ValueError("Unsupported single-arm robot backend")
    is_probe = robot["backend"] == "franka_probe"
    is_hand = robot["backend"] == "franka_inspire"
    if is_probe:
        for field in ("arm_usd_path", "probe_usd_path", "probe_metadata_path"):
            if field not in robot:
                raise ValueError(f"Probe robot requires {field}")
        if robot.get("interaction_mode") == "natural" or "hand_usd_path" in robot:
            raise ValueError("Probe robot has no articulated hand")
        _vector(robot["probe_mount_position_m"], 3, "robot.probe_mount_position_m")
        _vector(
            robot["probe_mount_quaternion_wxyz"], 4, "robot.probe_mount_quaternion_wxyz"
        )
        if abs(sum(v * v for v in robot["probe_mount_quaternion_wxyz"]) - 1) > 1e-6:
            raise ValueError("Probe mount quaternion must be normalized")
        if not robot.get("fingertip_tool", True):
            raise ValueError("Probe robot requires its rigid contact tool")
    for field in ("fingertip_tool", "self_collisions"):
        if field in robot and type(robot[field]) is not bool:
            raise ValueError(f"robot.{field} must be a boolean")
    if robot.get("interaction_mode") == "natural":
        if robot.get("fingertip_tool", True) or not robot.get("self_collisions", False):
            raise ValueError(
                "Natural hand requires original fingertips and self-collision"
            )
        _vector(robot["reset_palm_position_m"], 3, "robot.reset_palm_position_m")
        _vector(robot["keyboard_rest_rad"], 16, "robot.keyboard_rest_rad")
        _vector(robot["mouse_open_rad"], 16, "robot.mouse_open_rad")
        _vector(robot["mouse_grip_seed_rad"], 16, "robot.mouse_grip_seed_rad")
    for field, size in (
        ("reset_arm_rad", 7),
        *(
            ()
            if is_probe
            else (("reset_hand_rad", len(robot.get("hand_joint_names", [0] * 16))),)
        ),
        ("base_position_m", 3),
        ("tip_local_m", 3),
    ):
        _vector(robot[field], size, f"robot.{field}")
    if is_probe:
        metadata = json.loads(Path(robot["probe_metadata_path"]).read_text())
        if (
            metadata["tip_local_m"] != robot["tip_local_m"]
            or metadata["tip_radius_m"] != robot["tip_radius_m"]
        ):
            raise ValueError(
                "Probe contact frame must match the generated asset metadata"
            )
    if is_hand:
        metadata = json.loads(Path(robot["hand_metadata_path"]).read_text())
        for field, key in (
            ("hand_joint_names", "hand_joint_names"),
            ("all_hand_joint_names", "joint_names"),
            ("mimic_joints", "mimic_joints"),
            ("hand_root_body", "root_body"),
            ("hand_mount_local_m", "mount_local_m"),
            ("tip_body_name", "tip_body"),
            ("tip_local_m", "tip_local_m"),
        ):
            if robot.get(field) != metadata[key]:
                raise ValueError(f"robot.{field} must match hand asset metadata")
        expected_name = "InspireHand"
        if (
            metadata["name"] != expected_name
            or robot.get("hand_side") != metadata["side"]
        ):
            raise ValueError("Hand asset type/side does not match robot configuration")
        if (
            robot.get("fingertip_tool") is not False
            or robot.get("interaction_mode") != "motor"
        ):
            raise ValueError(
                "Imported hands require generic motor control with original geometry"
            )
        _vector(robot["hand_mount_position_m"], 3, "robot.hand_mount_position_m")
        _vector(
            robot["hand_mount_quaternion_wxyz"], 4, "robot.hand_mount_quaternion_wxyz"
        )
        if abs(sum(v * v for v in robot["hand_mount_quaternion_wxyz"]) - 1) > 1e-6:
            raise ValueError("Hand mount quaternion must be normalized")
        for name, value in zip(robot["hand_joint_names"], robot["reset_hand_rad"]):
            low, high = metadata["joint_limits_rad"][name]
            if not low + 0.002 <= value <= high - 0.002:
                raise ValueError(f"Reset target outside limits for {name}")


def validate(job: dict, *, require_task=True) -> None:
    if set(job["assets"]) != {"keyboard", "mouse", "monitor"}:
        raise ValueError(
            "The current scene requires keyboard, mouse and monitor assets"
        )
    for role in ("keyboard", "mouse"):
        asset = job["assets"][role]
        for field in ("usd_path", "metadata_path"):
            if field not in asset:
                raise ValueError(f"{role} requires {field}")
        _vector(asset["position_m"], 3, f"{role}.position_m")
        if asset.get("buttons"):
            _positive(asset["buttons"].get("operating_force_N"), f"{role}.buttons.operating_force_N")
        device = asset.get("device", {})
        if "press_m" in device:
            _positive(device["press_m"], f"{role}.device.press_m")
            release = device.get("release_m", 0)
            if type(release) not in (int, float) or not math.isfinite(release) or not 0 <= release < device["press_m"]:
                raise ValueError(f"{role}.device.release_m must be nonnegative and less than press_m")
        if role == "mouse" and "dpi" in device:
            _positive(device["dpi"], "mouse.device.dpi")
    # Existing mouse expert assumes the desk is Z=0.
    if job["assets"]["mouse"]["position_m"][2] != 0:
        raise ValueError("Mouse expert currently requires position_m Z=0")
    robot = job["robot"]
    is_probe = robot["backend"] == "franka_probe"
    if robot["backend"] == "dual_franka":
        if set(robot.get("arms", {})) != {"left", "right"}:
            raise ValueError("Dual Franka requires left and right arms")
        for side, arm in robot["arms"].items():
            _validate_robot(arm)
            if arm.get("hand_side", side) != side:
                raise ValueError("Dual Franka hand side must match mounting side")
        left, right = robot["arms"]["left"], robot["arms"]["right"]
        if not left["base_position_m"][0] < 0 < right["base_position_m"][0]:
            raise ValueError("Dual Franka bases must be on the left and right sides")
        if abs(left["base_position_m"][0] - right["base_position_m"][0]) < 0.6:
            raise ValueError("Dual Franka base separation must be at least 0.6 m")
    else:
        _validate_robot(robot)
    if (
        robot["backend"] in {"dual_franka", "franka_inspire"}
        and job["skills"]
    ):
        raise ValueError(
            "New robot assemblies use generic motor control; no peripheral expert skills"
        )
    scene, collection, batch = job["scene"], job["collection"], job["batch"]
    for field in ("physics_hz", "render_hz"):
        _positive(scene[field], field, integer=True)
    _positive(collection["fps"], "fps", integer=True)
    if scene["physics_hz"] % 60:
        raise ValueError(
            "Existing expert contact loops require physics_hz divisible by 60"
        )
    if collection.get("action_space") != "joint_position_targets":
        raise ValueError("Current recorder supports joint_position_targets actions")
    if (
        scene["physics_hz"] % collection["fps"]
        or scene["physics_hz"] % scene["render_hz"]
    ):
        raise ValueError("physics_hz must be divisible by fps and render_hz")
    if collection["fps"] > scene["render_hz"]:
        raise ValueError("fps cannot exceed render_hz")
    _positive(collection["screen_refresh_hz"], "screen_refresh_hz")
    _positive(
        collection.get("max_screen_refresh_failures", 3),
        "max_screen_refresh_failures",
        integer=True,
    )
    _positive(scene["mouse_batch_s"], "mouse_batch_s")
    _positive(scene["settle_s"], "settle_s")
    if "table_material" in scene:
        material = scene["table_material"]
        values = [
            material.get(key)
            for key in ("static_friction", "dynamic_friction", "restitution")
        ]
        _vector(values, 3, "scene.table_material")
        static, dynamic, restitution = values
        if not (0 <= dynamic <= static <= 2 and 0 <= restitution <= 0.2):
            raise ValueError("Invalid table contact material")
    _positive(batch["episodes"], "episodes", integer=True)
    if type(batch["seed"]) is not int:
        raise ValueError("seed must be an integer")
    _positive(job["runtime"]["timeout_s"], "timeout_s")
    for section, name in (
        (batch, "continue_on_error"),
        (collection, "keep_failures"),
        (collection, "record_audit_video"),
    ):
        if type(section[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    cameras = collection["cameras"]
    if (
        not cameras
        or len(set(cameras)) != len(cameras)
        or set(cameras) - {"eye", "top", "scene", "screen"}
    ):
        raise ValueError("cameras must be unique entries from eye, top, scene, screen")
    if "top" in cameras and not scene.get("top_camera", {}).get("enabled"):
        raise ValueError("Recording top requires an enabled top camera")
    resolution = scene["eye_camera"]["resolution"]
    if len(resolution) != 2:
        raise ValueError("eye resolution needs width and height")
    for dimension in resolution:
        _positive(dimension, "eye resolution", integer=True)
    for name in ("eye_camera", "top_camera", "scene_camera"):
        camera = scene.get(name, {})
        if name == "top_camera":
            if type(camera.get("enabled", False)) is not bool:
                raise ValueError("top_camera.enabled must be a boolean")
            if not camera.get("enabled", False):
                continue
        for field in ("position_m", "look_at_m"):
            if field in camera:
                _vector(camera[field], 3, f"scene.{name}.{field}")
        if (
            camera.get("position_m") == camera.get("look_at_m")
            and "position_m" in camera
        ):
            raise ValueError(f"scene.{name} position and look-at must differ")
        if "focal_length_mm" in camera:
            _positive(camera["focal_length_mm"], f"scene.{name}.focal_length_mm")
        camera_resolution = camera.get("resolution", [1280, 720])
        if not isinstance(camera_resolution, list) or len(camera_resolution) != 2:
            raise ValueError(f"scene.{name}.resolution needs width and height")
        for dimension in camera_resolution:
            _positive(dimension, f"scene.{name}.resolution", integer=True)
    if collection["export"] not in {"raw", "lerobot"}:
        raise ValueError("export must be raw or lerobot")
    if collection.get("export_cameras", ["eye"]) != ["eye"]:
        raise ValueError(
            "Policy datasets export EyeCamera only; other views are rollout diagnostics"
        )
    if collection["export"] == "lerobot" and "/" not in collection.get("repo_id", ""):
        raise ValueError("LeRobot export requires a namespace/name repo_id")
    if type(job["vm"]["enabled"]) is not bool:
        raise ValueError("vm.enabled must be a boolean")
    if job["vm"].get("input_timing", "live") not in {"live", "completed_gesture"}:
        raise ValueError("Unknown vm.input_timing")
    if "timing_quality" in job["vm"]:
        for field in ("absolute_error_s", "relative_error"):
            _positive(job["vm"]["timing_quality"][field], f"vm.timing_quality.{field}")
        if job["vm"]["timing_quality"]["relative_error"] >= 1:
            raise ValueError("timing_quality.relative_error must be less than 1")
    if job["vm"]["enabled"] and job["vm"].get("provider") != "docker":
        raise ValueError("Only the existing OSWorld docker VM provider is implemented")
    _vector(job["vm"]["screen_size"], 2, "vm.screen_size")
    for value in job["vm"]["screen_size"]:
        _positive(value, "vm.screen_size", integer=True)
    if job["vm"]["enabled"]:
        for field in ("image_path", "initial_pointer"):
            if field not in job["vm"]:
                raise ValueError(f"Enabled VM requires {field}")
        _vector(job["vm"]["initial_pointer"], 2, "vm.initial_pointer")
        if any(
            type(x) is not int or not 0 <= x < size
            for x, size in zip(job["vm"]["initial_pointer"], job["vm"]["screen_size"])
        ):
            raise ValueError(
                "initial_pointer must be integer pixels inside screen_size"
            )
    for name, skill in job["skills"].items():
        if name not in SKILLS or skill["implementation"] != name:
            raise ValueError(f"Unsupported skill implementation: {name}")
        if is_probe and name in {"grasp_mouse", "release_mouse"}:
            raise ValueError("Probe robot requires single-contact tool skills")
    if not require_task:
        return
    task, planner = job["task"], job["planner"]
    if job["skills"]:
        raise ValueError("Benchmark jobs expose robot-only motor actions")
    if task.get("success") != "osworld" or "osworld_task_path" not in task:
        raise ValueError("Benchmark jobs require an official OSWorld task")
    if "actions" in task:
        raise ValueError("Tasks specify goals, not scripted action solutions")
    if not job["vm"]["enabled"] or planner.get("mode") != "motor_policy":
        raise ValueError("OSWorld evaluation requires a VM and the embodied motor policy")
    if "eye" not in collection["cameras"]:
        raise ValueError("The full Eye render must be recorded")
    if planner.get("reasoning_effort") != "max":
        raise ValueError("Every evaluated model must request max reasoning effort")


def fingerprint(job: dict) -> str:
    return hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()


def resource_hashes(job: dict) -> dict:
    paths = set()
    vm_override = os.getenv("ROSWORLD_VM_BASE_IMAGE", "").strip()
    if vm_override and job["vm"].get("enabled"):
        job["vm"]["image_path"] = vm_override
    components = [
        *job["assets"].values(),
        job["robot"],
        *job["robot"].get("arms", {}).values(),
        job.get("task", {}),
    ]
    for component in components:
        paths.update(value for key, value in component.items() if key.endswith("_path"))
    return {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in sorted(paths)
    }
