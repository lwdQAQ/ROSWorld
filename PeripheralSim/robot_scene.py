"""Compose single or left/right Franka arms with interchangeable physical tools."""

from __future__ import annotations

from pathlib import Path
import json
import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from scene import DEFAULT_ASSET, DEFAULT_MOUSE_ASSET, ROOT, build_scene
from monitor import build_monitor

ARM = ROOT / "assets/robots/Franka/franka.usd"
ROBOT_PATH = "/World/Robot"
TIP_LINK = ROBOT_PATH + "/Hand/index_link_3"
TIP_LOCAL = (0.105, 0.0, 0.0)
TIP_RADIUS = 0.003
ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
HAND_JOINTS = [
    f"{finger}_joint_{i}"
    for finger in ("index", "middle", "ring", "thumb")
    for i in range(4)
]
EYE_POSITION = (-0.10, -0.50, 0.37)
EYE_LOOK_AT = (0.0, 0.13, 0.25)
EYE_RESOLUTION = (7680, 5760)
ROBOT_BASE = (0.52, -0.16, 0.0)


def _mount_probe(stage, robot, robot_config, robot_path=ROBOT_PATH):
    path = robot_path + "/Probe"
    probe = UsdGeom.Xform.Define(stage, path)
    probe.GetPrim().GetReferences().AddReference(robot_config["probe_usd_path"])
    position = Gf.Vec3d(*robot_config["probe_mount_position_m"])
    w, x, y, z = robot_config["probe_mount_quaternion_wxyz"]
    rotation = Gf.Quatd(w, Gf.Vec3d(x, y, z))
    cache = UsdGeom.XformCache()
    wrist = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(robot_path + "/panda_link8")
    )
    mount_frame = Gf.Matrix4d().SetRotate(Gf.Rotation(rotation))
    mount_frame.SetTranslateOnly(position)
    placement = probe.AddTransformOp(opSuffix="mount")
    placement.Set(
        mount_frame
        * wrist
        * cache.GetLocalToWorldTransform(robot.GetPrim()).GetInverse()
    )
    probe.SetXformOpOrder([placement])
    joint = UsdPhysics.FixedJoint.Define(stage, robot_path + "/ProbeMount")
    joint.CreateBody0Rel().SetTargets([robot_path + "/panda_link8"])
    joint.CreateBody1Rel().SetTargets([path])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*position))
    joint.CreateLocalRot0Attr(Gf.Quatf(rotation))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateCollisionEnabledAttr(False)


def _mount_hand(stage, robot, settings, robot_path):
    hand = UsdGeom.Xform.Define(stage, robot_path + "/Hand")
    hand.GetPrim().GetReferences().AddReference(settings["hand_usd_path"])
    hand.GetPrim().RemoveAPI(UsdPhysics.ArticulationRootAPI)
    cache = UsdGeom.XformCache()
    wrist = cache.GetLocalToWorldTransform(
        stage.GetPrimAtPath(robot_path + "/panda_link8")
    )
    w, x, y, z = settings["hand_mount_quaternion_wxyz"]
    rotation = Gf.Quatd(w, Gf.Vec3d(x, y, z))
    mount = Gf.Matrix4d().SetRotate(Gf.Rotation(rotation))
    mount.SetTranslateOnly(Gf.Vec3d(*settings["hand_mount_position_m"]))
    local_anchor = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*settings["hand_mount_local_m"]))
    op = hand.AddTransformOp(opSuffix="mount")
    op.Set(
        local_anchor.GetInverse()
        * mount
        * wrist
        * cache.GetLocalToWorldTransform(robot.GetPrim()).GetInverse()
    )
    hand.SetXformOpOrder([op])
    joint = UsdPhysics.FixedJoint.Define(stage, robot_path + "/HandMount")
    joint.CreateBody0Rel().SetTargets([robot_path + "/panda_link8"])
    joint.CreateBody1Rel().SetTargets(
        [robot_path + "/Hand/" + settings["hand_root_body"]]
    )
    joint.CreateLocalPos0Attr(Gf.Vec3f(*settings["hand_mount_position_m"]))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*settings["hand_mount_local_m"]))
    joint.CreateLocalRot0Attr(Gf.Quatf(rotation))
    joint.CreateLocalRot1Attr(Gf.Quatf(1))
    joint.CreateCollisionEnabledAttr(False)


def _add_robot(stage, robot_config, robot_path=ROBOT_PATH):
    if robot_config.get("backend") not in {"franka_probe", "franka_inspire"}:
        raise ValueError("This release includes probe and Inspire Hand embodiments")
    is_probe = robot_config.get("backend") == "franka_probe"
    is_vendor_hand = robot_config.get("backend") == "franka_inspire"
    hand_joints = robot_config.get("hand_joint_names", [] if is_probe else HAND_JOINTS)
    tip_link = robot_path + (
        "/Probe"
        if is_probe
        else "/Hand/" + robot_config.get("tip_body_name", "index_link_3")
    )
    base = robot_config.get("base_position_m", ROBOT_BASE)
    yaw = robot_config.get("base_yaw_deg", 180)
    tip_local = robot_config.get("tip_local_m", TIP_LOCAL)
    tip_radius = robot_config.get("tip_radius_m", TIP_RADIUS)
    fingertip_tool = robot_config.get("fingertip_tool", True)
    self_collisions = robot_config.get("self_collisions", False)
    robot = UsdGeom.Xform.Define(stage, robot_path)
    robot.GetPrim().GetReferences().AddReference(
        str(Path(robot_config.get("arm_usd_path", ARM)).resolve())
    )
    placement = robot.AddTransformOp(opSuffix="placement")
    base_transform = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw))
    base_transform.SetTranslateOnly(Gf.Vec3d(*base))
    placement.Set(base_transform)
    robot.SetXformOpOrder([placement])
    for name in ("panda_hand", "panda_leftfinger", "panda_rightfinger"):
        stage.GetPrimAtPath(f"{robot_path}/{name}").SetActive(False)
    stage.GetPrimAtPath(f"{robot_path}/panda_link8/panda_hand_joint").SetActive(False)
    anchor = UsdPhysics.FixedJoint.Get(stage, robot_path + "/rootJoint")
    # Original asset's body0 is the base; body1 is the world.
    anchor.CreateLocalPos1Attr(Gf.Vec3f(*base))
    anchor.CreateLocalRot1Attr(Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw).GetQuat()))
    if is_probe:
        _mount_probe(stage, robot, robot_config, robot_path)
    else:
        _mount_hand(stage, robot, robot_config, robot_path)
    robot.GetPrim().AddAppliedSchema("PhysxArticulationAPI")
    robot.GetPrim().CreateAttribute(
        "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool
    ).Set(self_collisions)
    robot.GetPrim().CreateAttribute(
        "physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int
    ).Set(32)
    robot.GetPrim().CreateAttribute(
        "physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int
    ).Set(8)
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(robot_path):
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)
            prim.AddAppliedSchema("PhysxRigidBodyAPI")
            prim.CreateAttribute(
                "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool
            ).Set(False)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            if not fingertip_tool and prim.GetName() in hand_joints:
                joint = UsdPhysics.RevoluteJoint(prim)
                low = math.radians(joint.GetLowerLimitAttr().Get()) + 0.002
                high = math.radians(joint.GetUpperLimitAttr().Get()) - 0.002
                index = hand_joints.index(prim.GetName())
                poses = {
                    "reset": robot_config["reset_hand_rad"],
                    **{
                        name: robot_config[name]
                        for name in (
                            "keyboard_rest_rad",
                            "mouse_open_rad",
                            "mouse_grip_seed_rad",
                        )
                        if name in robot_config
                    },
                }
                for pose, targets in poses.items():
                    if not low <= targets[index] <= high:
                        raise ValueError(
                            f"{pose}.{prim.GetName()} outside asset limits [{low}, {high}]"
                        )
            if is_vendor_hand and prim.GetName() in robot_config["mimic_joints"]:
                continue
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            arm_joint = prim.GetName() in ARM_JOINTS
            drive.CreateTypeAttr("force")
            drives = robot_config.get("drives", {})
            drive.CreateStiffnessAttr(
                drives.get("arm_stiffness", 10000)
                if arm_joint
                else drives.get("hand_stiffness", 12)
            )
            drive.CreateDampingAttr(
                drives.get("arm_damping", 150)
                if arm_joint
                else drives.get("hand_damping", 0.8)
            )
            drive.CreateMaxForceAttr(
                drives.get("arm_max_force", [87, 87, 87, 87, 12, 12, 12])[
                    ARM_JOINTS.index(prim.GetName())
                ]
                if arm_joint and prim.GetName() in ARM_JOINTS[:4]
                else drives.get("arm_max_force", [87, 87, 87, 87, 12, 12, 12])[
                    ARM_JOINTS.index(prim.GetName())
                ]
                if arm_joint
                else drives.get("hand_max_force", 0.5)
            )
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute(
                "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
            ).Set(0.0002)
            prim.CreateAttribute(
                "physxCollision:restOffset", Sdf.ValueTypeNames.Float
            ).Set(0)
    if not is_probe and not is_vendor_hand:
        # The legacy tool remains opt-in for new profiles and on by default for old jobs.
        # Native-hand profiles use the vendor collision meshes, without added geometry.
        tip = UsdGeom.Sphere.Define(stage, tip_link + "/PrecisionPad")
        tip.CreateRadiusAttr(tip_radius)
        tip.AddTranslateOp().Set(Gf.Vec3d(*tip_local))
        tip.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.35, 0.45)])
        stem = UsdGeom.Cylinder.Define(stage, tip_link + "/PadStem")
        stem.CreateRadiusAttr(0.0015)
        stem.CreateHeightAttr(0.044)
        stem.CreateAxisAttr("X")
        stem.AddTranslateOp().Set(
            Gf.Vec3d(tip_local[0] - 0.0215, tip_local[1], tip_local[2])
        )
        stem.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.35, 0.45)])
        UsdPhysics.CollisionAPI.Apply(tip.GetPrim())
        tip.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        tip.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.00015)
        tip.GetPrim().CreateAttribute(
            "physxCollision:restOffset", Sdf.ValueTypeNames.Float
        ).Set(0)
        mat = UsdShade.Material.Define(stage, "/World/FingertipMaterial")
        physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        physics.CreateStaticFrictionAttr(1.0)
        physics.CreateDynamicFrictionAttr(0.8)
        physics.CreateRestitutionAttr(0)
        UsdShade.MaterialBindingAPI.Apply(tip.GetPrim()).Bind(
            mat, materialPurpose="physics"
        )
        if not fingertip_tool:
            stage.RemovePrim(tip_link + "/PrecisionPad")
            stage.RemovePrim(tip_link + "/PadStem")
            stage.RemovePrim("/World/FingertipMaterial")
    return {
        "path": robot_path,
        "backend": robot_config.get("backend", "franka_allegro"),
        "arm_joint_names": ARM_JOINTS,
        "hand_joint_names": hand_joints,
        "all_hand_joint_names": robot_config.get("all_hand_joint_names", hand_joints),
        "tip_link": tip_link,
        "tip_local_m": tip_local,
        "tip_radius_m": tip_radius,
        "robot_base_m": list(base),
        "robot_base_yaw_deg": yaw,
        "fingertip_tool": fingertip_tool,
        "self_collisions": self_collisions,
    }


def apply_keyboard_buttons(stage, keyboard_config: dict):
    """Optionally set each key's quasi-static force at its press threshold.

    The force excludes the key's own downward weight. Unspecified settings leave
    the original asset untouched, including historical benchmark snapshots.
    """
    spec = keyboard_config.get("buttons")
    if not spec:
        return None
    metadata = json.loads(Path(keyboard_config.get(
        "metadata_path", ROOT / "assets/keyboard/keyboard.json"
    )).read_text())
    params = metadata["parameters"]
    press = float(keyboard_config.get("device", {}).get("press_m", 0.002))
    force = float(spec["operating_force_N"])
    travel = float(params["travel_m"])
    if not (math.isfinite(force) and force > 0 and 0 < press < travel):
        raise ValueError("Invalid keyboard operating force or press threshold")
    drives = []
    for key in metadata["keys"]:
        mass = float(key["mass_kg"])
        stiffness = (force + mass * 9.81) / press
        damping = 2 * float(params["damping_ratio"]) * math.sqrt(stiffness * mass)
        prim = stage.GetPrimAtPath("/World" + key["joint_path"])
        drive = UsdPhysics.DriveAPI.Get(prim, "linear")
        if not prim.IsValid() or not drive:
            raise ValueError("Keyboard key drive missing: " + key["key_id"])
        limit = drive.GetMaxForceAttr().Get()
        if limit is not None and stiffness * travel > float(limit):
            raise ValueError("Keyboard force exceeds drive maxForce at full travel: " + key["key_id"])
        drives.append((drive, stiffness, damping))
    for drive, stiffness, damping in drives:
        drive.GetStiffnessAttr().Set(stiffness)
        drive.GetDampingAttr().Set(damping)
    return {"operating_force_N": force, "press_m": press, "key_count": len(drives)}


def apply_mouse_buttons(stage, mouse_config: dict):
    """Optional mouse-switch force (``assets.mouse.buttons.operating_force_N``), 2026-11-12.

    Without the key the asset drives are untouched (benchmark v1 / all published results:
    600 N/m, finger force ~0.27 N at the 0.55 mm press threshold, ~0.09 N at release).
    With it, the left/right button drive stiffness is set so that the finger force needed to
    reach ``device.press_m`` equals ``operating_force_N`` (the button's own weight helps the
    press); damping keeps the asset damping ratio. Returns the applied values, else None.
    """
    spec = mouse_config.get("buttons")
    if not spec:
        return None
    metadata = json.loads(
        Path(mouse_config.get("metadata_path", ROOT / "assets/mouse/mouse.json")).read_text()
    )
    params = metadata["parameters"]
    device = mouse_config.get("device", {})
    press = float(device.get("press_m", 0.00055))
    release = float(device.get("release_m", 0.00025))
    mass = float(params["button_mass_kg"])
    weight = mass * 9.81
    force = float(spec["operating_force_N"])
    if not (math.isfinite(force) and force > 0 and 0 <= release < press < float(params["button_travel_m"])):
        raise ValueError("Invalid mouse operating force or switch thresholds")
    stiffness = (force + weight) / press
    damping = 2 * float(params["damping_ratio"]) * math.sqrt(stiffness * mass)
    applied = {}
    for name in ("left", "right"):
        prim = stage.GetPrimAtPath("/World" + metadata["buttons"][name])
        drive = UsdPhysics.DriveAPI.Get(prim, "linear")
        if not prim.IsValid() or not drive:
            raise ValueError("Mouse button drive missing: " + name)
        limit = drive.GetMaxForceAttr().Get()
        if limit is not None and stiffness * float(params["button_travel_m"]) > float(limit):
            raise ValueError("Mouse button force exceeds the drive maxForce at full travel")
        drive.GetStiffnessAttr().Set(stiffness)
        drive.GetDampingAttr().Set(damping)
        applied[name] = str(prim.GetPath())
    return {
        "operating_force_N": force,
        "release_force_N": round(stiffness * release - weight, 4),
        "stiffness_N_m": round(stiffness, 2),
        "damping_N_s_m": round(damping, 4),
        "press_m": press,
        "release_m": release,
        "joints": applied,
    }


def build_robot_scene(path: Path, config=None) -> dict:
    if config is None:
        from generation.config import load_embodiment
        config = load_embodiment("common/franka_probe.yaml")
    assets = config.get("assets", {})
    robot_config = config.get("robot", {})
    scene_config = config.get("scene", {})
    keyboard_config = assets.get("keyboard", {})
    mouse_config = assets.get("mouse", {})
    eye_config = scene_config.get("eye_camera", {})
    eye_position = eye_config.get("position_m", EYE_POSITION)
    eye_look_at = eye_config.get("look_at_m", EYE_LOOK_AT)
    eye_resolution = eye_config.get("resolution", EYE_RESOLUTION)
    build_scene(
        path,
        asset=Path(keyboard_config.get("usd_path", DEFAULT_ASSET)),
        mouse_asset=Path(mouse_config.get("usd_path", DEFAULT_MOUSE_ASSET)),
        table_material=scene_config.get("table_material"),
    )
    stage = Usd.Stage.Open(str(path))
    monitor_config = build_monitor(stage, assets.get("monitor"))
    keyboard_buttons = apply_keyboard_buttons(stage, keyboard_config)
    mouse_buttons = apply_mouse_buttons(stage, mouse_config)
    keyboard_position = keyboard_config.get("position_m", [0, 0, 0])
    UsdGeom.Xformable(stage.GetPrimAtPath("/World/Keyboard")).AddTranslateOp().Set(
        Gf.Vec3d(*keyboard_position)
    )
    UsdPhysics.FixedJoint.Get(
        stage, "/World/Keyboard/Joints/BaseMount"
    ).CreateLocalPos0Attr(Gf.Vec3f(*keyboard_position))
    stage.GetPrimAtPath("/World/Pusher").SetActive(False)
    # Keys have fixed XY footprints and one vertical DOF. Use stable outer hull
    # contacts instead of hollow-CAD decomposition, and suppress internal key
    # contacts; every key still collides with the robot and emits its own events.
    keyboard_root = stage.GetPrimAtPath("/World/Keyboard/Joints/BaseMount")
    keyboard_root.GetAttribute("physxArticulation:enabledSelfCollisions").Set(False)
    for prim in stage.Traverse():
        if (
            str(prim.GetPath()).startswith("/World/Keyboard/Keys/")
            and prim.GetName() == "Collider"
        ):
            UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr("convexHull")
    # Extra separation for the hand's folded fingers beside the numpad.
    UsdGeom.Xformable(stage.GetPrimAtPath("/World/Mouse")).GetOrderedXformOps()[0].Set(
        Gf.Vec3d(*mouse_config.get("position_m", [0.34, -0.015, 0]))
    )
    if robot_config.get("backend") == "dual_franka":
        robots = {
            side: _add_robot(stage, settings, f"/World/Robots/{side.capitalize()}")
            for side, settings in robot_config["arms"].items()
        }
    else:
        robots = {"single": _add_robot(stage, robot_config)}
    # Camera sees the actual rendered monitor, at the same aspect ratio as the VM.
    screen_camera = UsdGeom.Camera.Define(stage, "/World/ScreenCamera")
    screen_camera.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(
            Gf.Vec3d(
                0,
                monitor_config["panel_center_m"][1] - 0.25,
                monitor_config["panel_center_m"][2],
            ),
            Gf.Vec3d(*monitor_config["panel_center_m"]),
            Gf.Vec3d(0, 0, 1),
        )
        .GetInverse()
    )
    screen_camera.CreateHorizontalApertureAttr(20.955)
    screen_camera.CreateVerticalApertureAttr(20.955 * 1080 / 1920)
    screen_camera.CreateFocalLengthAttr(
        20.955 * 0.25 / monitor_config["panel_size_m"][0]
    )
    screen_camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10))
    # A fixed observer at a seated person's eye position. The full raster is
    # passed to the policy, with physical occlusion and no screen crop.
    eye = UsdGeom.Camera.Define(stage, "/World/EyeCamera")
    eye.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye_position), Gf.Vec3d(*eye_look_at), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    eye.CreateHorizontalApertureAttr(20.955)
    eye.CreateVerticalApertureAttr(20.955 * eye_resolution[1] / eye_resolution[0])
    eye.CreateHorizontalApertureOffsetAttr(
        eye_config.get("horizontal_aperture_offset_mm", 0)
    )
    eye.CreateVerticalApertureOffsetAttr(
        eye_config.get("vertical_aperture_offset_mm", 0)
    )
    eye.CreateFocalLengthAttr(eye_config.get("focal_length_mm", 12))
    eye.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10))
    top_config = scene_config.get("top_camera", {})
    top_resolution = top_config.get("resolution", [1280, 720])
    if top_config.get("enabled", False):
        top = UsdGeom.Camera.Define(stage, "/World/TopCamera")
        top.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*top_config.get("position_m", [0, -0.06, 0.9])),
                Gf.Vec3d(*top_config.get("look_at_m", [0, -0.03, 0.02])),
                Gf.Vec3d(0, 1, 0),
            )
            .GetInverse()
        )
        top.CreateHorizontalApertureAttr(20.955)
        top.CreateVerticalApertureAttr(20.955 * top_resolution[1] / top_resolution[0])
        top.CreateFocalLengthAttr(top_config.get("focal_length_mm", 17))
        top.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10))
    table = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Table"))
    for op in table.GetOrderedXformOps():
        if op.GetOpType() == UsdGeom.XformOp.TypeScale:
            op.Set(Gf.Vec3f(*scene_config.get("table_size_m", [1.20, 0.9, 0.03])))
    camera = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Camera"))
    scene_camera = scene_config.get("scene_camera", {})
    camera.GetOrderedXformOps()[0].Set(
        Gf.Matrix4d()
        .SetLookAt(
            Gf.Vec3d(*scene_camera.get("position_m", [0.85, -1.15, 0.85])),
            Gf.Vec3d(*scene_camera.get("look_at_m", [0, -0.12, 0.25])),
            Gf.Vec3d(0, 0, 1),
        )
        .GetInverse()
    )
    from physics_checks import audit_physics

    audit = audit_physics(stage, config)
    path.with_name("physics_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    stage.GetRootLayer().Save()
    errors = [e for prim in stage.Traverse() for e in prim.GetPrimIndex().localErrors]
    if errors:
        raise RuntimeError(str(errors))
    primary = next(iter(robots.values()))
    is_probe = primary["backend"] == "franka_probe"
    fingertip_tool = primary["fingertip_tool"]
    self_collisions = primary["self_collisions"]
    return {
        **primary,
        "robots": robots,
        "monitor": monitor_config,
        "keyboard_buttons": keyboard_buttons,
        "mouse_buttons": mouse_buttons,
        "eye_camera": {
            "path": "/World/EyeCamera",
            "role": eye_config.get("role", "workstation"),
            "position_m": eye_position,
            "look_at_m": eye_look_at,
            "resolution": list(eye_resolution),
            "horizontal_aperture_mm": 20.955,
            "focal_length_mm": eye_config.get("focal_length_mm", 12),
            "horizontal_aperture_offset_mm": eye_config.get(
                "horizontal_aperture_offset_mm", 0
            ),
            "vertical_aperture_offset_mm": eye_config.get(
                "vertical_aperture_offset_mm", 0
            ),
        },
        "top_camera": {
            "path": "/World/TopCamera",
            "role": top_config.get("role", "manipulation"),
            "position_m": top_config.get("position_m", [0, -0.06, 0.9]),
            "look_at_m": top_config.get("look_at_m", [0, -0.03, 0.02]),
            "resolution": list(top_resolution),
            "horizontal_aperture_mm": 20.955,
            "focal_length_mm": top_config.get("focal_length_mm", 17),
        }
        if top_config.get("enabled", False)
        else None,
        "backend": robot_config.get("backend", "franka_allegro"),
        "precision_pad": "Rigid wrist-mounted probe with spherical contact tip"
        if is_probe
        else "3 mm rubber spherical tip on a 44 mm stem rigidly attached to index distal link"
        if fingertip_tool
        else None,
        "fingertip_tool": fingertip_tool,
        "contact_mode": "tool"
        if fingertip_tool
        else robot_config.get("interaction_mode", "original_fingertip"),
        "self_collisions": self_collisions,
        "keyboard_collision": "outer convex hulls; internal key contacts disabled for vertical guides; robot contacts retained",
        "actuation": "dynamic joint position drives",
    }


if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(ROOT))
    from generation.config import load_embodiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build_robot_scene(args.output, load_embodiment(args.profile)), indent=2
        )
    )
