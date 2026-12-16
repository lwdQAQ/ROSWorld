"""Unfiltered own-body contact sensors for every rigid hand/tool link."""

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def finger_references(hand_side):
    path = (Path(__file__).resolve().parents[1]
            / "assets/robots/InspireHand/finger_references.json")
    return json.loads(path.read_text())["hands"][hand_side]["references"]


def finger_reference_poses(env, side):
    """Measured poses of five source-URDF tip frames, without device information."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    result = {}
    hand_side = env.arm_settings[side]["hand_side"]
    for digit, reference in finger_references(hand_side).items():
        view = env.hand_contact_views[side][reference["body"]]
        positions, wxyz = view.get_world_poses()
        rotation = Rotation.from_quat(np.asarray(wxyz[0])[[1, 2, 3, 0]])
        local_rotation = Rotation.from_quat(reference["local_quaternion_xyzw"])
        result[digit] = {
            "position_m": (
                positions[0] + rotation.apply(reference["local_position_m"])
            ).tolist(),
            "quaternion_xyzw": (rotation * local_rotation).as_quat().tolist(),
        }
    return result


def hand_body_paths(stage, info):
    """Discover composed rigid bodies, including the palm and all finger segments."""
    from pxr import Usd, UsdPhysics

    root_path = info["path"] + (
        "/Probe" if info["backend"] == "franka_probe" else "/Hand"
    )
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"Missing hand/tool root: {root_path}")
    paths = {}
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False:
            continue
        path = str(prim.GetPath())
        name = path[len(root_path) + 1:] or prim.GetName()
        paths[name] = path
    if info["tip_link"] not in paths.values():
        raise RuntimeError(f"Tracked tip is not an enabled hand/tool body: {info['tip_link']}")
    return dict(sorted(paths.items()))


def create_hand_contact_views(stage, arm_infos, tips, view_type):
    """Author all contact schemas before physics starts; reuse the tracked tip view."""
    result = {}
    for side, info in arm_infos.items():
        result[side] = {
            name: tips[side] if path == info["tip_link"] else view_type(
                prim_paths_expr=path,
                name=f"hand_contact_{side}_{name.replace('/', '_')}",
                reset_xform_properties=False,
                track_contact_forces=True,
            )
            for name, path in hand_body_paths(stage, info).items()
        }
    return result


def hand_contact_forces(env, side):
    """World-axis net contact force (N) per link, without contacted-object identity."""
    return {
        name: view.get_net_contact_forces(dt=env.physics_dt)[0].tolist()
        for name, view in env.hand_contact_views[side].items()
    }
