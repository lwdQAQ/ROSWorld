"""Simulation sanity limits, deliberately not claims of real-device calibration."""

import math

from pxr import UsdPhysics


def audit_physics(stage, config=None):
    config = config or {}
    errors, masses, joints, materials = [], {}, {}, {}
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        peripheral = path.startswith(("/World/Mouse/", "/World/Keyboard/"))
        if peripheral and prim.HasAPI(UsdPhysics.MassAPI):
            api = UsdPhysics.MassAPI(prim)
            mass = api.GetMassAttr().Get()
            inertia = api.GetDiagonalInertiaAttr().Get()
            masses[path] = mass
            if not mass or not math.isfinite(mass) or mass <= 0:
                errors.append(f"Invalid mass at {path}")
            if inertia is not None and any(
                not math.isfinite(x) or x <= 0 for x in inertia
            ):
                errors.append(f"Invalid inertia at {path}")
        if peripheral and prim.IsA(UsdPhysics.PrismaticJoint):
            joint = UsdPhysics.PrismaticJoint(prim)
            lower, upper = (
                joint.GetLowerLimitAttr().Get(),
                joint.GetUpperLimitAttr().Get(),
            )
            drive = UsdPhysics.DriveAPI(prim, "linear")
            k, damping = drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get()
            travel = upper - lower
            device = "mouse" if path.startswith("/World/Mouse/") else "keyboard"
            settings = config.get("assets", {}).get(device, {}).get("device", {})
            press = settings.get("press_m", 0.00055 if device == "mouse" else 0.002)
            release = settings.get("release_m", 0.00025 if device == "mouse" else 0.001)
            joints[path] = {
                "travel_m": travel,
                "stiffness_N_m": k,
                "damping_N_s_m": damping,
                "spring_force_at_press_N": k * press,
                "spring_force_at_bottom_N": k * travel,
            }
            if not (
                0 <= release < press < travel <= 0.01
                and 10 <= k <= 10000
                and math.isfinite(damping)
                and 0 < damping <= 100
            ):
                errors.append(f"Invalid travel/threshold/return drive at {path}")
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            api = UsdPhysics.MaterialAPI(prim)
            static, dynamic, restitution = (
                api.GetStaticFrictionAttr().Get(),
                api.GetDynamicFrictionAttr().Get(),
                api.GetRestitutionAttr().Get(),
            )
            if not all(
                x is not None and math.isfinite(x)
                for x in (static, dynamic, restitution)
            ):
                errors.append(f"Nonfinite contact material at {path}")
                continue
            materials[path] = {
                "static_friction": static,
                "dynamic_friction": dynamic,
                "restitution": restitution,
            }
            if not (0 <= dynamic <= static <= 2 and 0 <= restitution <= 0.2):
                errors.append(
                    f"Contact material outside desktop manipulation bounds at {path}"
                )
    totals = {
        name: sum(
            m for path, m in masses.items() if path.startswith("/World/" + name + "/")
        )
        for name in ("Mouse", "Keyboard")
    }
    if not 0.03 <= totals["Mouse"] <= 0.3:
        errors.append("Mouse total mass outside 30–300 g sanity range")
    if not 0.2 <= totals["Keyboard"] <= 3:
        errors.append("Keyboard total mass outside 0.2–3 kg sanity range")
    feet = materials.get("/World/Mouse/Materials/Feet", {})
    if not (
        0.03 <= feet.get("dynamic_friction", -1) <= 0.5
        and feet.get("static_friction", -1) <= 0.8
    ):
        errors.append("Mouse feet outside sliding surface sanity range")
    report = {
        "passed": not errors,
        "errors": errors,
        "mass_kg": totals,
        "materials": materials,
        "linear_joints": joints,
        "scope": "Configured simulation sanity bounds; not measured hardware parameters",
        "keyboard_base": "world-fixed fixture; keyboard sliding is not modeled",
    }
    if errors:
        raise ValueError("Physics preflight failed: " + "; ".join(errors))
    return report
