"""A desk monitor with a textured front panel, enclosure and static colliders."""

from __future__ import annotations

import math

from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

PANEL_WIDTH = 0.7965
PANEL_HEIGHT = 0.448
PANEL_Y = 0.28
PANEL_CENTER_Z = 0.39


def build_monitor(stage, config=None) -> dict:
    config = config or {}
    width = config.get("panel_width_m", PANEL_WIDTH)
    height = config.get("panel_height_m", PANEL_HEIGHT)
    panel_y = config.get("panel_y_m", PANEL_Y)
    center_z = config.get("panel_center_z_m", PANEL_CENTER_Z)
    UsdGeom.Xform.Define(stage, "/World/Monitor")

    def box(name, center, size, color, metallic=0.0):
        cube = UsdGeom.Cube.Define(stage, "/World/Monitor/" + name)
        cube.CreateSizeAttr(1)
        cube.AddTranslateOp().Set(Gf.Vec3d(*center))
        cube.AddScaleOp().Set(Gf.Vec3d(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        mat = UsdShade.Material.Define(stage, "/World/Monitor/Materials/" + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*color)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.48)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)

    # The existing /World/Screen material/UV path remains compatible with the
    # VM texture bridge. Its panel is just in front of the solid bezel body.
    screen = UsdGeom.Mesh.Get(stage, "/World/Screen")
    x = width / 2
    z0, z1 = center_z - height / 2, center_z + height / 2
    screen.GetPointsAttr().Set(
        [(-x, panel_y, z0), (x, panel_y, z0), (x, panel_y, z1), (-x, panel_y, z1)]
    )
    box(
        "Bezel",
        (0, panel_y + 0.021, center_z),
        (width + 0.022, 0.038, height + 0.025),
        (0.018, 0.020, 0.025),
    )
    box(
        "Back",
        (0, panel_y + 0.052, center_z),
        (width - 0.02, 0.035, height - 0.02),
        (0.036, 0.04, 0.048),
    )
    box(
        "Stand",
        (0, panel_y + 0.066, 0.125),
        (0.060, 0.046, 0.210),
        (0.095, 0.10, 0.115),
        0.65,
    )
    box(
        "Base",
        (0, panel_y + 0.05, 0.01),
        (0.28, 0.22, 0.020),
        (0.055, 0.06, 0.07),
        0.35,
    )
    led = UsdGeom.Sphere.Define(stage, "/World/Monitor/PowerLED")
    led.CreateRadiusAttr(0.0017)
    led.AddTranslateOp().Set(Gf.Vec3d(x - 0.018, panel_y, z0 - 0.007))
    led.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.75, 0.3)])
    return {
        "diagonal_inch": math.hypot(width, height) / 0.0254,
        "panel_size_m": [width, height],
        "panel_center_m": [0, panel_y, center_z],
        "static_colliders": ["Bezel", "Back", "Stand", "Base"],
    }
