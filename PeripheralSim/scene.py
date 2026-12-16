"""Compose existing keyboard assets into a metre-scale, Z-up USD scene."""

from __future__ import annotations

import argparse
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSET = ROOT / "assets/keyboard/keyboard.usdz"
DEFAULT_MOUSE_ASSET = ROOT / "assets/mouse/mouse.usdz"


def build_scene(
    path: Path,
    asset: Path = DEFAULT_ASSET,
    key_id: str = "A",
    *,
    mouse_asset: Path | None = None,
    mouse_position: tuple = (0.30, -0.015, 0),
    table_material: dict | None = None,
) -> dict:
    if not asset.is_file():
        raise FileNotFoundError(asset)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path.resolve()))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    keyboard = UsdGeom.Xform.Define(stage, "/World/Keyboard")
    keyboard.GetPrim().GetReferences().AddReference(str(asset.resolve()), "/Keyboard")
    if mouse_asset is not None:
        if not mouse_asset.is_file():
            raise FileNotFoundError(mouse_asset)
        mouse = UsdGeom.Xform.Define(stage, "/World/Mouse")
        mouse.GetPrim().GetReferences().AddReference(
            str(mouse_asset.resolve()), "/Mouse"
        )
        mouse.AddTranslateOp().Set(Gf.Vec3d(*mouse_position))
    # Keep the asset at origin: its world-fixed BaseMount assumes this pose.
    key_path = f"/World/Keyboard/Keys/Key_{key_id}"
    if not stage.GetPrimAtPath(key_path):
        raise ValueError(f"Unknown keyboard key: {key_id}")
    bbox = (
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"])
        .ComputeWorldBound(stage.GetPrimAtPath(key_path + "/Visual"))
        .ComputeAlignedRange()
    )
    center = (bbox.GetMin() + bbox.GetMax()) * 0.5
    top = bbox.GetMax()[2]
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    floor = UsdGeom.Cube.Define(stage, "/World/Table")
    floor.CreateSizeAttr(1)
    floor.AddTranslateOp().Set(Gf.Vec3d(0, 0.10, -0.015))
    floor.AddScaleOp().Set(Gf.Vec3f(0.9 if mouse_asset else 0.7, 0.6, 0.03))
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.3, 0.34, 0.38)])
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    surface = table_material or {
        "static_friction": 0.5,
        "dynamic_friction": 0.4,
        "restitution": 0.0,
    }
    table_mat = UsdShade.Material.Define(stage, "/World/TableMaterial")
    table_physics = UsdPhysics.MaterialAPI.Apply(table_mat.GetPrim())
    table_physics.CreateStaticFrictionAttr(surface["static_friction"])
    table_physics.CreateDynamicFrictionAttr(surface["dynamic_friction"])
    table_physics.CreateRestitutionAttr(surface["restitution"])
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(
        table_mat, materialPurpose="physics"
    )
    pusher = UsdGeom.Cube.Define(stage, "/World/Pusher")
    pusher.CreateSizeAttr(1)
    pusher.AddTranslateOp().Set(Gf.Vec3d(center[0], center[1], top + 0.013))
    pusher.AddScaleOp().Set(Gf.Vec3f(0.006))
    pusher.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.24, 0.1)])
    UsdPhysics.CollisionAPI.Apply(pusher.GetPrim())
    rigid = UsdPhysics.RigidBodyAPI.Apply(pusher.GetPrim())
    rigid.CreateKinematicEnabledAttr(True)
    pusher.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    pusher.GetPrim().CreateAttribute(
        "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
    ).Set(0.0002)
    pusher.GetPrim().CreateAttribute(
        "physxCollision:restOffset", Sdf.ValueTypeNames.Float
    ).Set(0)
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(800)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(
            Gf.Vec3d(0.38, -0.55, 0.48), Gf.Vec3d(0, 0.08, 0.10), Gf.Vec3d(0, 0, 1)
        )
        .GetInverse()
    )
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 10))
    camera.CreateFocalLengthAttr(18)
    if mouse_asset:
        camera.GetOrderedXformOps()[0].Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(0.50, -0.72, 0.55),
                Gf.Vec3d(0.08, 0.06, 0.08),
                Gf.Vec3d(0, 0, 1),
            )
            .GetInverse()
        )
    screen = UsdGeom.Mesh.Define(stage, "/World/Screen")
    screen.CreatePointsAttr(
        [
            (-0.192, 0.23, 0.06),
            (0.192, 0.23, 0.06),
            (0.192, 0.23, 0.276),
            (-0.192, 0.23, 0.276),
        ]
    )
    screen.CreateFaceVertexCountsAttr([4])
    screen.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    screen.CreateSubdivisionSchemeAttr("none")
    screen.CreateDoubleSidedAttr(True)
    uv = UsdGeom.PrimvarsAPI(screen).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    )
    uv.Set([(0, 0), (1, 0), (1, 1), (0, 1)])
    material = UsdShade.Material.Define(stage, "/World/ScreenMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/ScreenMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.05))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.08))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(screen.GetPrim()).Bind(material)
    reader = UsdShade.Shader.Define(stage, "/World/ScreenMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    texture = UsdShade.Shader.Define(stage, "/World/ScreenMaterial/Texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset)
    stage.GetRootLayer().Save()
    errors = [
        error for prim in stage.Traverse() for error in prim.GetPrimIndex().localErrors
    ]
    if errors:
        raise RuntimeError(str(errors))
    return {
        "key_id": key_id,
        "key_path": key_path,
        "joint_name": f"Joint_{key_id}",
        "pusher_position": [center[0], center[1], top + 0.013],
        "key_top_m": top,
    }


def update_screen(stage: Usd.Stage, png_path: Path) -> None:
    texture = UsdShade.Shader.Get(stage, "/World/ScreenMaterial/Texture")
    texture.GetInput("file").Set(Sdf.AssetPath(str(png_path.resolve())))
    shader = UsdShade.Shader.Get(stage, "/World/ScreenMaterial/Surface")
    shader.GetInput("emissiveColor").ConnectToSource(texture.ConnectableAPI(), "rgb")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/scene/scene.usda"))
    parser.add_argument("--key", default="A")
    parser.add_argument("--with-mouse", action="store_true")
    args = parser.parse_args()
    print(
        build_scene(
            args.output,
            key_id=args.key,
            mouse_asset=DEFAULT_MOUSE_ASSET if args.with_mouse else None,
        )
    )
