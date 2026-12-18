"""CPU-only checks for interactive configuration and peripheral force wiring."""
import ast
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
INTERACTIVE = ROOT / "integrations/anydive/rosworld"
spec = importlib.util.spec_from_file_location("deployment", INTERACTIVE / "deployment.py")
deployment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deployment)


class Attribute:
    def __init__(self, value=None):
        self.value = value

    def Get(self):
        return self.value

    def Set(self, value):
        self.value = value


class Drive:
    def __init__(self):
        self.limit, self.stiffness, self.damping = Attribute(2.0), Attribute(), Attribute()

    def GetMaxForceAttr(self): return self.limit
    def GetStiffnessAttr(self): return self.stiffness
    def GetDampingAttr(self): return self.damping


class Prim:
    def __init__(self, path):
        self.path, self.drive = path, Drive()

    def IsValid(self): return True
    def GetPath(self): return self.path


class Stage:
    def __init__(self): self.prims = {}

    def GetPrimAtPath(self, path):
        return self.prims.setdefault(path, Prim(path))


def force_functions():
    """Execute the actual scene functions with USD drive objects replaced by fakes."""
    source = (ROOT / "PeripheralSim/robot_scene.py").read_text()
    tree = ast.parse(source)
    names = {"apply_keyboard_buttons", "apply_mouse_buttons"}
    subset = ast.Module(body=[x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names], type_ignores=[])
    fake_usd = SimpleNamespace(DriveAPI=SimpleNamespace(Get=lambda prim, kind: prim.drive))
    namespace = {"ROOT": ROOT, "Path": Path, "json": json, "math": math, "UsdPhysics": fake_usd}
    exec(compile(subset, "robot_scene.py", "exec"), namespace)
    return namespace


class ConfigTests(unittest.TestCase):
    def test_all_interactive_profiles_resolve(self):
        for filename, embodiment in (("rosworld.yaml", "franka_probe"), ("dual.yaml", "dual_x5")):
            config = deployment.read_config(INTERACTIVE / filename)
            deployment.configure(config, INTERACTIVE)
            self.assertEqual(config["execution"]["embodiment"], embodiment)
            self.assertEqual(config["paths"]["rosworld_root"], ROOT)
            scene = deployment.load_scene(config)
            self.assertTrue(Path(scene["assets"]["keyboard"]["usd_path"]).is_file())
            self.assertEqual(scene["assets"]["mouse"]["device"]["dpi"], 400)
            self.assertEqual(config["interaction"]["max_steps"], 300)
        config = deployment.read_config(INTERACTIVE / "rosworld.yaml")
        config["execution"]["embodiment"] = "dual_franka_inspire"
        deployment.configure(config, INTERACTIVE)
        self.assertEqual(deployment.load_scene(config)["robot"]["backend"], "dual_franka")

    def test_force_settings_modify_drives_and_preserve_defaults(self):
        functions = force_functions()
        keyboard = json.loads((ROOT / "assets/keyboard/keyboard.json").read_text())
        mouse = json.loads((ROOT / "assets/mouse/mouse.json").read_text())
        stage = Stage()
        self.assertIsNone(functions["apply_keyboard_buttons"](stage, {}))
        self.assertIsNone(functions["apply_mouse_buttons"](stage, {}))
        self.assertFalse(stage.prims)
        result = functions["apply_keyboard_buttons"](stage, {
            "buttons": {"operating_force_N": 0.45}, "device": {"press_m": 0.002}
        })
        self.assertEqual(result["key_count"], 104)
        key = keyboard["keys"][0]
        drive = stage.GetPrimAtPath("/World" + key["joint_path"]).drive
        self.assertAlmostEqual(drive.stiffness.value * 0.002 - key["mass_kg"] * 9.81, 0.45)
        result = functions["apply_mouse_buttons"](stage, {
            "buttons": {"operating_force_N": 0.8},
            "device": {"press_m": 0.00055, "release_m": 0.00021},
        })
        self.assertEqual(result["operating_force_N"], 0.8)
        drive = stage.GetPrimAtPath("/World" + mouse["buttons"]["left"]).drive
        self.assertAlmostEqual(drive.stiffness.value * 0.00055 - mouse["parameters"]["button_mass_kg"] * 9.81, 0.8)
        with self.assertRaises(ValueError):
            functions["apply_keyboard_buttons"](Stage(), {"buttons": {"operating_force_N": -1}})
        with self.assertRaises(ValueError):
            functions["apply_mouse_buttons"](Stage(), {"buttons": {"operating_force_N": 0}})


if __name__ == "__main__":
    unittest.main()
