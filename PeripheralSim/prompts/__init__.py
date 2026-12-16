"""Load editable prompt assets selected by robot model; no motion or API code."""

import json
from pathlib import Path
from string import Template

from robot_model import robot_kind

ROOT = Path(__file__).resolve().parent


def prompt_spec(robot):
    catalog = json.loads((ROOT / "catalog.json").read_text())
    name = robot_kind(robot)
    default = "default_dual" if "arms" in robot else "default_single"
    return catalog["robots"].get(name, catalog["robots"][default])


def system_prompt(robot, stage1=False, language="en"):
    spec = prompt_spec(robot)
    text = (ROOT / spec[language]).read_text()
    if spec.get("template"):
        context = {"hand_targets": json.dumps(robot.get("hand_target_rad", []))}
        context.update({side + "_hand_targets": json.dumps(arm.get("hand_target_rad", []))
                        for side, arm in robot.get("arms", {}).items()})
        text = Template(text).substitute(context)
    if stage1 and spec.get("stage1"):
        text += (ROOT / spec["stage1"]).read_text()
    return text


def image_labels(robot, camera):
    labels = json.loads((ROOT / "catalog.json").read_text())["image_labels"]
    labels.update(prompt_spec(robot).get("image_labels", {}))
    return labels["monitor" if camera.get("role") == "monitor" else "eye"], labels["top"]


def source_files():
    """Prompt text and mapping are part of the frozen evaluation sources."""
    return sorted(p for p in ROOT.rglob("*") if p.suffix in {".txt", ".json", ".py"})
