"""Portable host/runtime selection and vendored provenance."""

import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def isaac_python():
    value = os.environ.get("ISAAC_SIM_PYTHON")
    if value:
        return Path(value).expanduser().resolve()
    found = shutil.which("python.sh")
    return Path(found) if found else ROOT / "external/isaac-sim/python.sh"


def osworld_revision():
    return json.loads((ROOT / "OSWorld/UPSTREAM.json").read_text())["commit"]


def asset_hashes():
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((ROOT / "assets").rglob("*"))
        if p.is_file()
    }
