"""Guest-side durable receipts prevent replay of physical input after uncertain HTTP delivery."""

import fcntl
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/tmp/peripheralsim_delivery")


def write(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def receipt(identity):
    path = ROOT / (identity + ".json")
    return json.loads(path.read_text()) if path.exists() else None


def deliver(identity, events, keep_held=False, carry=None):
    if len(identity) != 32 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Invalid delivery ID")
    from peripheralsim_mouse_input import dispatch

    ROOT.mkdir(exist_ok=True)
    digest = hashlib.sha256(json.dumps(events, sort_keys=True).encode()).hexdigest()
    path = ROOT / (identity + ".json")
    with (ROOT / (identity + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = receipt(identity)
        if prior:
            if prior["sha256"] != digest:
                raise RuntimeError("Delivery identity reused with different events")
            if prior["phase"] != "completed":
                raise RuntimeError("Input execution is uncertain; refusing replay")
            return prior["receipt"]
        write(path, {"phase": "started", "sha256": digest})
        result = dispatch(events, timed=True, keep_held=keep_held, carry=carry)
        write(path, {"phase": "completed", "sha256": digest, "receipt": result})
        return result
