"""Durable action boundaries, cooperative pauses and exclusive process ownership."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class Ownership:
    def __init__(self, path):
        self.stream = Path(path).open("a+")  # noqa: SIM115 - lock lifetime spans the owning process
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.stream.close()
            raise RuntimeError("Another process owns this evaluation") from None

    def close(self):
        self.stream.close()


class UnsafeResume(RuntimeError):
    pass


def read_checkpoint(path):
    envelope = json.loads(Path(path).read_text())
    value = envelope["value"]
    digest = hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if digest != envelope["sha256"]:
        raise UnsafeResume("Checkpoint checksum mismatch")
    return value


def save_checkpoint(path, value):
    digest = hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    write_json(path, {"sha256": digest, "value": value})


class ActionJournal:
    def __init__(self, output):
        self.path = Path(output) / "action_transaction.json"

    def begin(self, identity, action):
        if os.getenv("ROSWORLD_MINIMAL_IO", "0") == "1":
            return
        write_json(
            self.path,
            {
                "phase": "executing",
                "identity": identity,
                "action": action,
                "at": time.time(),
            },
        )

    def complete(self, identity):
        if os.getenv("ROSWORLD_MINIMAL_IO", "0") == "1":
            return
        write_json(
            self.path, {"phase": "committed", "identity": identity, "at": time.time()}
        )

    def verify_resume(self, checkpoint):
        if not self.path.exists():
            return
        value = json.loads(self.path.read_text())
        # The checkpoint itself commits the action before journal completion.
        if (
            value["phase"] == "executing"
            and checkpoint.get("last_action_identity") != value["identity"]
        ):
            raise UnsafeResume(
                "A physical action may have partially executed; automatic replay is forbidden"
            )


def pause_requested(output):
    path = Path(output) / "control.json"
    try:
        return json.loads(path.read_text()).get("action") == "pause"
    except (FileNotFoundError, ValueError):
        return False


class CaptureUnavailable(RuntimeError):
    """Recoverable observation failure with no physical state transition."""


def live_worker(output):
    """Verify a surviving worker by PID, process start time and exact task output."""
    import psutil

    path = Path(output) / "worker.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    try:
        process = psutil.Process(value["pid"])
        command = process.cmdline()
        if (
            process.status() != psutil.STATUS_ZOMBIE
            and abs(process.create_time() - value["create_time"]) < 0.01
            and any(Path(arg).name == "run_robot_policy.py" for arg in command)
            and str(Path(output).resolve()) in command
        ):
            return process
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    return None
