"""Retry incomplete provider responses in live frozen workers via their control file."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import psutil

from recovery import Ownership, live_worker, write_json


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def retry_blocked(simulation, *, now, retry_delay, previous_retry):
    progress = read_json(simulation / "progress.json")
    if (
        progress.get("status") != "provider_blocked"
        or progress.get("error_kind") != "generation_incomplete"
        or now - previous_retry < retry_delay
    ):
        return None
    worker = live_worker(simulation)
    if worker is None:
        return None
    control = simulation / "control.json"
    action = read_json(control).get("action")
    if action not in (None, "retry"):
        return None
    # Do not reissue a command for the same blocked response before the worker
    # consumes it; the frozen worker checks that control's timestamp changed.
    blocked_at = progress.get("updated_at", 0)
    if control.exists() and control.stat().st_mtime > blocked_at:
        return None
    event = {
        "action": "retry",
        "source": "auto_retry_provider",
        "at": now,
        "worker_pid": worker.pid,
        "simulation": str(simulation),
        "model_steps": progress.get("model_steps"),
        "model_calls": progress.get("model_calls"),
        "error_kind": progress.get("error_kind"),
        "error_details": progress.get("error_details"),
    }
    write_json(control, event)
    return event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--retry-delay", type=float, default=60)
    parser.add_argument("--poll-seconds", type=float, default=2)
    args = parser.parse_args()
    if not 1 <= args.retry_delay <= 3600 or not 0.5 <= args.poll_seconds <= 60:
        parser.error("retry delay must be 1–3600 s and poll interval 0.5–60 s")
    cohort = args.cohort.resolve()
    if not (cohort / "state.json").is_file():
        parser.error("cohort must contain state.json")
    artifacts = cohort / "provider_retry_control"
    artifacts.mkdir(exist_ok=True)
    owner = Ownership(artifacts / ".controller.lock")
    events_path = artifacts / "events.jsonl"
    previous_retries = {}
    if events_path.exists():
        for line in events_path.read_text().splitlines():
            event = json.loads(line)
            previous_retries[event["simulation"]] = event["at"]
    write_json(artifacts / "policy.json", {
        "policy": "automatically_retry_generation_incomplete",
        "retry_delay_s": args.retry_delay,
        "poll_seconds": args.poll_seconds,
        "interface": "existing frozen worker control.json action=retry",
        "incomplete_output_executed": False,
        "frozen_source_modified": False,
        "controller_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    write_json(artifacts / "controller.json", {
        "pid": os.getpid(), "create_time": psutil.Process().create_time(),
        "started_at": time.time(),
    })
    status = "running"
    try:
        while True:
            state = read_json(cohort / "state.json")
            rows = state.get("runs", [])
            if rows and not any(row.get("status") in {"running", "queued", "pending"} for row in rows):
                status = "finished"
                break
            for row in rows:
                directory = row.get("directory")
                if row.get("status") != "running" or not directory:
                    continue
                simulation = (cohort / directory / "simulation").resolve()
                if not simulation.is_relative_to(cohort):
                    raise ValueError("Task directory escapes cohort")
                now = time.time()
                event = retry_blocked(
                    simulation, now=now, retry_delay=args.retry_delay,
                    previous_retry=previous_retries.get(str(simulation), 0),
                )
                if event:
                    with events_path.open("a") as stream:
                        stream.write(json.dumps(event) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    previous_retries[str(simulation)] = now
                    print(json.dumps(event), flush=True)
            time.sleep(args.poll_seconds)
    finally:
        write_json(artifacts / "status.json", {"status": status, "ended_at": time.time()})
        owner.close()


if __name__ == "__main__":
    main()
