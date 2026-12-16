"""Local health records; slow rendering never triggers action replay or a VM reset."""

import json
import time


def record(root, state, interval=1800):
    from recovery import write_json

    latest = root / "monitoring_latest.json"
    try:
        previous = json.loads(latest.read_text())
    except (FileNotFoundError, ValueError):
        previous = {}
    if time.time() - previous.get("at", 0) < interval:
        return
    rows = []
    for row in state["runs"]:
        if row["status"] != "running":
            continue
        progress_path = root / row["directory"] / "simulation/progress.json"
        try:
            progress = json.loads(progress_path.read_text())
        except (FileNotFoundError, ValueError):
            progress = {}
        rows.append(
            {
                "model": row["model"],
                "domain": row["domain"],
                "pid": row.get("pid"),
                "model_steps": progress.get("model_steps"),
                "api_attempts": progress.get("model_calls"),
                "policy_status": progress.get("status"),
                "error_kind": progress.get("error_kind"),
                "capture_error": progress.get("capture_error"),
                "transport_errors": progress.get("transport_errors"),
                "progress_age_s": time.time() - progress["updated_at"]
                if progress.get("updated_at")
                else None,
            }
        )
    value = {"at": time.time(), "status": state["status"], "tasks": rows}
    write_json(latest, value)
    with (root / "monitoring.jsonl").open("a") as stream:
        stream.write(json.dumps(value) + "\n")
