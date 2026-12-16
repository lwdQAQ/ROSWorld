"""Resume a frozen cohort: adopt verified live tasks, continue retained VMs, skip finished trials."""

import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
from recovery import Ownership, write_json
from policy_budget import validate_step_limit


def alive_task(pid, root, directory):
    try:
        process = psutil.Process(pid)
        command = process.cmdline()
        return (
            process.status() != psutil.STATUS_ZOMBIE
            and any(Path(x).name == "run_robot_osworld.py" for x in command)
            and str(root / directory) in command
        )
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def resume(root, project_root, manifest_path=None):
    from run_benchmark import render_overview

    root = Path(root).resolve()
    project_root = Path(project_root)
    owner = Ownership(root / ".coordinator.lock")
    try:
        previous = json.loads((root / "coordinator.json").read_text())
        if psutil.pid_exists(previous["pid"]):
            p = psutil.Process(previous["pid"])
            if p.status() != psutil.STATUS_ZOMBIE and str(root) in p.cmdline():
                raise RuntimeError(
                    "The current coordinator is still running; no second scheduler may launch"
                )
        selected_manifest = (
            Path(manifest_path).resolve() if manifest_path else root / "manifest.json"
        )
        manifest = json.loads(selected_manifest.read_text())
        config = manifest["benchmark"]
        validate_step_limit(config["max_model_steps"])
        if config.get("embodied_only") and (
            config.get("control_mode") != "motor"
            or any(m.get("reasoning_effort") != "max" for m in config["models"])
        ):
            raise RuntimeError(
                "Embodied continuation must keep motor control and max effort"
            )
        config_snapshot = root / manifest.get("config_snapshot", "config_snapshot")
        for name, digest in manifest["source_checksums"].items():
            if hashlib.sha256((project_root / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError("Frozen source mismatch: " + name)
        state = json.loads((root / "state.json").read_text())
        lock = threading.Lock()
        state["status"] = "running"
        state["resume_epochs"] = state.get("resume_epochs", []) + [{"at": time.time()}]
        write_json(
            root / "coordinator.json",
            {
                "pid": __import__("os").getpid(),
                "output": str(root),
                "started_at": time.time(),
                "entrypoint": "resume_benchmark.py",
            },
        )

        def persist():
            write_json(root / "state.json", state)
            render_overview(root, state)
            from benchmark_health import record

            record(root, state)
            reports = []
            for row in state["runs"]:
                path = root / row["directory"] / "report.json"
                if path.exists():
                    reports.append(json.loads(path.read_text()))
            write_json(
                root / "summary.json",
                {
                    "benchmark": config["id"],
                    "status": state["status"],
                    "planned_attempts": len(state["runs"]),
                    "completed_attempts": sum(
                        r["status"] == "finished" for r in state["runs"]
                    ),
                    "infrastructure_errors": sum(
                        r["status"] == "infrastructure_error" for r in state["runs"]
                    ),
                    "models": {
                        model["id"]: {
                            "planned": sum(
                                r["model"] == model["id"] for r in state["runs"]
                            ),
                            "finished": sum(
                                r["model"] == model["id"] and r["status"] == "finished"
                                for r in state["runs"]
                            ),
                            "successes": sum(
                                r.get("passed") is True and r["model"] == model["id"]
                                for r in reports
                            ),
                        }
                        for model in config["models"]
                    },
                    "continuation_manifest": str(selected_manifest.relative_to(root)),
                    "historical_results_preserved": True,
                    "reports": reports,
                },
            )

        def lane(model):
            for row in [r for r in state["runs"] if r["model"] == model["id"]]:
                if row["status"] in ["finished", "cancelled"]:
                    continue
                output = root / row["directory"]
                report_path = output / "report.json"
                completed_report = (
                    json.loads(report_path.read_text()) if report_path.exists() else {}
                )
                if completed_report.get("status") == "finished":
                    with lock:
                        row.update(
                            status="finished", ended_at=completed_report.get("ended_at")
                        )
                        persist()
                    continue
                if row["status"] == "running" and alive_task(
                    row.get("pid"), root, row["directory"]
                ):
                    while alive_task(row["pid"], root, row["directory"]):
                        time.sleep(1)
                else:
                    task_resume = output.exists()
                    if (
                        task_resume
                        and not (output / "simulation/checkpoint.json").exists()
                    ):
                        with lock:
                            row.update(
                                status="infrastructure_error",
                                error="No safe checkpoint; automatic task restart forbidden",
                            )
                            persist()
                        return
                    job = config_snapshot / Path(
                        config["jobs"][row["domain"]]
                    ).relative_to("configs")
                    command = [
                        sys.executable,
                        str(project_root / "PeripheralSim/run_robot_osworld.py"),
                        "--config",
                        str(job),
                        "--config-root",
                        str(config_snapshot),
                        "--model",
                        row["model"],
                        "--gpu",
                        str(row["gpu"]),
                        "--max-steps",
                        str(config["max_model_steps"]),
                        "--api-format",
                        config["api_format"],
                        "--control-mode",
                        config.get("control_mode", "motor"),
                        "--reasoning-effort",
                        model["reasoning_effort"],
                        "--output",
                        str(output),
                        "--audit-video",
                    ]
                    command.extend(["--embodiment-profile", str(config_snapshot / Path(config["embodiment_profile"]).relative_to("configs"))])
                    if config.get("stage1_input_rules"):
                        command.append("--stage1")
                    if task_resume:
                        command.append("--resume")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with (output.parent / (output.name + ".resume.log")).open(
                        "a"
                    ) as log:
                        child = subprocess.Popen(
                            command,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            cwd=project_root,
                        )
                        with lock:
                            row.update(status="running", pid=child.pid)
                            persist()
                        code = child.wait()
                    row["exit_code"] = code
                report = (
                    json.loads(report_path.read_text()) if report_path.exists() else {}
                )
                with lock:
                    row.update(
                        status=report.get("status", "infrastructure_error"),
                        ended_at=time.time(),
                    )
                    persist()
                if row["status"] != "finished":
                    return

        with ThreadPoolExecutor(max_workers=len(config["models"])) as pool:
            futures = [pool.submit(lane, model) for model in config["models"]]
            while not all(f.done() for f in futures):
                with lock:
                    persist()
                time.sleep(10)
            errors = [str(f.exception()) for f in futures if f.exception()]
        state["status"] = (
            "finished"
            if all(r["status"] in ["finished", "cancelled"] for r in state["runs"])
            else "interrupted"
        )
        state["errors"] = errors
        persist()
    finally:
        owner.close()
