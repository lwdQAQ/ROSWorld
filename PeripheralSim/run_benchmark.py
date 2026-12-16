"""Run ROSWorld standalone or with lightweight multi-GPU parallel scheduling."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import yaml
from motor_prompt import interface_identity
from policy_budget import validate_step_limit
from recovery import Ownership
from runtime_config import isaac_python, osworld_revision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_audit_versions = {}

EMBODIMENTS = (
    "franka_probe",
    "franka_inspire",
    "dual_franka_probe",
    "dual_franka_inspire",
)

TASK_SET_ALIASES = {
    "full40": "tasks/full40.json",
    "lite10": "tasks/lite10.json",
}


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def safe_dir_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)


def resolve_task_set_path(spec: str | None, fallback: str) -> Path:
    value = spec or fallback
    value = TASK_SET_ALIASES.get(value, value)
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def resolve_job_config(config_root: Path, domain: str, task_id: str) -> Path:
    full40_job = config_root / "jobs" / "full40" / f"{task_id}.yaml"
    if full40_job.is_file():
        return full40_job
    domain_job = config_root / "jobs" / "benchmark" / f"{domain}.yaml"
    if domain_job.is_file():
        return domain_job
    raise FileNotFoundError(
        f"No job config found for {domain}/{task_id} under {config_root / 'jobs'}"
    )


def render_overview(root: Path, state: dict) -> None:
    rows = []
    for row in state["runs"]:
        folder = root / row["directory"]
        progress_path = folder / "simulation/progress.json"
        progress = {}
        if progress_path.exists():
            try:
                progress = json.loads(progress_path.read_text())
            except (ValueError, OSError):
                pass
        report_path = folder / "report.json"
        report = {}
        if report_path.exists():
            try:
                report = json.loads(report_path.read_text())
            except (ValueError, OSError):
                pass
        page = folder / "inspection.html"
        version = (progress.get("model_calls"), progress.get("status"))
        if (
            row["status"] == "running"
            and report
            and progress
            and _audit_versions.get(row["directory"]) != version
        ):
            try:
                from build_robot_audit import build

                build(folder)
                _audit_versions[row["directory"]] = version
            except (ValueError, OSError, KeyError):
                pass
        link = (
            f"<a href='{html.escape(row['directory'])}/inspection.html'>Audit</a>"
            if page.exists()
            else f"<a href='{html.escape(row['directory'])}.launch.log'>Log</a>"
        )
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(str(x))}</td>"
                for x in [
                    row["model"],
                    row.get("gpu", ""),
                    row["domain"],
                    row["task_id"],
                    row["status"],
                    row.get("protocol_revision", ""),
                    progress.get("model_steps", report.get("model_steps", 0)),
                    progress.get("model_calls", report.get("model_calls", 0)),
                    report.get("score_after", ""),
                    report.get("passed", ""),
                ]
            )
            + f"<td>{link}</td></tr>"
        )
    manifest = (
        json.loads((root / "manifest.json").read_text())
        if (root / "manifest.json").exists()
        else {}
    )
    step_limit = manifest.get("benchmark", {}).get("max_model_steps", 100)
    text = (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        "<meta http-equiv='refresh' content='15'><title>ROSWorld Benchmark</title>"
        "<style>body{font-family:system-ui;margin:28px;color:#18202b}"
        "table{border-collapse:collapse;width:100%}"
        "td,th{padding:8px 10px;border:1px solid #ccd3dc;text-align:left}"
        "th{background:#edf1f6}a{color:#175fbb}</style>"
        f"<h1>ROSWorld Embodied Benchmark</h1>"
        f"<p>Max model steps: {step_limit} · "
        "<a href='manifest.json'>manifest.json</a> · "
        "<a href='state.json'>state.json</a> · "
        "<a href='summary.json'>summary.json</a></p>"
        "<table><tr><th>Model</th><th>GPU</th><th>Domain</th><th>Task ID</th>"
        "<th>Status</th><th>Protocol</th><th>Steps</th><th>API Calls</th>"
        "<th>Score</th><th>Passed</th><th>Artifacts</th></tr>"
        + "".join(rows)
        + "</table></html>"
    )
    temporary = root / "index.html.tmp"
    temporary.write_text(text)
    temporary.replace(root / "index.html")


def parse_gpus(spec: str | None, fallback_gpus: list[int]) -> list[int]:
    if not spec:
        return fallback_gpus
    gpus = [int(item.strip()) for item in spec.split(",") if item.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one GPU index")
    return gpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/benchmarks/rosworld.yaml"
    )
    parser.add_argument(
        "--task-set",
        help="Task set alias ('full40', 'lite10') or path to a {domain: [uuid, ...]} JSON file",
    )
    parser.add_argument(
        "--domains",
        help="Optional comma-separated domains to include (e.g. chrome,os)",
    )
    parser.add_argument(
        "--tasks",
        help="Optional comma-separated task UUIDs to include",
    )
    parser.add_argument(
        "--embodiment",
        choices=EMBODIMENTS,
        default="franka_probe",
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        help="Optional config root (e.g. configs/snapshots/single-probe-tip-v1)",
    )
    parser.add_argument("--model", help="Override model ID (defaults to OSWORLD_MODEL)")
    parser.add_argument(
        "--api-format",
        choices=["chat_completions", "responses"],
        help="Override OpenAI-compatible API format",
    )
    parser.add_argument("--max-steps", type=int, help="Override max model steps (1..500)")
    parser.add_argument(
        "--gpus",
        help="Comma-separated GPU IDs for lightweight multi-GPU parallel scheduling (e.g. 0,1,2,3)",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help="Concurrent task workers per GPU (default: 1)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--minimal-io",
        action="store_true",
        help="Skip per-step checkpoint/trajectory writes (ROSWORLD_MINIMAL_IO=1)",
    )
    parser.add_argument(
        "--audit-video",
        action="store_true",
        help="Render per-episode audit videos (slower)",
    )
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing --output directory, skipping finished tasks",
    )
    args = parser.parse_args()
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be at least 1")
    if args.resume and (not args.output or args.detach):
        parser.error("--resume requires --output and cannot be combined with --detach")

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    config = yaml.safe_load(args.config.read_text())
    config_root_src = (
        args.config_root.resolve() if args.config_root else (ROOT / "configs").resolve()
    )
    config["embodiment_profile"] = config["embodiments"][args.embodiment]
    if args.api_format:
        config["api_format"] = args.api_format
    elif os.getenv("OSWORLD_API_FORMAT"):
        config["api_format"] = os.getenv("OSWORLD_API_FORMAT").strip()
    if args.max_steps is not None:
        config["max_model_steps"] = args.max_steps
    validate_step_limit(int(config["max_model_steps"]))

    from generation.config import load_embodiment

    embodiment_rel = Path(config["embodiment_profile"]).relative_to("configs")
    identity = interface_identity(
        load_embodiment(config_root_src / embodiment_rel, config_root=config_root_src)[
            "robot"
        ]
    )

    if args.model:
        config["models"] = [
            {
                "label": args.model,
                "id": args.model,
                "gpu": 0,
                "reasoning_effort": "max",
            }
        ]
    else:
        for model in config["models"]:
            model["id"] = os.path.expandvars(str(model["id"]))
            if "$" in model["id"] or not model["id"]:
                raise ValueError(
                    "Specify --model or set OSWORLD_MODEL in .env / environment"
                )

    if config.get("embodied_only"):
        if config.get("control_mode") != "motor":
            raise ValueError("Embodied benchmark requires unprivileged motor control")
        if any(m.get("reasoning_effort") != "max" for m in config["models"]):
            raise ValueError("Embodied benchmark requests max reasoning effort")

    fallback_gpus = sorted({int(m.get("gpu", 0)) for m in config["models"]}) or [0]
    gpus = parse_gpus(args.gpus, fallback_gpus)
    worker_slots = [gpu for gpu in gpus for _ in range(args.workers_per_gpu)]

    subset_path = resolve_task_set_path(args.task_set, config["task_set"])
    subset = json.loads(subset_path.read_text())
    domain_filter = (
        {d.strip() for d in args.domains.split(",") if d.strip()}
        if args.domains
        else None
    )
    task_filter = (
        {t.strip() for t in args.tasks.split(",") if t.strip()} if args.tasks else None
    )

    root = (
        args.output or ROOT / config["output_root"] / time.strftime("%Y%m%d_%H%M%S")
    ).resolve()

    if args.detach:
        root.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, str(Path(__file__).resolve()), "--output", str(root)]
        for flag, value in [
            ("--config", str(args.config.resolve())),
            ("--embodiment", args.embodiment),
            ("--workers-per-gpu", str(args.workers_per_gpu)),
            ("--task-set", args.task_set),
            ("--domains", args.domains),
            ("--tasks", args.tasks),
            ("--config-root", str(args.config_root.resolve()) if args.config_root else None),
            ("--model", args.model),
            ("--api-format", args.api_format),
            ("--max-steps", str(args.max_steps) if args.max_steps is not None else None),
            ("--gpus", args.gpus),
        ]:
            if value is not None:
                command.extend([flag, value])
        if args.minimal_io:
            command.append("--minimal-io")
        if args.audit_video:
            command.append("--audit-video")
        with (root / "coordinator.log").open("w") as stream:
            process = subprocess.Popen(
                command,
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=ROOT,
                start_new_session=True,
            )
        write_json(
            root / "coordinator.json",
            {"pid": process.pid, "output": str(root), "started_at": time.time()},
        )
        print(
            json.dumps(
                {
                    "pid": process.pid,
                    "output": str(root),
                    "overview": str(root / "index.html"),
                }
            ),
            flush=True,
        )
        return

    runs = []
    for model in config["models"]:
        model_dir = safe_dir_name(model["id"])
        for domain, ids in subset.items():
            if domain_filter and domain not in domain_filter:
                continue
            for task_id in ids:
                if task_filter and task_id not in task_filter:
                    continue
                resolve_job_config(config_root_src, domain, task_id)
                runs.append(
                    {
                        "label": model.get("label", model["id"]),
                        "model": model["id"],
                        "gpu": None,
                        "domain": domain,
                        "task_id": task_id,
                        "directory": f"{model_dir}/{domain}_{task_id}",
                        "status": "pending",
                        "control_mode": config.get("control_mode", "motor"),
                        **identity,
                        "protocol_revision": identity["action_protocol_version"],
                        "requested_reasoning_effort": model.get("reasoning_effort"),
                    }
                )
    if not runs:
        raise ValueError("No tasks matched the selected task set and filters")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "output": str(root),
                    "task_set": str(subset_path),
                    "config_root": str(config_root_src),
                    "embodiment": args.embodiment,
                    "embodiment_profile": config["embodiment_profile"],
                    "max_model_steps": config["max_model_steps"],
                    "api_format": config["api_format"],
                    "gpus": gpus,
                    "workers_per_gpu": args.workers_per_gpu,
                    "total_runs": len(runs),
                    **identity,
                    "runs": runs,
                },
                indent=2,
            )
        )
        return

    root.mkdir(parents=True, exist_ok=True)
    ownership = Ownership(root / ".coordinator.lock")
    snapshot_root = root / "config_snapshot"
    if args.resume:
        if not snapshot_root.exists():
            shutil.copytree(config_root_src, snapshot_root)
    else:
        if (root / "manifest.json").exists():
            raise RuntimeError(
                f"Output directory already exists ({root}); pass --resume or use a new --output"
            )
        shutil.copytree(config_root_src, snapshot_root)

    sources = [
        *sorted(Path(__file__).parent.glob("*.py")),
        ROOT / "generation/config.py",
        ROOT / "OSWorld/mm_agents/api_trace.py",
        ROOT / "OSWorld/mm_agents/openai_responses.py",
        ROOT / "OSWorld/desktop_env/desktop_env.py",
        ROOT / "OSWorld/desktop_env/server/main.py",
        ROOT / "OSWorld/desktop_env/server/screen_capture.py",
        ROOT / "OSWorld/desktop_env/server/pyxcursor.py",
        ROOT / "AGENTS.md",
        ROOT / "PeripheralSim/BENCHMARK_EMBODIED.md",
    ]
    checksums = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sources
        if p.exists()
    }
    if not (root / "manifest.json").exists():
        for path in sources:
            if not path.exists():
                continue
            target = root / "code_snapshot" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        shutil.copyfile(subset_path, root / "task_set.json")
        manifest = {
            **identity,
            "benchmark": {
                **config,
                "task_set": str(subset_path.relative_to(ROOT))
                if subset_path.is_relative_to(ROOT)
                else str(subset_path),
                "gpus": gpus,
                "workers_per_gpu": args.workers_per_gpu,
                "minimal_io": args.minimal_io,
            },
            "started_at": time.time(),
            "task_set_sha256": hashlib.sha256(subset_path.read_bytes()).hexdigest(),
            "source_checksums": checksums,
            "osworld_commit": osworld_revision(),
            "isaac_runtime": str(isaac_python()),
        }
        write_json(root / "manifest.json", manifest)

    # Mark already-finished tasks when resuming.
    for row in runs:
        report_path = root / row["directory"] / "report.json"
        if report_path.exists():
            try:
                existing = json.loads(report_path.read_text())
            except ValueError:
                existing = {}
            if existing.get("status") == "finished":
                row["status"] = "finished"

    state = {"status": "running", "gpus": gpus, "runs": runs}
    lock = threading.Lock()
    stop_event = threading.Event()

    def request_stop(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def persist() -> None:
        write_json(root / "state.json", state)
        render_overview(root, state)
        from benchmark_health import record

        record(root, state)
        reports = []
        for item in runs:
            report_path = root / item["directory"] / "report.json"
            if report_path.exists():
                try:
                    reports.append(json.loads(report_path.read_text()))
                except ValueError:
                    pass
        model_ids = sorted({r["model"] for r in runs})
        summary = {
            "benchmark": config.get("id", "rosworld"),
            "status": state["status"],
            "planned_attempts": len(runs),
            "completed_attempts": sum(r["status"] == "finished" for r in runs),
            "models": {
                mid: {
                    "planned": sum(r["model"] == mid for r in runs),
                    "finished": sum(
                        r["status"] == "finished" and r["model"] == mid for r in runs
                    ),
                    "successes": sum(
                        r.get("passed") is True and r.get("model") == mid
                        for r in reports
                    ),
                    "success_rate_denominator": sum(r["model"] == mid for r in runs),
                }
                for mid in model_ids
            },
            "reports": reports,
        }
        write_json(root / "summary.json", summary)

    persist()

    work_queue: queue.Queue[dict] = queue.Queue()
    for row in runs:
        if row["status"] != "finished":
            work_queue.put(row)

    errors: list[str] = []

    def worker(gpu: int, slot: int) -> None:
        while not stop_event.is_set():
            try:
                row = work_queue.get_nowait()
            except queue.Empty:
                return
            try:
                output = root / row["directory"]
                output.parent.mkdir(parents=True, exist_ok=True)
                log_path = output.parent / (output.name + ".launch.log")
                job = resolve_job_config(snapshot_root, row["domain"], row["task_id"])
                command = [
                    sys.executable,
                    str(ROOT / "PeripheralSim/run_robot_osworld.py"),
                    "--config",
                    str(job),
                    "--config-root",
                    str(snapshot_root),
                    "--model",
                    row["model"],
                    "--api-format",
                    config["api_format"],
                    "--max-steps",
                    str(config["max_model_steps"]),
                    "--gpu",
                    str(gpu),
                    "--control-mode",
                    "motor",
                    "--embodiment-profile",
                    str(snapshot_root / embodiment_rel),
                    "--output",
                    str(output),
                ]
                if args.audit_video:
                    command.append("--audit-video")
                if config.get("stage1_input_rules"):
                    command.append("--stage1")
                if row.get("requested_reasoning_effort"):
                    command.extend(
                        ["--reasoning-effort", row["requested_reasoning_effort"]]
                    )
                if args.resume and (output / "simulation" / "checkpoint.json").exists():
                    command.append("--resume")

                env = os.environ.copy()
                if args.minimal_io:
                    env["ROSWORLD_MINIMAL_IO"] = "1"
                with log_path.open("w") as log:
                    process = subprocess.Popen(
                        command,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=ROOT,
                        env=env,
                    )
                    with lock:
                        row.update(
                            status="running",
                            gpu=gpu,
                            slot=slot,
                            pid=process.pid,
                            started_at=time.time(),
                        )
                        persist()
                    exit_code = process.wait()
                if output.exists():
                    shutil.move(str(log_path), str(output / "runner.log"))
                with lock:
                    path = output / "report.json"
                    task_report = json.loads(path.read_text()) if path.exists() else {}
                    status = task_report.get("status", "infrastructure_error")
                    row.update(status=status, exit_code=exit_code, ended_at=time.time())
                    persist()
            except Exception as error:  # noqa: BLE001
                with lock:
                    row.update(
                        status="launcher_error",
                        error=str(error),
                        ended_at=time.time(),
                    )
                    errors.append(f"gpu{gpu} {row['directory']}: {error}")
                    persist()
            finally:
                work_queue.task_done()

    threads = [
        threading.Thread(target=worker, args=(gpu, slot), daemon=True)
        for slot, gpu in enumerate(worker_slots)
    ]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        with lock:
            persist()
        time.sleep(10)
    for thread in threads:
        thread.join()

    state["status"] = (
        "stopped"
        if stop_event.is_set()
        else (
            "coordinator_error"
            if errors
            else (
                "finished"
                if all(r["status"] == "finished" for r in runs)
                else "interrupted"
            )
        )
    )
    state["errors"] = errors
    persist()
    ownership.close()
    print(
        json.dumps(
            {"status": state["status"], "output": str(root), "errors": errors},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
