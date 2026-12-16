"""Run one official OSWorld task with AI-controlled dynamic arm/hand actuation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from benchmark_outcome import task_outcome
from motor_prompt import interface_identity
from policy_budget import validate_step_limit
from probe_interface import is_single_probe
from recovery import ActionJournal, Ownership, live_worker, read_checkpoint, write_json
from runtime_config import ROOT, asset_hashes, isaac_python, osworld_revision
from vm_bridge import VMBridge

TASK_ID = "e0df059f-28a6-4169-924f-b9623e7184cc"


def write_jpeg(path, data):
    from io import BytesIO
    from PIL import Image

    buffer = BytesIO()
    Image.open(BytesIO(data)).convert("RGB").save(buffer, format="JPEG", quality=95)
    Path(path).write_bytes(buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--reasoning-effort", choices=["max"], default="max")
    parser.add_argument("--task-id")
    parser.add_argument("--domain")
    parser.add_argument("--control-mode", choices=["motor"], default="motor")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--stage1", action="store_true")
    parser.add_argument("--api-format", choices=["responses", "chat_completions"])
    parser.add_argument("--embodiment-profile", type=Path)
    parser.add_argument(
        "--config-root",
        type=Path,
        default=ROOT / "configs",
        help="Frozen config tree for a benchmark cohort",
    )
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--audit-video",
        action="store_true",
        help="Record the physical execution at 720p with the current model step",
    )
    parser.add_argument(
        "--render-hz",
        type=int,
        help="Scene rendering rate; model observations retain the configured resolution",
    )
    parser.add_argument(
        "--top-camera",
        action="store_true",
        help="Also give the vision policy a rendered overhead view of the hand and devices",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "PeripheralSim/runs"
        / time.strftime("robot_osworld_%Y%m%d_%H%M%S"),
    )
    parser.add_argument("--isaac-python", type=Path, default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Generation job selecting robot, assets and scene",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--replay-from",
        type=Path,
        help="Read-only original evaluation directory for approximate trajectory replay",
    )
    parser.add_argument("--continue-at", type=int, default=101)
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="Replay persisted physical actions and evaluate without model calls",
    )
    args = parser.parse_args()
    try:
        validate_step_limit(args.max_steps)
    except ValueError as error:
        parser.error(str(error))
    if args.resume and args.replay_from:
        parser.error("--resume and --replay-from are mutually exclusive")
    if args.replay_from and args.continue_at < 2:
        parser.error("--continue-at must be at least 2")
    if args.replay_only and not args.replay_from:
        parser.error("--replay-only requires --replay-from")
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=os.getenv("ROSWORLD_PRESERVE_ENV", "0") != "1")
    if args.isaac_python is None:
        args.isaac_python = isaac_python()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(".env does not contain the configured API key")
    args.model = args.model or os.getenv("OSWORLD_MODEL")
    if not args.model:
        parser.error("Specify --model or set OSWORLD_MODEL in .env / environment")
    args.output = args.output.resolve()
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
        # Official setup/scorer resources only; never exposed to the policy.
        cache_seed = os.getenv("ROSWORLD_VM_CACHE_SEED")
        if cache_seed:
            shutil.copytree(cache_seed, args.output / "vm_cache", dirs_exist_ok=True)
    elif not args.output.is_dir():
        raise RuntimeError("Resume requires an existing task directory")
    owner = Ownership(args.output / ".runner.lock")
    previous = None
    if args.resume:
        previous = json.loads((args.output / "config.json").read_text())
        args.model = previous["model"]
        args.task_id = previous["task_id"]
        args.domain = previous["domain"]
        args.reasoning_effort = previous["requested_reasoning_effort"]
        args.max_steps = validate_step_limit(previous["max_steps"])
        args.control_mode = previous["control_mode"]
        args.stage1 = previous["stage1"]
        surviving_worker = live_worker(args.output / "simulation")
        if surviving_worker is None:
            saved = read_checkpoint(args.output / "simulation/checkpoint.json")
            ActionJournal(args.output / "simulation").verify_resume(saved)
        for name, digest in json.loads(
            (args.output / "code_checksums.json").read_text()
        ).items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(
                    "Frozen code changed; resume requires original code: " + name
                )
    sys.path.insert(0, str(ROOT))
    from generation.config import load_embodiment, load_job

    if args.api_format:
        os.environ["OSWORLD_API_FORMAT"] = args.api_format
    selected = (
        load_job(args.config, config_root=args.config_root)
        if args.config
        else load_embodiment(
            args.embodiment_profile or ROOT / "configs/common/franka_probe.yaml"
        )
    )
    if args.config and args.embodiment_profile:
        embodiment = load_embodiment(
            args.embodiment_profile, config_root=args.config_root
        )
        for component in ("robot", "scene", "assets"):
            selected[component] = embodiment[component]
    if not args.isaac_python.is_file():
        raise ValueError("Set ISAAC_SIM_PYTHON to the installed Isaac Sim Python executable or python.sh")
    profile = {
        key: selected[key] for key in ("robot", "scene", "assets", "collection", "vm")
    }
    if args.audit_video:
        profile["collection"]["record_audit_video"] = True
    if args.render_hz is not None:
        if not 1 <= args.render_hz <= profile["scene"]["physics_hz"]:
            parser.error("--render-hz must be between 1 and physics_hz")
        profile["scene"]["render_hz"] = args.render_hz
    if args.top_camera and not profile["scene"].get("top_camera", {}).get("enabled"):
        profile["scene"]["top_camera"] = {
            "enabled": True,
            "position_m": [0, -0.06, 0.9],
            "look_at_m": [0, -0.03, 0.02],
            "resolution": [1280, 720],
            "focal_length_mm": 17,
        }
    if args.resume:
        profile = json.loads((args.output / "robot_profile.json").read_text())
        task = json.loads((args.output / "task.json").read_text())
    else:
        write_json(args.output / "robot_profile.json", profile)
        if args.config:
            task_path = Path(selected["task"]["osworld_task_path"])
            configured_id = task_path.stem
            configured_domain = task_path.parent.name
            if (args.task_id and args.task_id != configured_id) or (
                args.domain and args.domain != configured_domain
            ):
                parser.error("Task selector does not match --config")
            args.task_id, args.domain = configured_id, configured_domain
        else:
            args.task_id = args.task_id or TASK_ID
            candidates = list(
                (ROOT / "OSWorld/evaluation_examples/examples").glob(
                    f"*/{args.task_id}.json"
                )
            )
            if args.domain:
                candidates = [p for p in candidates if p.parent.name == args.domain]
            if len(candidates) != 1:
                parser.error("Official task must resolve to exactly one domain")
            task_path = candidates[0]
            args.domain = task_path.parent.name
        task_path = task_path.resolve()
        task = json.loads(task_path.read_text())
        write_json(args.output / "task.json", task)
        write_json(
            args.output / "policy_task.json",
            {"id": task["id"], "instruction": task["instruction"]},
        )
        write_json(
            args.output / "status.json",
            {
                "status": "initializing_vm",
                "model": args.model,
                "requested_reasoning_effort": args.reasoning_effort,
                "input_timing_policy": profile["vm"].get("timing_quality"),
                "task_id": args.task_id,
                "domain": args.domain,
            },
        )
        checksums = {}
        source_files = list(Path(__file__).parent.glob("*.py")) + [
            ROOT / "OSWorld/mm_agents/openai_responses.py",
            ROOT / "OSWorld/mm_agents/api_trace.py",
            ROOT / "OSWorld/desktop_env/desktop_env.py",
            ROOT / "OSWorld/desktop_env/server/main.py",
            ROOT / "OSWorld/desktop_env/server/screen_capture.py",
            ROOT / "OSWorld/desktop_env/server/pyxcursor.py",
        ]
        source_files += list((Path(__file__).parent / "prompts").glob("*.txt"))
        source_files += list((Path(__file__).parent / "prompts").glob("*.json"))
        for source in source_files:
            relative = source.relative_to(ROOT)
            target = args.output / "code_snapshot" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            checksums[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
        write_json(args.output / "code_checksums.json", checksums)
        shutil.copyfile(
            ROOT / "assets/provenance/franka_manifest.json",
            args.output / "robot_source_manifest.json",
        )
        frozen_asset_hashes = (
            {"mode": "minimal-io", "note": "per-task asset hashing disabled"}
            if os.getenv("ROSWORLD_MINIMAL_IO", "0") == "1"
            else asset_hashes()
        )
        write_json(
            args.output / "config.json",
            {
                **interface_identity(profile["robot"]),
                "task_id": args.task_id,
                "domain": args.domain,
                "gpu": args.gpu,
                "track": f"rosworld-franka-probe-{args.control_mode}-v1"
                if profile["robot"].get("backend") == "franka_probe"
                else "rosworld-" + profile["robot"]["backend"] + "-motor",
                "stage1": args.stage1,
                "attempts": 1,
                "model": args.model,
                "max_steps": args.max_steps,
                "transport_errors_count_toward_budget": False,
                "transport_retry_limit": None,
                "transport_backoff_s": [15, 30, 60],
                "api_config_source": ".env",
                "api_format": os.getenv("OSWORLD_API_FORMAT", "chat_completions"),
                "osworld_commit": osworld_revision(),
                "asset_hashes": frozen_asset_hashes,
                "physics_dt": 1 / 480,
                "robot_control": "calibrated peripheral skills + IK/PD"
                if args.control_mode == "skill"
                else "fixed probe-tip IK/PD"
                if is_single_probe(profile["robot"])
                else "generic wrist/tip IK/PD and configured native hand joints",
                "pipeline": "evaluation",
                "observation": ["eye", "top"]
                if profile["scene"].get("top_camera", {}).get("enabled")
                else ["eye"],
                "model_action": "configured physical skills"
                if args.control_mode == "skill"
                else "6D relative probe-tip motion and duration"
                if is_single_probe(profile["robot"])
                else "6D relative wrist pose + embodiment hand targets (empty for probe)",
                "expert_skills_available_to_policy": args.control_mode == "skill",
                "control_mode": args.control_mode,
                "requested_reasoning_effort": args.reasoning_effort,
                "privileged_target_planning": args.control_mode == "skill",
                "intermediate_evaluation": False,
                "pre_evaluation": "official metrics with postconfig suppressed to preserve initial application state",
                "final_evaluation": "unmodified official evaluator including postconfig",
                **(
                    {
                        "replay_from": str(args.replay_from.resolve()),
                        "replay_mode": "historical_actions_replay_only"
                        if args.replay_only
                        else "historical_actions_approximate",
                        "continue_at": args.continue_at,
                        "replay_only": args.replay_only,
                    }
                    if args.replay_from
                    else {}
                ),
            },
        )
    sys.path.insert(0, str(ROOT / "OSWorld"))
    from desktop_env.desktop_env import DesktopEnv

    environment = None
    bridge = None
    retained = False
    report = {
        **interface_identity(profile["robot"]),
        "passed": False,
        "task_id": args.task_id,
        "domain": args.domain,
        "model": args.model,
        "pipeline": "evaluation",
        "started_at": time.time(),
    }
    if args.resume:
        report = json.loads((args.output / "report.json").read_text())
        report["resume_epochs"] = report.get("resume_epochs", []) + [
            {"at": time.time()}
        ]
        report.pop("error", None)
    report["status"] = "running"
    write_json(args.output / "report.json", report)
    from build_robot_audit import build

    build(args.output)
    evaluations = []
    # Official setup and evaluators resolve relative paths from OSWorld.
    os.chdir(ROOT / "OSWorld")
    try:
        environment = DesktopEnv(
            provider_name="docker",
            path_to_vm=str(Path(os.getenv("ROSWORLD_VM_BASE_IMAGE", str(ROOT / "OSWorld/docker_vm_data/Ubuntu.qcow2")))),
            headless=True,
            action_space="pyautogui",
            require_a11y_tree=False,
            client_password="password",
            os_type="Ubuntu",
            cache_dir=str(args.output / "vm_cache"),
            retained_connection=json.loads(
                (args.output / "vm_connection.json").read_text()
            )
            if args.resume
            else None,
        )
        if args.resume:
            environment._set_task_info(task)
            environment.setup_controller.reset_cache_dir(environment.cache_dir)
            evaluations = json.loads((args.output / "evaluations.json").read_text())
            before = next(v["score"] for v in evaluations if v["phase"] == "before")
            bridge = VMBridge(
                f"http://127.0.0.1:{environment.server_port}",
                episode_id="robot-osworld",
                input_timing=profile["vm"].get("input_timing", "completed_gesture"),
                timing_limits=profile["vm"].get("timing_quality"),
                timing_audit_path=args.output / "timing_quality.json",
            )
        else:
            write_json(
                args.output / "vm_connection.json",
                {
                    "server_port": environment.server_port,
                    "vnc_port": environment.vnc_port,
                    "gpu": args.gpu,
                    "container_id": environment.provider.container.id,
                    "chromium_port": environment.chromium_port,
                    "vlc_port": environment.vlc_port,
                },
            )
            setup_bridge = VMBridge(f"http://127.0.0.1:{environment.server_port}")
            service_repair = setup_bridge.install_capture_service()
            write_json(args.output / "capture_service.json", service_repair)
            observation = environment.reset(task_config=task)
            write_jpeg(args.output / "vm_initial.jpg", observation["screenshot"])
            postconfig = environment.evaluator.get("postconfig", [])
            # Some metrics consume a cache produced by a read-only postconfig
            # command. Preserve that preparation without closing or altering UI.
            result_spec = environment.evaluator.get("result", {})
            readonly_preparation = []
            if isinstance(result_spec, dict) and result_spec.get("type") == "cache_file":
                for step in postconfig:
                    params = step.get("parameters", {})
                    command = params.get("command")
                    if (
                        step.get("type") == "execute"
                        and isinstance(command, list)
                        and command
                        and Path(command[0]).name == "ls"
                        and not params.get("shell", False)
                        and params.get("stdout") == result_spec.get("path")
                    ):
                        environment.setup_controller.setup([step], False)
                        readonly_preparation.append(step)
            write_json(args.output / "baseline_readonly_preparation.json", readonly_preparation)
            environment.evaluator["postconfig"] = []
            try:
                before = float(environment.evaluate())
            finally:
                environment.evaluator["postconfig"] = postconfig
            if before >= 1:
                raise RuntimeError("Task was already solved before robot execution")
            bridge = VMBridge(
                f"http://127.0.0.1:{environment.server_port}",
                episode_id="robot-osworld",
                input_timing=profile["vm"].get("input_timing", "completed_gesture"),
                timing_limits=profile["vm"].get("timing_quality"),
                timing_audit_path=args.output / "timing_quality.json",
            )
            evaluations = [
                {
                    "phase": "before",
                    "score": before,
                    "postconfig": "suppressed",
                    "readonly_cache_preparation": readonly_preparation,
                    "wall_time": time.monotonic(),
                }
            ]

        command = [
            str(args.isaac_python),
            str(Path(__file__).with_name("run_robot_policy.py")),
            "--vm-url",
            bridge.base_url,
            "--task",
            str(args.output / "policy_task.json"),
            "--output",
            str(args.output / "simulation"),
            "--model",
            args.model,
            "--max-steps",
            str(args.max_steps),
            "--portable-root",
            str(args.output / "kit"),
            "--gpu",
            str(args.gpu),
            "--control-mode",
            args.control_mode,
        ]
        write_json(args.output / "evaluations.json", evaluations)
        write_json(
            args.output / "status.json",
            {
                "status": "running_policy",
                "model": args.model,
                "task_id": args.task_id,
                "gpu": args.gpu,
            },
        )
        env = os.environ.copy()
        if args.reasoning_effort:
            env["ROSWORLD_REASONING_EFFORT"] = args.reasoning_effort
        if args.resume:
            command.append("--resume")
        if args.replay_from:
            command.extend(
                [
                    "--replay-from",
                    str(args.replay_from.resolve()),
                    "--continue-at",
                    str(args.continue_at),
                ]
            )
        if args.replay_only:
            command.append("--replay-only")
        if args.stage1:
            command.append("--stage1")
        if profile:
            command.extend(["--robot-profile", str(args.output / "robot_profile.json")])
        env["ROSWORLD_COMPACT_API_TRACE"] = "1"
        env["ROSWORLD_API_IMAGE_FORMAT"] = "jpeg"
        env["OSWORLD_API_TRACE_DIR"] = str(args.output / "api_trace")
        env["MPLCONFIGDIR"] = str(args.output / "matplotlib")
        env["PIP_CACHE_DIR"] = str(args.output / "pip_cache")
        if args.resume and surviving_worker is not None:
            import psutil

            while (
                surviving_worker.is_running()
                and surviving_worker.status() != psutil.STATUS_ZOMBIE
            ):
                time.sleep(1)
            result_path = args.output / "simulation/report.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            completed = subprocess.CompletedProcess(
                command, 0 if result.get("execution_completed") else 1
            )
        else:
            with (args.output / "isaac.log").open("a" if args.resume else "w") as log:
                completed = subprocess.run(
                    command,
                    check=False,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                )
        child_report = args.output / "simulation/report.json"
        robot = json.loads(child_report.read_text()) if child_report.exists() else {}
        if robot.get("execution_completed") is not True:
            retained = True
            report.update(
                status="interrupted"
                if robot.get("status") == "interrupted"
                else "infrastructure_error",
                passed=False,
                task_success=None,
                valid_trial=False,
                resumable=(args.output / "simulation/checkpoint.json").exists(),
                model_calls=robot.get("model_calls", 0),
                model_steps=robot.get("model_steps", 0),
                isaac_exit_code=completed.returncode,
                error=robot.get("error"),
                vm_retained=True,
            )
            return
        # Preserve the final physical monitor state before evaluator postconfig closes applications.
        try:
            write_jpeg(args.output / "vm_final.jpg", bridge.recoverable_screenshot())
        except (RuntimeError, ConnectionError, TimeoutError, OSError) as error:
            report["final_capture_error"] = str(error)
        after = float(environment.evaluate())
        evaluations.append(
            {"phase": "after", "score": after, "wall_time": time.monotonic()}
        )
        write_json(args.output / "evaluations.json", evaluations)
        child_report = args.output / "simulation/report.json"
        robot = json.loads(child_report.read_text()) if child_report.is_file() else {}
        from benchmark_integrity import stage1_integrity

        event_path = args.output / "simulation/device_events.jsonl"
        events = (
            [json.loads(line) for line in event_path.read_text().splitlines()]
            if event_path.exists()
            else []
        )
        integrity = stage1_integrity(events)
        write_json(args.output / "input_integrity.json", integrity)
        timing_path = args.output / "timing_quality.json"
        timing_info = json.loads(timing_path.read_text()) if timing_path.exists() else {}
        timing_valid = timing_info.get("passed") is True
        report.update(
            score_before=before,
            score_after=after,
            isaac_exit_code=completed.returncode,
            **task_outcome(
                score_before=before, score_after=after,
                execution_completed=robot.get("execution_completed"),
                isaac_exit_code=completed.returncode,
                input_delivery_verified=timing_valid,
            ),
            model_calls=robot.get("model_calls", 0),
            model_steps=robot.get("model_steps", 0),
            requested_reasoning_effort=args.reasoning_effort,
            max_model_steps=args.max_steps,
            model_step_limit_reached=robot.get("model_step_limit_reached", False),
            termination_reason=robot.get("termination_reason"),
            task_failure_reason=(
                "model_step_limit" if robot.get("model_step_limit_reached")
                else "task_incomplete"
            ) if after < 1 else None,
            transport_errors_count_toward_budget=False,
            input_integrity=integrity,
            timing_valid=timing_valid,
            input_delivery_verified=timing_valid,
            input_timing_within_limits=timing_info.get("within_limits"),
            input_timing_warning_count=timing_info.get("warning_count", 0),
            input_timing_policy=timing_info.get("limits"),
            robot_report="simulation/report.json",
            trajectory="simulation/trajectory.jsonl",
            video="simulation/trajectory.mp4",
            input_events="simulation/device_events.jsonl",
            model_trace="api_trace",
            policy_interface=robot.get("policy_interface"),
            control_mode=args.control_mode,
            replay_only=robot.get("replay_only", args.replay_only),
            expert_skills_available_to_policy=args.control_mode == "skill",
            privileged_target_planning=args.control_mode == "skill",
            pipeline="evaluation",
            observation=robot.get("observation"),
            **({"replay": robot.get("replay")} if robot.get("replay") is not None else {}),
        )
        print(json.dumps(report, indent=2), flush=True)
    except BaseException:
        retained = environment is not None
        report.update(
            status="infrastructure_error",
            valid_trial=False,
            task_success=None,
            vm_retained=retained,
            resumable=(args.output / "simulation/checkpoint.json").exists(),
        )
        report["error"] = traceback.format_exc()
        raise
    finally:
        if environment:
            try:
                if not retained or os.getenv("ROSWORLD_MINIMAL_IO", "0") == "1":
                    environment.close()
                    retained = False
            except Exception:  # noqa: BLE001 - record teardown failures without losing trial artifacts
                report["cleanup_error"] = traceback.format_exc()
                report["passed"] = False
                report["valid_trial"] = False
                retained = True
                report["status"] = "infrastructure_error"
                report["vm_retained"] = True
        report["vm_retained"] = retained
        report["vm_closed"] = (
            environment is not None and not retained and "cleanup_error" not in report
        )
        if not retained and report["status"] != "infrastructure_error":
            report["status"] = "finished"
        report["ended_at"] = time.time()
        write_json(args.output / "evaluations.json", evaluations)
        write_json(
            args.output / "status.json",
            {
                "status": report["status"],
                "passed": report["passed"],
                "model": args.model,
                "task_id": args.task_id,
            },
        )
        write_json(args.output / "report.json", report)
        from build_robot_audit import build

        build(args.output)
        owner.close()
    if not report["passed"]:
        raise RuntimeError(f"Robot OSWorld task did not pass: {args.output}")


if __name__ == "__main__":
    main()
