"""Evaluation worker: eye-camera observations and unprivileged robot motor actions."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

from policy_budget import validate_step_limit

MINIMAL_IO = os.getenv("ROSWORLD_MINIMAL_IO", "0") == "1"
EVALUATE_TIMEOUT_S = float(os.getenv("ROSWORLD_EVALUATE_TIMEOUT_S", "600"))
from recovery import (
    ActionJournal,
    Ownership,
    UnsafeResume,
    pause_requested,
    read_checkpoint,
    save_checkpoint,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vm-url", required=True)
    parser.add_argument(
        "--evaluate-url",
        help="Legacy optional intermediate evaluation; omitted for ROSWorld v1",
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--stage1", action="store_true")
    parser.add_argument("--control-mode", choices=["motor"], default="motor")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=os.getenv("OSWORLD_MODEL", ""))
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--robot-profile",
        type=Path,
        help="Resolved robot/scene profile; no expert skill dispatch",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--replay-from",
        type=Path,
        help="Read-only original evaluation directory for approximate trajectory replay",
    )
    parser.add_argument(
        "--continue-at",
        type=int,
        default=101,
        help="First new human-numbered model step (default: 101)",
    )
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="Replay persisted physical actions and stop without calling the model",
    )
    args, _ = parser.parse_known_args()
    try:
        validate_step_limit(args.max_steps)
    except ValueError as error:
        parser.error(str(error))
    if args.resume and args.replay_from:
        parser.error("--resume and --replay-from are mutually exclusive")
    if args.replay_from and not MINIMAL_IO:
        parser.error("--replay-from requires ROSWORLD_MINIMAL_IO=1 (no checkpointing)")
    if args.replay_from and args.continue_at < 2:
        parser.error("--continue-at must be at least 2")
    if args.replay_only and not args.replay_from:
        parser.error("--replay-only requires --replay-from")
    args.output.mkdir(parents=True, exist_ok=True)
    ownership = Ownership(args.output / ".worker.lock")
    import psutil

    write_json(
        args.output / "worker.json",
        {"pid": os.getpid(), "create_time": psutil.Process().create_time()},
    )
    replay_actions = None
    replay_conversation = None
    replay_history = None
    replay_illegal_calls = []
    replay_transport_errors = []
    replay_info = None
    replay_validation_index = None
    replay_validation_step = None
    replay_steps = None
    replay_call = None
    expected_turns = args.continue_at - 1
    if args.replay_from:
        from trajectory_resume import load_replay_only_records

        selected_task = json.loads(args.task.read_text())
        if args.replay_only:
            replay_data = load_replay_only_records(
                args.replay_from,
                task_id=selected_task["id"],
                model=args.model,
                expected_turn=expected_turns,
            )
            replay_actions = replay_data["action_records"]
            replay_steps = replay_data["assistant_steps"]
            replay_info = {
                key: value
                for key, value in replay_data.items()
                if key not in {"action_records", "assistant_steps"}
            }
            replay_info.update(
                {
                    "continue_at": args.continue_at,
                    "action_records": len(replay_actions),
                    "assistant_suffixes": replay_steps,
                    "model_calls": 0,
                }
            )
            write_json(args.output / "replay_source.json", replay_info)
        else:
            from trajectory_resume import (
                assistant_steps,
                find_resume_call,
                load_agent_seed,
                load_final_history,
                load_replay_actions,
                validate_replay_source,
                validation_assistant_step,
                validation_cut,
            )

            replay_info = validate_replay_source(
                args.replay_from,
                task_id=selected_task["id"],
                model=args.model,
                expected_turn=expected_turns,
            )
            replay_actions = load_replay_actions(args.replay_from, expected_turns)
            replay_history = load_final_history(args.replay_from, replay_actions, expected_turns)
            source_simulation_report = json.loads(
                (args.replay_from / "simulation" / "report.json").read_text()
            )
            replay_illegal_calls = source_simulation_report.get("illegal_calls", [])
            replay_transport_errors = source_simulation_report.get("transport_errors", [])
            replay_conversation, replay_seed_metadata = load_agent_seed(
                args.replay_from, args.output, expected_turns
            )
            replay_validation_index = validation_cut(args.replay_from, replay_actions, expected_turns)
            replay_validation_step = validation_assistant_step(args.replay_from, expected_turns)
            replay_steps = assistant_steps(args.replay_from)
            replay_call = find_resume_call(args.replay_from, expected_turns)
            if len(replay_steps) != expected_turns:
                raise ValueError(
                    f"Expected {expected_turns} delivered assistant turns, found {len(replay_steps)}"
                )
            replay_info.update(
                {
                    "mode": "historical_actions_approximate",
                    "continue_at": args.continue_at,
                    "action_records": len(replay_actions),
                    "assistant_suffixes": replay_steps,
                    "validation_after_action_index": replay_validation_index,
                    "validation_after_assistant_suffix": replay_validation_step,
                    "seed": replay_seed_metadata,
                }
            )
            write_json(args.output / "replay_source.json", replay_info)
    checkpoint_path = args.output / "checkpoint.json"
    saved = read_checkpoint(checkpoint_path) if args.resume else None
    journal = ActionJournal(args.output)
    if saved:
        journal.verify_resume(saved)
    interrupted = False
    stop_requested = False

    def stop_handler(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    for sig in [signal.SIGTERM, signal.SIGINT]:
        signal.signal(sig, stop_handler)
    if saved:
        selected_task = json.loads(args.task.read_text())
        if (
            saved["task_id"] != selected_task["id"]
            or saved["model"] != args.model
            or saved["maximum_steps"] != args.max_steps
            or saved["control_mode"] != args.control_mode
        ):
            raise UnsafeResume("Checkpoint identity or budget differs from invocation")
    from isaacsim import SimulationApp

    texture_cache = Path(os.environ["ROSWORLD_TEXTURE_CACHE"])  # per-host CFS dir
    texture_cache.mkdir(parents=True, exist_ok=True)
    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "active_gpu": args.gpu,
            "physics_gpu": args.gpu,
            "extra_args": [
                f"--/rtx-transient/resourcemanager/localTextureCachePath={texture_cache}",
            ],
        }
    )
    failed = False
    environment = None
    try:
        from motor_prompt import interface_identity
        from policy_budget import PolicyBudget
        from policy_execution import execute_action
        from probe_interface import is_single_probe
        from robot_protocol import check_resume_protocol
        from robot_agent import ModelTransportError, RobotAgent
        from robot_env import RobotEnvironment
        from robot_protocol import (
            IllegalMotorCall,
            model_protocol,
            rejection_feedback,
        )
        from vm_bridge import VMBridge
        class PooledReplyReady(Exception):
            pass

        task = json.loads(args.task.read_text())
        profile = (
            json.loads(args.robot_profile.read_text()) if args.robot_profile else None
        )
        if saved:
            try:
                check_resume_protocol(saved, (profile or {}).get("robot", {"backend": "franka_probe"}))
            except ValueError as error:
                raise UnsafeResume(str(error)) from error
        vm_settings = (profile or {}).get("vm", {})
        bridge = VMBridge(
            args.vm_url,
            episode_id="robot-osworld",
            input_timing=vm_settings.get("input_timing", "completed_gesture"),
            timing_limits=vm_settings.get("timing_quality"),
            timing_audit_path=args.output.parent / "timing_quality.json",
        )
        boot_id = bridge.boot_id() if hasattr(bridge, "boot_id") else None
        if saved and saved["boot_id"] != boot_id:
            raise UnsafeResume(
                "The VM was replaced or rebooted; this is not a continuation"
            )
        if saved:
            # Only discard a trailing uncommitted log suffix after verifying no uncertain action.
            for name, size in saved["environment"]["log_sizes"].items():
                path = args.output / name
                if path.stat().st_size < size:
                    raise UnsafeResume("Recovery log was truncated")
                with path.open("r+b") as stream:
                    stream.truncate(size)
            environment = RobotEnvironment(
                app,
                args.output,
                bridge,
                config=profile,
                resume_state=saved["environment"],
            )
        else:
            environment = RobotEnvironment(app, args.output, bridge, config=profile)
        # Persist the actual initial/restored ledger even when the policy never
        # completes a gesture; absence of deliveries is not a transport failure.
        write_json(args.output.parent / "timing_quality.json", bridge.timing_quality)
        agent = RobotAgent(args.model, args.output, stage1=args.stage1)
        actions = []
        illegal_calls = []
        transport_errors = []
        score = None
        budget = PolicyBudget(args.max_steps)
        if saved:
            if (
                saved["task_id"] != task["id"]
                or saved["model"] != args.model
                or saved["maximum_steps"] != args.max_steps
            ):
                raise UnsafeResume("Checkpoint task/model/budget mismatch")
            budget = PolicyBudget(**saved["budget"])
            agent.index = saved["agent_index"]
            agent.history = saved["history"]
            agent.conversation = saved.get("conversation", [])
            action_path = args.output / "policy_actions.jsonl"
            size = saved["action_log_size"]
            if action_path.exists():
                if action_path.stat().st_size < size:
                    raise UnsafeResume("Action journal was truncated")
                with action_path.open("r+b") as stream:
                    stream.truncate(size)
                actions = [
                    json.loads(line) for line in action_path.read_text().splitlines()
                ]
            else:
                actions = []
            if len(actions) != saved["actions_count"]:
                raise UnsafeResume("Action log does not match checkpoint")
            illegal_calls = saved["illegal_calls"]
            transport_errors = saved["transport_errors"]
        last_identity = saved.get("last_action_identity") if saved else None
        pending_plan = saved.get("pending_plan") if saved else None
        terminal = saved.get("terminal", False) if saved else False
        if replay_actions is not None:
            illegal_calls = list(replay_illegal_calls)
            transport_errors = list(replay_transport_errors)
            if args.replay_only:
                final_suffix = max(replay_steps)
            else:
                from trajectory_resume import final_assistant_step

                final_suffix = final_assistant_step(args.replay_from, expected_turns)
            budget = PolicyBudget(
                maximum_steps=args.max_steps,
                steps=expected_turns,
                attempts=final_suffix,
            )
            agent.index = final_suffix
            if not args.replay_only:
                agent.conversation = replay_conversation
                agent.history = replay_history
                os.environ["OSWORLD_API_TRACE_START"] = str(final_suffix + 1)
                replay_info["final_source_assistant_suffix"] = final_suffix
                replay_info["api_trace_start"] = final_suffix + 1

        def checkpoint(pending=None):
            if MINIMAL_IO:
                return
            if not hasattr(environment, "checkpoint_state"):
                return
            action_path = args.output / "policy_actions.jsonl"
            if action_path.exists():
                with action_path.open("ab") as stream:
                    stream.flush()
                    os.fsync(stream.fileno())
            save_checkpoint(
                checkpoint_path,
                {
                    "schema": 1,
                    **interface_identity(environment.proprioception()),
                    "task_id": task["id"],
                    "model": args.model,
                    "maximum_steps": args.max_steps,
                    "budget": asdict(budget),
                    "agent_index": max(agent.index, budget.attempts),
                    "history": agent.history,
                    "conversation": agent.conversation,
                    "actions_count": len(actions),
                    "action_log_size": action_path.stat().st_size
                    if action_path.exists()
                    else 0,
                    "illegal_calls": illegal_calls,
                    "transport_errors": transport_errors,
                    "environment": environment.checkpoint_state(),
                    "boot_id": boot_id,
                    "last_action_identity": last_identity,
                    "pending_plan": pending,
                    "at": time.time(),
                    "control_mode": args.control_mode,
                    "terminal": terminal,
                },
            )

        def progress(status, **extra):
            if MINIMAL_IO:
                environment.trace.flush()
                environment.event_log.flush()
                return
            value = {
                **interface_identity(environment.proprioception()),
                "status": status,
                "model_calls": budget.attempts,
                "model_steps": budget.steps,
                "control_mode": args.control_mode,
                "max_model_steps": args.max_steps,
                "transport_errors_count_toward_budget": False,
                "executed_actions": len(actions),
                "illegal_calls": len(illegal_calls),
                "transport_errors": len(transport_errors),
                "updated_at": time.time(),
                **extra,
            }
            temporary = args.output / "progress.json.tmp"
            write_json(temporary, value)
            temporary.replace(args.output / "progress.json")
            environment.trace.flush()
            environment.event_log.flush()

        def cooperative_pause():
            if stop_requested:
                raise InterruptedError("Checkpointed interruption requested")
            while pause_requested(args.output):
                progress("paused")
                time.sleep(1)
                if stop_requested:
                    raise InterruptedError("Checkpointed interruption requested")

        def observe(name):
            from recovery import CaptureUnavailable

            errors = 0
            while True:
                cooperative_pause()
                try:
                    return environment.snapshot(name, allow_held=True)
                except CaptureUnavailable as error:
                    errors += 1
                    delay = min(60, 2 ** min(errors, 6))
                    progress(
                        "observation_recovery",
                        capture_error=str(error),
                        capture_failures=errors,
                        retry_after_s=delay,
                    )
                    write_json(
                        args.output / "capture_health.json",
                        {
                            "status": "recovering",
                            "error": str(error),
                            "at": time.time(),
                            "failures": errors,
                        },
                    )
                    for _ in range(delay):
                        cooperative_pause()
                        time.sleep(1)

        def validate_replay_images():
            """Compare the post-99-step observation without gating continuation."""

            from replay_validation import compare_images
            from trajectory_resume import reference_images

            metrics = {
                "after_model_step": expected_turns - 1,
                "before_model_step": expected_turns,
                "reference_call": str(replay_call),
                "blocking": False,
            }
            try:
                current = environment.snapshot("replay_after_99", allow_held=True)
                references = reference_images(replay_call)
                for label, reference in zip(("eye", "top"), references):
                    comparison_path = args.output / f"replay_validation_{label}.jpg"
                    camera_metrics = compare_images(
                        reference,
                        current[label],
                        comparison_path=comparison_path,
                    )
                    if "comparison_image" in camera_metrics:
                        camera_metrics["comparison_image"] = (
                            f"simulation/{comparison_path.name}"
                        )
                    metrics[label] = camera_metrics
            except Exception as error:  # diagnostic only; never block the 400-step continuation
                metrics["error"] = f"{type(error).__name__}: {error}"
            write_json(args.output / "replay_validation.json", metrics)
            return metrics

        if replay_actions is not None:
            from input_timing import InputTimingError
            from recovery import CaptureUnavailable

            def replay_freeze():
                """Flush VM input and refresh the screen without retaining frames."""

                failures = 0
                while True:
                    cooperative_pause()
                    try:
                        return environment.snapshot(
                            "replay_freeze", allow_held=True, persist=False
                        )
                    except CaptureUnavailable as error:
                        failures += 1
                        if failures > 5:
                            raise
                        print("REPLAY_FREEZE_RETRY", failures, str(error), flush=True)
                        time.sleep(min(30, 2 ** min(failures, 5)))

            replay_freeze()
            replay_summary = {
                "mode": "historical_actions_replay_only"
                if args.replay_only
                else "historical_actions_approximate",
                "source": str(args.replay_from),
                "continue_at": args.continue_at,
                "model_steps_replayed": len(replay_steps),
                "action_records": len(replay_actions),
                "executed": 0,
                "skipped_original_failures": 0,
                "errors": 0,
                "started_at": time.time(),
            }
            replay_by_step = {}
            for row in replay_actions:
                replay_by_step.setdefault(row["assistant_step"], []).append(row)
            replay_index = 0
            with (args.output / "replay_actions.jsonl").open("a") as replay_log:
                for assistant_step in replay_steps:
                    for row in replay_by_step.get(assistant_step, []):
                        original_result = row.get("result", {})
                        record = {
                            **row,
                            "replay_index": replay_index,
                            "started_at": time.monotonic(),
                        }
                        replay_index += 1
                        if original_result.get("executed") is False:
                            record["replay_result"] = {
                                "executed": False,
                                "skipped": "original action did not execute",
                            }
                            replay_summary["skipped_original_failures"] += 1
                        else:
                            try:
                                result = execute_action(
                                    environment, row["action"], args.control_mode
                                )
                                record["replay_result"] = result
                                replay_summary["executed"] += 1
                            except InputTimingError:
                                raise
                            except (RuntimeError, KeyError, ValueError) as error:
                                record["replay_result"] = {
                                    "executed": False,
                                    "error": str(error),
                                }
                                replay_summary["errors"] += 1
                        record["ended_at"] = time.monotonic()
                        replay_log.write(json.dumps(record) + "\n")
                        replay_log.flush()
                        print("REPLAY_ACTION", record, flush=True)
                    # Match the original pre-model-call freeze point, including
                    # illegal-call steps that contained no physical actions.
                    replay_freeze()
                    if assistant_step == replay_validation_step:
                        replay_summary["validation"] = validate_replay_images()
            replay_summary["ended_at"] = time.time()
            replay_summary["validation_artifact"] = "simulation/replay_validation.json"
            write_json(args.output / "replay_summary.json", replay_summary)
            replay_info["summary"] = replay_summary
            write_json(args.output / "replay_source.json", replay_info)
            if args.replay_only:
                terminal = True
                observation = None
            else:
                observation = observe("resume_step_101")
            progress(
                "replay_completed",
                continue_at=args.continue_at,
                replayed_action_records=len(replay_actions),
                replay_only=args.replay_only,
            )
        else:
            observation = None
        progress("initialized")
        checkpoint(pending_plan)
        while not terminal and (pending_plan is not None or not budget.exhausted):
            cooperative_pause()
            if pending_plan is not None:
                plan = pending_plan["plan"]
                step = pending_plan["step"]
                attempt = pending_plan["attempt"]
                resume_action_index = pending_plan["next_action"]
            else:
                resume_action_index = 0
                attempt = budget.begin_attempt()
                step = budget.steps
                environment.audit_step = step + 1
                environment.audit_total_steps = args.max_steps
                # No hidden park/release/target-alignment between policy decisions.
                if observation is None:
                    observation = observe(f"step_{attempt:02d}")
                else:
                    # Communication recovery reuses the same physical observation and history.
                    linked = {}
                    for label, source in observation.items():
                        source = Path(source)
                        target = args.output / f"step_{attempt:02d}_{label}.jpg"
                        os.link(source, target)
                        api_source = source.with_name(source.stem + "_api.jpg")
                        if api_source.exists():
                            os.link(
                                api_source, target.with_name(target.stem + "_api.jpg")
                            )
                        linked[label] = str(target)
                    observation = linked
                checkpoint()
                progress("calling_model")
                print("MODEL_STEP", step, "API_ATTEMPT", attempt + 1, flush=True)
                try:
                    plan = agent.predict(
                        task["instruction"],
                        Path(observation["eye"]),
                        environment.proprioception(),
                        environment.model_camera_calibration("eye"),
                        Path(observation["top"]) if "top" in observation else None,
                        environment.model_camera_calibration("top")
                        if environment.top_camera is not None
                        else None,
                    )
                except PooledReplyReady as response:
                    # The detached worker already counted the response and committed
                    # its plan/history after the complete paired archive.
                    answered = response.state
                    budget = PolicyBudget(**answered["budget"])
                    agent.index = answered["agent_index"]
                    agent.history = answered["history"]
                    agent.conversation = answered.get("conversation", [])
                    illegal_calls = answered["illegal_calls"]
                    transport_errors = answered["transport_errors"]
                    pending_plan = answered["pending_plan"]
                    observation = None
                    progress("warm_checkpoint_continued")
                    continue
                except ModelTransportError as error:
                    feedback = {
                        "status": "transport_error",
                        "executed": False,
                        "error": str(error),
                        "request": "The API did not deliver a complete response. No motor action was executed; this is not an illegal motor call.",
                    }
                    transport_errors.append(
                        {"model_step": step, "api_attempt": attempt, "result": feedback}
                    )
                    with (args.output / "transport_errors.jsonl").open("a") as stream:
                        stream.write(json.dumps(transport_errors[-1]) + "\n")
                    print("MODEL_TRANSPORT_ERROR", str(error), flush=True)
                    if not getattr(error, "retryable", True):
                        checkpoint()
                        progress(
                            "provider_blocked",
                            error_kind=error.kind,
                            error_details=error.details,
                        )
                        token = (
                            (args.output / "control.json").stat().st_mtime_ns
                            if (args.output / "control.json").exists()
                            else None
                        )
                        while True:
                            cooperative_pause()
                            control = args.output / "control.json"
                            if (
                                control.exists()
                                and control.stat().st_mtime_ns != token
                                and json.loads(control.read_text()).get("action")
                                == "retry"
                            ):
                                break
                            time.sleep(1)
                        continue
                    delay = budget.transport_failed()
                    checkpoint()
                    progress(
                        "retry_wait", retry_after_s=delay, retry_at=time.time() + delay
                    )
                    print(
                        "MODEL_TRANSPORT_RETRY",
                        "delay_s",
                        delay,
                        "budget_steps",
                        budget.steps,
                        flush=True,
                    )
                    deadline = time.monotonic() + delay
                    while time.monotonic() < deadline:
                        cooperative_pause()
                        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
                    continue
                except IllegalMotorCall as error:
                    budget.completed_response()
                    observation = None
                    feedback = rejection_feedback(
                        error,
                        agent.last_response,
                        **model_protocol(environment.proprioception()),
                    )
                    illegal_calls.append(
                        {"model_step": step, "api_attempt": attempt, "result": feedback}
                    )
                    with (args.output / "illegal_calls.jsonl").open("a") as stream:
                        stream.write(json.dumps(illegal_calls[-1]) + "\n")
                    agent.record(
                        {"skill": "protocol_error"},
                        feedback,
                    )
                    print("MODEL_PROTOCOL_ERROR", str(error), flush=True)
                    checkpoint()
                    progress("illegal_call")
                    continue
                budget.completed_response()
                observation = None
            write_json(args.output / f"plan_{attempt:02d}.json", plan)
            print("PLAN", plan, flush=True)
            done = False
            pending_plan = {
                "plan": plan,
                "step": step,
                "attempt": attempt,
                "next_action": resume_action_index,
            }
            checkpoint(pending_plan)
            for action_index, action in enumerate(plan["actions"]):
                if action_index < resume_action_index:
                    continue
                cooperative_pause()
                identity = f"{step}:{attempt}:{action_index}"
                if not MINIMAL_IO:
                    journal.begin(identity, action)
                started = time.monotonic()
                progress(
                    "executing_action",
                    action_index=action_index,
                    sequence_length=len(plan["actions"]),
                )
                try:
                    skill = action["skill"]
                    result = execute_action(environment, action, args.control_mode)
                    done = skill == "done"
                except (RuntimeError, KeyError, ValueError) as error:
                    from input_timing import InputTimingError

                    if isinstance(error, InputTimingError):
                        raise
                    result = {
                        "executed": False,
                        "error": str(error),
                        "robot": environment.proprioception(),
                    }
                record = {
                    "model_step": step,
                    "api_attempt": attempt,
                    "action_index": action_index,
                    "action": action,
                    "result": result,
                    "started_at": started,
                    "ended_at": time.monotonic(),
                }
                actions.append(record)
                with (args.output / "policy_actions.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                agent.record(action, result, reason=plan.get("reason", ""))
                print("ACTION_RESULT", record, flush=True)
                terminal = done
                last_identity = identity
                pending_plan = {
                    "plan": plan,
                    "step": step,
                    "attempt": attempt,
                    "next_action": action_index + 1,
                }
                checkpoint(pending_plan)
                if not MINIMAL_IO:
                    journal.complete(identity)
                if done or result.get("executed") is False:
                    break
            pending_plan = None
            checkpoint()
            progress("action_completed")
            if args.evaluate_url:
                with urlopen(args.evaluate_url, timeout=EVALUATE_TIMEOUT_S) as response:
                    score = json.load(response)["score"]
                print("OFFICIAL_SCORE", score, flush=True)
            if (score is not None and score >= 1) or done:
                break
        environment.active_skill = "final_observation"
        images = observe("final")
        report = {
            **interface_identity(environment.proprioception()),
            "score": score,
            "passed": score is not None and score >= 1,
            "execution_completed": True,
            "task_id": task["id"],
            "model": args.model,
            "actions": actions,
            "decision_budget": args.max_steps,
            "model_step_limit_reached": False if args.replay_only else budget.exhausted,
            "termination_reason": "historical_actions_replay_only" if args.replay_only else (
                "model_done" if terminal else (
                    "model_step_limit" if budget.exhausted else "intermediate_task_success"
                )
            ),
            "model_calls": 0 if args.replay_only else agent.index,
            "model_steps": 0 if args.replay_only else budget.steps,
            "replayed_model_steps": expected_turns if args.replay_only else None,
            "transport_errors_count_toward_budget": False,
            "illegal_calls": illegal_calls,
            "transport_errors": transport_errors,
            "executed_motor_actions": sum(
                action["action"]["skill"] == "robot_step"
                and action["result"].get("executed") is True
                for action in actions
            ),
            "robot": environment.config,
            "pipeline": "evaluation",
            "replay_only": args.replay_only,
            "control_mode": args.control_mode,
            "expert_skills_available_to_policy": args.control_mode == "skill",
            "executed_skill_actions": sum(
                a["action"]["skill"]
                in {"press_key", "move_mouse", "move_mouse_to_region", "click_mouse"}
                for a in actions
            ),
            "observation": ["eye", "top"]
            if environment.top_camera is not None
            else ["eye"],
            "policy_interface": "configured calibrated physical skills"
            if args.control_mode == "skill"
            else "model-selected 6D probe-tip deltas; generic IK/PD"
            if is_single_probe(environment.config)
            else f"model-selected sequence of 6D wrist/tool deltas + {len(environment.config['hand_joint_names'])} hand joint targets; generic IK/PD",
            "policy_proprioception": "arm joints, probe-tip pose and probe net contact force"
            if is_single_probe(environment.config)
            else "robot joints, wrist/tool pose and tip contact sensor only",
            "privileged_target_planning": args.control_mode == "skill",
            "automatic_retraction": args.control_mode == "skill",
            "direct_gui_action_execution": False,
            "images": images,
            "events": len(environment.events),
            **({"replay": replay_info} if replay_info is not None else {}),
        }
        write_json(args.output / "report.json", report)
        progress("completed")
        print(
            json.dumps(
                {"passed": report["passed"], "score": score, "task": task["id"]}
            ),
            flush=True,
        )
    except InterruptedError as error:
        interrupted = True
        if "checkpoint" in locals() and str(error) != "pooled_api_offload_committed":
            checkpoint(pending_plan)
        write_json(
            args.output / "report.json",
            {
                "execution_completed": False,
                "status": "interrupted",
                "resumable": checkpoint_path.exists(),
                "model_calls": getattr(locals().get("agent"), "index", 0),
                "model_steps": getattr(locals().get("budget"), "steps", 0),
                "control_mode": args.control_mode,
                "passed": False,
            },
        )
    except BaseException:
        failed = True
        traceback.print_exc()
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "error.txt").write_text(traceback.format_exc())
        # Startup failures must replace the previous activation's interrupted
        # report, including failures before the policy agent is constructed.
        saved_budget = (saved or {}).get("budget", {})
        write_json(
            args.output / "report.json",
            {
                "execution_completed": False,
                "status": "failed",
                "passed": False,
                "model_calls": getattr(
                    locals().get("agent"), "index", saved_budget.get("attempts", 0)
                ),
                "model_steps": getattr(
                    locals().get("budget"), "steps", saved_budget.get("steps", 0)
                ),
                "control_mode": args.control_mode,
                "transport_errors_count_toward_budget": False,
                "error": traceback.format_exc(),
                "transport_errors": locals().get(
                    "transport_errors", (saved or {}).get("transport_errors", [])
                ),
            },
        )
        raise
    finally:
        if environment:
            if interrupted or failed:
                environment.close(preserve_input=True)
            else:
                environment.close()
        if failed:
            try:
                import omni.kit.app

                omni.kit.app.get_app().post_quit(1)
                app.update()
            except ImportError:
                pass
        app.close()
        ownership.close()


if __name__ == "__main__":
    main()
