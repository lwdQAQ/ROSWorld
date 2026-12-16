"""Load persisted chat history and physical actions for trajectory replay.

The original result is read-only.  Continuation replay uses a fresh VM/Isaac
task, executes the recorded physical actions, and then seeds the policy with
the original conversation so new model calls start at step 101.  Replay-only
reproduction resolves the full resumed lineage and performs no model calls.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def _call_number(directory: Path) -> int:
    try:
        return int(directory.name.split("_", 2)[1])
    except (IndexError, ValueError):
        return -1


def _assistant_number(path: Path) -> int:
    try:
        return int(path.stem.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _assistant_files(original_result: str | Path) -> list[Path]:
    files = sorted(
        (Path(original_result) / "simulation").glob("assistant_*.json"),
        key=_assistant_number,
    )
    return [path for path in files if _assistant_number(path) >= 0]


def _plan_from_assistant(path: Path) -> dict[str, Any] | None:
    """Parse a saved assistant answer; illegal/non-plan answers return None."""

    try:
        message = json.loads(path.read_text())
        text = message.get("content", "")
        if not isinstance(text, str):
            return None
        text = text.strip()
        if text.startswith("```"):
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        plan, _ = json.JSONDecoder().raw_decode(text)
        if isinstance(plan, dict) and isinstance(plan.get("actions"), list):
            return plan
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return None


def find_resume_call(original_result: str | Path, expected_turn: int = 100) -> Path:
    """Find the successful API call whose input contains the expected turns."""

    trace = Path(original_result) / "api_trace"
    candidates: list[Path] = []
    for directory in trace.glob("call_*"):
        request_path = directory / "request.json"
        response_path = directory / "response.json"
        if not request_path.exists() or not response_path.exists():
            continue
        try:
            request = json.loads(request_path.read_text())
            response = json.loads(response_path.read_text())
            if not response.get("choices"):
                continue
            user_turns = sum(
                message.get("role") == "user" for message in request.get("messages", [])
            )
            if user_turns == expected_turn:
                candidates.append(directory)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    if not candidates:
        raise FileNotFoundError(
            f"No successful API call found for turn {expected_turn} under {trace}"
        )
    return max(candidates, key=_call_number)


def validate_replay_source(
    original_result: str | Path,
    *,
    task_id: str,
    model: str,
    expected_turn: int = 100,
) -> dict[str, Any]:
    """Fail fast if the selected artifact is not a 100-step zero-score run."""

    root = Path(original_result)
    report = json.loads((root / "report.json").read_text())
    checks = {
        "task_id": report.get("task_id") == task_id,
        "model": report.get("model") == model,
        "score": report.get("score_after") == 0.0,
        "model_steps": report.get("model_steps") == expected_turn,
        "termination": report.get("termination_reason") == "model_step_limit",
        "valid_trial": report.get("valid_trial") is True,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(
            f"Unsafe replay source {root}; failed checks: {', '.join(failed)}"
        )
    return {
        "original_result": str(root),
        "task_id": report.get("task_id"),
        "model": report.get("model"),
        "score_after": report.get("score_after"),
        "model_steps": report.get("model_steps"),
        "termination_reason": report.get("termination_reason"),
        "expected_turn": expected_turn,
    }


def validate_replay_source_for_replay_only(
    original_result: str | Path,
    *,
    task_id: str,
    model: str,
    expected_turn: int | None = None,
) -> dict[str, Any]:
    """Validate a persisted trajectory for deterministic action-only replay.

    Unlike continuation replay, replay-only reproduction may end in ``done`` and
    may have a different number of model steps and delivered API turns.  The
    action loader performs the detailed assistant/action consistency checks.
    """

    root = Path(original_result)
    report = json.loads((root / "report.json").read_text())
    checks = {
        "task_id": report.get("task_id") == task_id,
        "model": report.get("model") == model,
        "score": report.get("score_after") == 0.0,
        "valid_trial": report.get("valid_trial") is True,
    }
    if expected_turn is not None:
        checks["model_steps"] = report.get("model_steps") == expected_turn
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(
            f"Unsafe replay-only source {root}; failed checks: {', '.join(failed)}"
        )
    return {
        "original_result": str(root),
        "task_id": report.get("task_id"),
        "model": report.get("model"),
        "score_after": report.get("score_after"),
        "model_steps": report.get("model_steps"),
        "model_calls": report.get("model_calls"),
        "termination_reason": report.get("termination_reason"),
        "mode": "historical_actions_replay_only",
    }


def _assistant_map(original_result: str | Path) -> dict[int, Path]:
    return {_assistant_number(path): path for path in _assistant_files(original_result)}


def _final_assistant_step(original_result: str | Path, expected_turn: int = 100) -> int:
    """Return the saved assistant suffix for the final completed model turn.

    Assistant files are written only for delivered responses.  Transport
    retries can leave suffix gaps, but the largest suffix is still the final
    completed response in a run that stopped at the model-step limit.
    """

    del expected_turn  # the caller already validated the completed-turn count
    assistants = _assistant_map(original_result)
    if not assistants:
        raise ValueError(f"No assistant responses found under {original_result}")
    return max(assistants)


def final_assistant_step(original_result: str | Path, expected_turn: int = 100) -> int:
    """Public wrapper for the final saved assistant suffix."""

    return _final_assistant_step(original_result, expected_turn)


def assistant_steps(original_result: str | Path) -> list[int]:
    """Return all delivered assistant suffixes in chronological order."""

    return sorted(_assistant_map(original_result))


def load_replay_only_records(
    original_result: str | Path,
    *,
    task_id: str,
    model: str,
    expected_turn: int,
) -> dict[str, Any]:
    """Load a complete action-only lineage, including any resumed prefix.

    A resumed evaluation stores its first 100 replayed turns separately from
    ``policy_actions.jsonl``.  Replaying only the latter would start from a fresh
    VM at the wrong physical state, so resolve the recorded parent chain first.
    """

    root = Path(original_result)
    info = validate_replay_source_for_replay_only(
        root,
        task_id=task_id,
        model=model,
        expected_turn=expected_turn,
    )
    report = json.loads((root / "report.json").read_text())
    config = json.loads((root / "config.json").read_text())
    rows: list[dict[str, Any]] = []
    steps: list[int] = []
    lineage: list[dict[str, Any]] = []
    parent = config.get("replay_from")
    if config.get("replay_mode") in {
        "historical_actions_approximate",
        "historical_actions_replay_only",
    } and parent:
        parent_expected = int(config.get("continue_at", 101)) - 1
        prefix = load_replay_only_records(
            parent,
            task_id=task_id,
            model=model,
            expected_turn=parent_expected,
        )
        rows.extend(prefix["action_records"])
        steps.extend(prefix["assistant_steps"])
        lineage.extend(prefix["lineage"])

    own_steps = assistant_steps(root)
    own_expected = expected_turn - len(steps)
    if len(own_steps) != own_expected:
        raise ValueError(
            f"Replay-only turn count mismatch for {root}: "
            f"expected_own={own_expected}, assistants={len(own_steps)}"
        )
    own_rows = load_replay_actions(root, expected_turn)
    rows.extend(own_rows)
    steps.extend(own_steps)
    numbers = [row["assistant_step"] for row in rows]
    if numbers != sorted(numbers):
        raise ValueError(f"Replay-only action lineage is out of order for {root}")
    if len(steps) != expected_turn or len(set(steps)) != expected_turn:
        raise ValueError(
            f"Replay-only lineage turn mismatch for {root}: "
            f"expected={expected_turn}, found={len(steps)}"
        )
    lineage.append(
        {
            "result": str(root),
            "model_steps": report["model_steps"],
            "model_calls": report.get("model_calls"),
            "termination_reason": report.get("termination_reason"),
            "action_records": len(own_rows),
        }
    )
    return {
        **info,
        "action_records": rows,
        "assistant_steps": sorted(steps),
        "lineage": lineage,
    }


def load_replay_actions(
    original_result: str | Path, expected_turn: int = 100
) -> list[dict[str, Any]]:
    """Return action rows in execution order with saved assistant suffixes.

    ``api_attempt`` is the zero-based RobotAgent index, so ``api_attempt + 1``
    directly identifies ``assistant_NN.json`` even when transport retries made
    the suffix differ from the completed model-step number.
    """

    root = Path(original_result)
    path = root / "simulation" / "policy_actions.jsonl"
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid action JSON at {path}:{line_number}") from exc
            if "action" not in row or "model_step" not in row:
                raise ValueError(f"Incomplete action row at {path}:{line_number}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No replay actions found in {path}")

    assistants = _assistant_map(root)
    mapped: list[dict[str, Any]] = []
    next_plan_index: dict[int, int] = {}
    for row in rows:
        if "api_attempt" not in row:
            raise ValueError(f"Action row lacks api_attempt at {path}")
        assistant_step = int(row["api_attempt"]) + 1
        if assistant_step not in assistants:
            raise ValueError(
                f"Action row references missing assistant_{assistant_step:02d}.json under {root}"
            )
        plan = _plan_from_assistant(assistants[assistant_step])
        if plan is None:
            raise ValueError(
                f"Action row references non-plan assistant_{assistant_step:02d}.json under {root}"
            )
        start = next_plan_index.get(assistant_step, 0)
        plan_action_index = next(
            (
                index
                for index in range(start, len(plan["actions"]))
                if plan["actions"][index] == row["action"]
            ),
            None,
        )
        if plan_action_index is None:
            raise ValueError(
                f"Action row does not match assistant_{assistant_step:02d}.json under {root}"
            )
        next_plan_index[assistant_step] = plan_action_index + 1
        mapped.append(
            {
                **row,
                "assistant_step": assistant_step,
                "plan_action_index": plan_action_index,
            }
        )

    numbers = [row["assistant_step"] for row in mapped]
    if numbers != sorted(numbers):
        raise ValueError(f"Replay actions are not in assistant-step order for {root}")
    if max(numbers) > max(assistants):
        raise ValueError(f"Replay actions exceed saved assistant history for {root}")
    return mapped


def load_final_history(
    original_result: str | Path,
    mapped_actions: list[dict[str, Any]],
    expected_turn: int = 100,
) -> list[dict[str, Any]]:
    """Recreate the action-feedback history immediately after the final turn."""

    root = Path(original_result)
    final_step = _final_assistant_step(root, expected_turn)
    plan = _plan_from_assistant(_assistant_map(root)[final_step])
    reason = (plan or {}).get("reason", "")
    final_rows = [row for row in mapped_actions if row["assistant_step"] == final_step]
    if final_rows:
        return [
            {"reason": reason, "action": row["action"], "result": row["result"]}
            for row in final_rows
        ]

    illegal_path = root / "simulation" / "illegal_calls.jsonl"
    if illegal_path.exists():
        entries = [
            json.loads(line)
            for line in illegal_path.read_text().splitlines()
            if line.strip()
        ]
        matching = [
            entry for entry in entries
            if int(entry.get("api_attempt", -1)) + 1 == final_step
        ]
        if matching:
            return [
                {
                    "reason": "",
                    "action": {"skill": "protocol_error"},
                    "result": matching[-1]["result"],
                }
            ]
    return []


def validation_assistant_step(
    original_result: str | Path, expected_turn: int = 100
) -> int:
    """Return the saved assistant suffix for completed model step 99."""

    root = Path(original_result)
    call_directory = find_resume_call(root, expected_turn)
    request = json.loads((call_directory / "request.json").read_text())
    pairs = request.get("messages", [])[1:]
    if len(pairs) < 2:
        raise ValueError(f"Not enough dialogue history in {call_directory}")
    step99_content = pairs[-2].get("content", "")
    assistants = _assistant_map(root)
    matches = []
    for number, path in assistants.items():
        try:
            if json.loads(path.read_text()).get("content", "") == step99_content:
                matches.append(number)
        except (OSError, ValueError, TypeError):
            continue
    if not matches:
        raise ValueError(f"Could not identify the 99th completed assistant turn under {root}")
    return max(matches)


def validation_cut(
    original_result: str | Path,
    mapped_actions: list[dict[str, Any]],
    expected_turn: int = 100,
) -> int:
    """Index after the first 99 completed turns, before turn 100 input."""

    step99 = validation_assistant_step(original_result, expected_turn)
    return sum(row["assistant_step"] <= step99 for row in mapped_actions)


def _compact_user_content(index: int, content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Recreate RobotAgent's text-only form for a full historical turn."""

    fallback = [
        {"type": "text", "text": str(content[0].get("text", "")) if content else ""}
    ]
    if not content:
        return fallback
    try:
        payload = json.loads(content[0]["text"])
    except (KeyError, TypeError, ValueError):
        return fallback
    if not isinstance(payload, dict):
        return fallback

    summary: dict[str, Any] = {"turn": index}
    if index == 1 and "task" in payload:
        summary["task"] = payload["task"]
    robot = payload.get("robot_proprioception", {})
    history = payload.get("history", [])
    if isinstance(robot, dict) and "fingertip_position_m" in robot:
        summary["robot_proprioception"] = {
            "fingertip_position_m": [
                round(float(value), 4) for value in robot.get("fingertip_position_m", [])
            ],
            "fingertip_contact_force_N": [
                round(float(value), 2)
                for value in robot.get("fingertip_contact_force_N", [])
            ],
            **(
                {"arm_positions_rad": [round(float(value), 3) for value in robot["arm_positions_rad"]]}
                if "arm_positions_rad" in robot
                else {}
            ),
        }
    elif isinstance(robot, dict) and isinstance(robot.get("arms"), dict):
        arms = {}
        for side, arm in robot["arms"].items():
            if not isinstance(arm, dict):
                continue
            item = {
                "wrist_position_m": [
                    round(float(value), 4) for value in arm.get("wrist_position_m", [])
                ],
            }
            if "arm_positions_rad" in arm:
                item["arm_positions_rad"] = [
                    round(float(value), 3) for value in arm["arm_positions_rad"]
                ]
            forces = {}
            for finger, vector in (arm.get("hand_contact_forces_N") or {}).items():
                if isinstance(vector, (list, tuple)) and any(
                    abs(float(value)) >= 0.1 for value in vector
                ):
                    forces[finger] = [round(float(value), 2) for value in vector]
            if forces:
                item["hand_contact_forces_N"] = forces
            arms[side] = item
        summary["robot_proprioception"] = {"arms": arms}

    errors = []
    if isinstance(history, list):
        for entry in history:
            result = entry.get("result") if isinstance(entry, dict) else None
            if isinstance(result, dict) and (
                result.get("status") == "illegal_call" or result.get("executed") is False
            ):
                errors.append(
                    {"status": result.get("status"), "error": result.get("error")}
                )
    if errors:
        summary["history"] = errors
    elif history:
        summary["history"] = {"executed_actions": len(history)}
    return [{
        "type": "text",
        "text": json.dumps(summary, ensure_ascii=False, separators=(",", ":")),
    }]


def load_agent_seed(
    original_result: str | Path,
    output: str | Path,
    expected_turn: int = 100,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Recreate RobotAgent.conversation from the final persisted API request.

    Full eye-camera turns are copied into the new task output.  Top images are
    intentionally not copied into previous turns because RobotAgent only keeps
    the current turn's top image in its normal conversation representation.
    """

    root = Path(original_result)
    output = Path(output)
    call_directory = find_resume_call(root, expected_turn)
    request = json.loads((call_directory / "request.json").read_text())
    response = json.loads((call_directory / "response.json").read_text())
    assets_path = call_directory / "request.assets.json"
    assets = json.loads(assets_path.read_text()) if assets_path.exists() else {"assets": []}
    artifacts: dict[str, Path] = {}
    for asset in assets.get("assets", []):
        path = call_directory / asset["file"]
        if not path.exists():
            raise FileNotFoundError(path)
        artifacts[asset["token"]] = path
        artifacts[asset["file"]] = path

    messages = request.get("messages", [])
    if not messages or messages[0].get("role") != "system":
        raise ValueError(f"Missing system message in {call_directory / 'request.json'}")
    dialogue = messages[1:]
    if len(dialogue) != expected_turn * 2 - 1:
        raise ValueError(
            f"Expected {expected_turn - 1} pairs plus the final user turn in "
            f"{call_directory}, found {len(dialogue)} messages"
        )

    final_user = dialogue[-1]
    final_assistant = response["choices"][0]["message"]
    turns: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index in range(expected_turn - 1):
        user, assistant = dialogue[index * 2], dialogue[index * 2 + 1]
        if user.get("role") != "user" or assistant.get("role") != "assistant":
            raise ValueError(f"Unexpected dialogue roles at turn {index + 1}")
        turns.append((user, assistant))
    if final_user.get("role") != "user" or final_assistant.get("role") != "assistant":
        raise ValueError("Unexpected final dialogue roles")
    turns.append((final_user, final_assistant))

    conversation: list[dict[str, Any]] = []
    copied_images = 0
    for index, (user, assistant) in enumerate(turns, 1):
        content = user.get("content")
        if not isinstance(content, list):
            raise ValueError(f"Expected list content for user turn {index}")
        image_indices = [
            part_index
            for part_index, part in enumerate(content)
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        assistant_message = {
            "role": "assistant",
            "content": assistant.get("content", ""),
        }
        if image_indices:
            first_image = image_indices[0]
            image_url = content[first_image].get("image_url", {})
            url = image_url.get("url", "") if isinstance(image_url, dict) else ""
            if not url.startswith("artifact://"):
                raise ValueError(f"Turn {index} eye image is not an artifact URL")
            name = url[len("artifact://") :]
            if name not in artifacts:
                raise KeyError(f"Missing artifact image {name} in {assets_path}")
            destination = output / "history" / f"turn_{index:03d}_eye.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifacts[name], destination)
            copied_images += 1
            conversation.append(
                {
                    "content": content[:first_image],
                    "text_only_content": _compact_user_content(index, content[:first_image]),
                    "eye_path": str(destination.relative_to(output)),
                    "eye_mime": "image/jpeg",
                    "assistant_message": assistant_message,
                    "response": assistant.get("content", ""),
                }
            )
        else:
            conversation.append(
                {
                    "content": content,
                    "response": assistant.get("content", ""),
                }
            )

    # The final request still contains the three full turns used for that call.
    # Recreate the immediate post-response state by compacting the oldest of
    # those turns, exactly as RobotAgent does after appending a new response.
    history_turns = 3
    cutoff = max(0, len(conversation) - history_turns)
    for index in range(cutoff):
        old = conversation[index]
        if "eye_path" in old or "text_only_content" in old or "assistant_message" in old:
            eye_path = old.get("eye_path")
            conversation[index] = {
                "content": old.get("text_only_content") or old["content"][:1],
                "response": old["response"],
            }
            if eye_path:
                (output / eye_path).unlink(missing_ok=True)
                copied_images -= 1

    if not response.get("choices"):
        raise ValueError(f"Successful resume call has no choices: {call_directory}")
    metadata = {
        "call_directory": str(call_directory),
        "expected_turn": expected_turn,
        "messages": len(messages) + 1,
        "copied_eye_images": copied_images,
        "source_response_sha256": hashlib.sha256(
            json.dumps(response["choices"][0]["message"], sort_keys=True).encode()
        ).hexdigest(),
    }
    return conversation, metadata


def reference_images(call_directory: str | Path) -> list[Path]:
    """Return only images attached to the final user observation."""

    directory = Path(call_directory)
    request = json.loads((directory / "request.json").read_text())
    final_user = next(
        message
        for message in reversed(request.get("messages", []))
        if message.get("role") == "user"
    )
    files: list[str] = []
    content = final_user.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            url = part.get("image_url", {}).get("url", "")
            if url.startswith("artifact://"):
                files.append(url[len("artifact://") :])
    return [directory / name for name in files]
