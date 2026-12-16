"""Eye-camera motor policy using OpenAI-compatible Chat Completions and Responses APIs."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
from pathlib import Path

import requests
from motor_prompt import interface_identity, joint_order, system_prompt
from probe_interface import is_single_probe, model_feedback, model_state
from robot_model import is_dual_inspire
from robot_protocol import (
    IllegalMotorCall,
    action_limits,
    model_protocol,
    parse_plan,
)

ROOT = Path(__file__).resolve().parents[1]
HISTORY_TURNS = 3
try:
    CONTEXT_WINDOW_TURNS = max(0, int(os.getenv("ROSWORLD_CONTEXT_WINDOW_TURNS", "0")))
except ValueError:
    CONTEXT_WINDOW_TURNS = 0
CONTEXT_POLICY = "dialogue-three-eye-text-history-v4" + (
    f"-window{CONTEXT_WINDOW_TURNS}" if CONTEXT_WINDOW_TURNS else ""
)
ASSISTANT_HISTORY_CHARS = 6000


def _env_float(name: str) -> float | None:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else None


class ModelTransportError(RuntimeError):
    """Incomplete API delivery, with recoverability separate from model validity."""

    def __init__(self, message, *, kind="transport", retryable=True, details=None):
        super().__init__(message)
        self.kind, self.retryable = kind, retryable
        self.details = details or {}


def _compact_older_user_text(
    index: int, instruction: str, robot: dict, history: list, probe: bool
) -> str:
    """Compact JSON summary for older turns (> HISTORY_TURNS) kept as text-only history."""
    summary: dict = {"turn": index}
    if index == 1:
        summary["task"] = instruction
    if probe:
        prop: dict = {
            "fingertip_position_m": [
                round(float(v), 4) for v in robot.get("fingertip_position_m", [])
            ],
            "fingertip_contact_force_N": [
                round(float(v), 2) for v in robot.get("fingertip_contact_force_N", [])
            ],
        }
        if "arm_positions_rad" in robot:
            prop["arm_positions_rad"] = [
                round(float(v), 3) for v in robot["arm_positions_rad"]
            ]
        summary["robot_proprioception"] = prop
    elif isinstance(robot.get("arms"), dict):
        arms_out = {}
        for side, arm in robot["arms"].items():
            a: dict = {
                "wrist_position_m": [
                    round(float(v), 4) for v in arm.get("wrist_position_m", [])
                ],
            }
            if "arm_positions_rad" in arm:
                a["arm_positions_rad"] = [
                    round(float(v), 3) for v in arm["arm_positions_rad"]
                ]
            nz_forces = {
                k: [round(float(v), 2) for v in vec]
                for k, vec in (arm.get("hand_contact_forces_N") or {}).items()
                if isinstance(vec, (list, tuple))
                and any(abs(float(v)) >= 0.1 for v in vec)
            }
            if nz_forces:
                a["hand_contact_forces_N"] = nz_forces
            arms_out[side] = a
        summary["robot_proprioception"] = {"arms": arms_out}
    errors = []
    for entry in history:
        r = entry.get("result") if isinstance(entry, dict) else None
        if isinstance(r, dict) and (
            r.get("status") == "illegal_call" or r.get("executed") is False
        ):
            errors.append({"status": r.get("status"), "error": r.get("error")})
    if errors:
        summary["history"] = errors
    elif history:
        summary["history"] = {"executed_actions": len(history)}
    return json.dumps(summary, ensure_ascii=False, separators=(",", ":"))


def _compact_assistant_message(message: dict) -> dict:
    """Keep the final plan, not long reasoning traces, in older turns of long runs."""
    content = message.get("content", "")
    if not isinstance(content, str):
        return message
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1].strip()
    if len(content) > ASSISTANT_HISTORY_CHARS:
        head = ASSISTANT_HISTORY_CHARS // 2
        tail = ASSISTANT_HISTORY_CHARS - head
        content = (
            content[:head]
            + "\n...[older assistant response truncated]...\n"
            + content[-tail:]
        )
    return {**message, "content": content}


def _bounded_messages(messages: list[dict]) -> list[dict]:
    """Bound long-horizon dialogue without changing the default 100-step policy."""
    if CONTEXT_WINDOW_TURNS <= 0:
        return messages
    recent_cutoff = len(messages) - 2 * HISTORY_TURNS
    compacted = []
    for index, message in enumerate(messages):
        if index < recent_cutoff and message.get("role") == "assistant":
            message = _compact_assistant_message(message)
        elif (
            index < recent_cutoff
            and message.get("role") == "user"
            and isinstance(message.get("content"), list)
        ):
            message = {
                **message,
                "content": [
                    part for part in message["content"] if part.get("type") == "text"
                ],
            }
        compacted.append(message)
    window_messages = 2 * CONTEXT_WINDOW_TURNS
    if len(compacted) <= window_messages + 3:
        return compacted
    # Retain the task's initial user/assistant pair and the most recent window.
    return compacted[:3] + compacted[-window_messages:]


def image_mime(path):
    return (
        "image/jpeg"
        if Path(path).suffix.lower() in {".jpg", ".jpeg"}
        else "image/png"
    )


def model_numbers(value):
    """Publish micrometre-scale sensor precision; retain full precision in audit logs."""
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {key: model_numbers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [model_numbers(item) for item in value]
    return value


class RobotAgent:
    def __init__(
        self,
        model: str,
        output: Path,
        *,
        stage1: bool = False,
        control_mode="motor",
        skill_context=None,
    ) -> None:
        sys.path.insert(0, str(ROOT / "OSWorld"))
        self.model, self.output = model, output
        self.history = []
        self.conversation = []
        self.index = 0
        self.last_response = ""
        self.repetition_penalty = _env_float("ROSWORLD_REPETITION_PENALTY")
        self.stage1 = stage1
        self.reasoning_effort = os.getenv("ROSWORLD_REASONING_EFFORT", "max")
        if self.reasoning_effort != "max" or control_mode != "motor":
            raise ValueError("The benchmark requires motor control and max effort")
        self.control_mode = control_mode
        self.skill_context = skill_context

    def predict(
        self,
        instruction: str,
        eye: Path,
        robot: dict,
        camera: dict,
        top: Path | None = None,
        top_calibration: dict | None = None,
    ) -> dict:
        from mm_agents.api_trace import post_json
        from mm_agents.openai_responses import call_responses

        sys.path.insert(0, str(ROOT / "scripts"))
        from task_request_contract import prepare_request

        self.index += 1
        self.last_response = ""
        input_paths = []

        def image_part(path, mime=None):
            path = Path(path)
            if mime is None:
                mime = image_mime(path)
            input_paths.append(path)
            return {
                "type": "image_url",
                "image_url": {
                    "url": "data:"
                    + mime
                    + ";base64,"
                    + base64.b64encode(path.read_bytes()).decode(),
                    "detail": "high",
                },
            }

        base = (
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com").strip().rstrip("/")
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        }
        probe = is_single_probe(robot)
        v3_prompt = probe or is_dual_inspire(robot)
        protocol = model_protocol(robot)
        image_label = (
            "Image 1: Eye."
            if v3_prompt
            else (
                "Image 1: fixed camera of the complete physical monitor; use its reported calibration."
                if camera.get("role") == "monitor"
                else "Image 1: seated eye camera, full scene."
            )
        )
        content = [
            {
                "type": "text",
                "text": json.dumps(
                    model_numbers(
                        {
                            "task": instruction,
                            "robot_proprioception": model_state(robot),
                            **(
                                {}
                                if probe
                                else {"hand_joint_order": joint_order(robot)}
                            ),
                            "camera_calibration": camera,
                            **(
                                {"top_camera_calibration": top_calibration}
                                if top is not None
                                else {}
                            ),
                            "allowed_actions": action_limits(**protocol),
                            "history": model_feedback(self.history)
                            if probe
                            else self.history,
                        }
                    ),
                    ensure_ascii=False,
                ),
            },
            {
                "type": "text",
                "text": image_label,
            },
            image_part(eye),
        ]
        turn = {
            "content": content[:2],
            "text_only_content": [
                {
                    "type": "text",
                    "text": _compact_older_user_text(
                        self.index, instruction, robot, self.history, probe
                    ),
                }
            ],
            "eye_path": os.path.relpath(eye, self.output),
            "eye_mime": image_mime(eye),
        }
        if top is not None:
            content.extend(
                [
                    {
                        "type": "text",
                        "text": "Image 2: Top."
                        if v3_prompt
                        else "Image 2: overhead physical scene camera. Use it to judge hand-to-keyboard and hand-to-mouse alignment; it is not a GUI screenshot.",
                    },
                    image_part(top),
                ]
            )
        system = system_prompt(robot, self.stage1)
        if v3_prompt:
            prompt_path = self.output / "system_prompt.txt"
            if prompt_path.exists() and prompt_path.read_text() != system:
                raise RuntimeError(
                    "Saved prompt differs; use the original frozen code or a new output directory"
                )
            prompt_path.write_text(system)
            (self.output / "model_interface.json").write_text(
                json.dumps(
                    {
                        **interface_identity(robot),
                        "context_policy": CONTEXT_POLICY,
                        "history_turns": HISTORY_TURNS,
                        "context_window_turns": CONTEXT_WINDOW_TURNS,
                        "system_prompt_sha256": hashlib.sha256(
                            system.encode()
                        ).hexdigest(),
                        "allowed_actions": action_limits(**protocol),
                    },
                    indent=2,
                )
                + "\n"
            )
        messages = [{"role": "system", "content": system}]
        for previous in self.conversation:
            previous_content = previous["content"].copy()
            if previous.get("eye_path"):
                previous_content.insert(
                    2,
                    image_part(
                        self.output / previous["eye_path"],
                        previous.get("eye_mime")
                        or image_mime(self.output / previous["eye_path"]),
                    ),
                )
            messages.extend(
                [
                    {"role": "user", "content": previous_content},
                    previous.get("assistant_message")
                    or {"role": "assistant", "content": previous["response"]},
                ]
            )
        messages.append({"role": "user", "content": content})
        messages = _bounded_messages(messages)
        payload = {"model": self.model, "messages": messages}
        temperature = _env_float("ROSWORLD_TEMPERATURE")
        if temperature is not None:
            payload["temperature"] = temperature
        top_p = _env_float("ROSWORLD_TOP_P")
        if top_p is not None:
            payload["top_p"] = top_p
        if self.repetition_penalty is not None:
            payload["repetition_penalty"] = self.repetition_penalty
        effort = (
            os.getenv("ROSWORLD_PROVIDER_REASONING_EFFORT", "").strip()
            or self.reasoning_effort
        )
        if effort:
            if os.getenv("OSWORLD_API_FORMAT", "chat_completions") == "responses":
                payload["reasoning"] = {"effort": effort}
            else:
                payload["reasoning_effort"] = effort
        split_think_mode = os.getenv("ROSWORLD_SPLIT_THINK_TAGS", "auto").lower()
        retry_on_length = os.getenv("ROSWORLD_RETRY_ON_LENGTH", "1") != "0"
        strict_parse = os.getenv("ROSWORLD_STRICT_PARSE", "1") != "0"
        try:
            payload = prepare_request(payload)
            if os.getenv("OSWORLD_API_FORMAT", "chat_completions") == "responses":
                response = call_responses(base, headers, payload)
            else:
                endpoint = base + (
                    "/chat/completions"
                    if base.endswith("/v1")
                    else "/v1/chat/completions"
                )
                result = post_json(endpoint, headers, payload)
                result.raise_for_status()
                body = result.json()
                choice = body["choices"][0]
                message = choice["message"]
                response = message["content"]
                should_split_think = isinstance(response, str) and (
                    split_think_mode == "1"
                    or (split_think_mode == "auto" and "</think>" in response)
                )
                if should_split_think:
                    thinking, closed, answer = response.partition("</think>")
                    if not closed:
                        thinking, answer = response, ""
                    message = {
                        **message,
                        "content": answer.strip(),
                        "reasoning_content": thinking.removeprefix("<think>").strip(),
                        "raw_content_chars": len(response),
                        "think_closed": bool(closed),
                    }
                    response = message["content"]
                turn["assistant_message"] = (
                    {"role": "assistant", "content": message["content"]}
                    if should_split_think
                    else message
                )
                (self.output / f"assistant_{self.index:02d}.json").write_text(
                    json.dumps(message, ensure_ascii=False)
                )
                if (
                    retry_on_length
                    and (
                        choice.get("finish_reason") == "length"
                        or len(response or "") > 200_000
                    )
                    and (
                        message.get("reasoning")
                        or message.get("reasoning_content")
                        or response
                    )
                ):
                    raise ModelTransportError(
                        "Model response exhausted length budget without a valid plan",
                        kind="reasoning_length_exhausted",
                        details={
                            "model": self.model,
                            "finish_reason": choice.get("finish_reason"),
                            "completion_id": body.get("id"),
                            "usage": body.get("usage"),
                            "reasoning_chars": len(
                                message.get("reasoning")
                                or message.get("reasoning_content")
                                or ""
                            ),
                            "content_chars": len(response or ""),
                            "assistant_file": f"assistant_{self.index:02d}.json",
                        },
                    )
                if choice.get("finish_reason") == "content_filter":
                    raise ModelTransportError(
                        "Provider refused response: content_filter",
                        kind="content_filter",
                        details={
                            "model": self.model,
                            "finish_reason": "content_filter",
                            "completion_id": body.get("id"),
                            "assistant_file": f"assistant_{self.index:02d}.json",
                        },
                    )
            if not isinstance(response, str):
                raise TypeError("API returned no text response")
        except (
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            requests.RequestException,
        ) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            retryable = getattr(
                error,
                "retryable",
                status is None or status in {408, 409, 425, 429} or status >= 500,
            )
            raise ModelTransportError(
                str(error),
                kind=getattr(error, "kind", "http_error" if status else "transport"),
                retryable=retryable,
                details=getattr(error, "details", {"http_status": status}),
            ) from error
        finally:
            if os.getenv("ROSWORLD_COMPACT_API_TRACE") == "1" and os.getenv(
                "OSWORLD_API_TRACE_DIR"
            ):
                from benchmark_trace import compact_traces

                try:
                    compact_traces(
                        Path(os.environ["OSWORLD_API_TRACE_DIR"]), input_paths
                    )
                except Exception as compact_error:  # disk-saving only; never lose a model result
                    print(
                        f"TRACE_COMPACT_SKIPPED {type(compact_error).__name__}: {compact_error}",
                        flush=True,
                    )
        self.last_response = response
        (self.output / f"model_{self.index:02d}.txt").write_text(response)
        turn["response"] = response
        self.conversation.append(turn)
        cutoff = max(0, len(self.conversation) - HISTORY_TURNS)
        for i in range(cutoff):
            old = self.conversation[i]
            if (
                "eye_path" in old
                or "text_only_content" in old
                or "assistant_message" in old
            ):
                self.conversation[i] = {
                    "content": old.get("text_only_content") or old["content"][:1],
                    "response": old["response"],
                }
        self.history = []
        try:
            return parse_plan(response, strict=strict_parse, **protocol)
        except (ValueError, KeyError, TypeError) as error:
            raise IllegalMotorCall(str(error)) from error

    def record(self, action: dict, result: dict, reason: str = "") -> None:
        self.history.append({"reason": reason, "action": action, "result": result})
