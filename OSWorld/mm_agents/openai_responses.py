"""Adapt the OSWorld baseline's multimodal messages to the Responses API."""

from mm_agents.api_trace import _save_json, decode_response, post_json


class ResponseFailure(RuntimeError):
    def __init__(self, message, kind="api_error", retryable=True, details=None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.details = details or {}


def call_responses(base_url, headers, payload):
    instructions = []
    messages = []
    for message in payload["messages"]:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if message["role"] == "system":
            instructions.extend(
                part["text"] for part in content if part["type"] == "text"
            )
            continue
        parts = []
        for part in content:
            if part["type"] == "text":
                text_type = (
                    "output_text" if message["role"] == "assistant" else "input_text"
                )
                parts.append({"type": text_type, "text": part["text"]})
            elif part["type"] == "image_url":
                parts.append(
                    {
                        "type": "input_image",
                        "image_url": part["image_url"]["url"],
                        "detail": part["image_url"].get("detail", "auto"),
                    }
                )
            else:
                raise ValueError(f"Unsupported Responses input part: {part['type']}")
        messages.append({"role": message["role"], "content": parts})
    request = {
        "model": payload["model"],
        "instructions": "\n\n".join(instructions),
        "input": messages,
        "stream": True,
        "store": False,
    }
    if payload.get("reasoning"):
        request["reasoning"] = payload["reasoning"]
    api_base = base_url if base_url.endswith("/v1") else base_url + "/v1"
    response = post_json(api_base + "/responses", headers, request)
    response.raise_for_status()
    result, events = decode_response(response)
    if result.get("status") != "completed":
        status = result.get("status")
        details = {
            "status": status,
            "incomplete_details": result.get("incomplete_details"),
            "error": result.get("error"),
            "usage": result.get("usage"),
        }
        # Retain the incomplete response in the API trace, then retry the same
        # observation with backoff. No partial output is executed or counted.
        raise ResponseFailure(
            f"Responses API did not complete: {status}",
            kind="generation_incomplete"
            if status == "incomplete"
            else "provider_failure",
            retryable=True,
            details=details,
        )
    items = result.get("output", [])
    source = "response.completed.output"
    texts = [
        part["text"]
        for item in items
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "output_text"
    ]
    if not texts:
        items = [
            event["item"]
            for event in events
            if event.get("type") == "response.output_item.done"
        ]
        texts = [
            part["text"]
            for item in items
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        ]
        source = "response.output_item.done"
    if not texts:
        raise ValueError("Responses API returned no output_text")
    text = "\n".join(texts)
    if not text.strip():
        raise ResponseFailure(
            "Responses API returned empty completed output", kind="empty_output"
        )
    directory = getattr(response, "osworld_trace_dir", None)
    if directory:
        _save_json(
            directory / "agent_response.json",
            {"text": text, "source": source, "used_output_items": items},
        )
    return text
