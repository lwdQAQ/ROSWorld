"""Persist complete OpenAI-compatible HTTP bodies and embedded input images."""

import base64
import itertools
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

def _trace_start() -> int:
    value = int(os.getenv("OSWORLD_API_TRACE_START", "1"))
    if value < 1:
        raise ValueError("OSWORLD_API_TRACE_START must be at least 1")
    return value


_calls = itertools.count(_trace_start())


def request_timeout():
    """urllib3 applies its connect timeout to TLS and request-body writes too."""
    values = (
        float(os.getenv("OSWORLD_API_CONNECT_UPLOAD_TIMEOUT_S", "300")),
        float(os.getenv("OSWORLD_API_READ_TIMEOUT_S", "600")),
    )
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("API timeouts must be positive finite seconds")
    return values


def _save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def decode_response(response):
    """Return the complete final response, retaining SSE events separately."""
    text = response.content.decode("utf-8")
    try:
        return json.loads(text), []
    except ValueError:
        if "text/event-stream" not in response.headers.get("Content-Type", ""):
            raise
    events = []
    data_lines = []
    for line in text.replace("\r\n", "\n").split("\n") + [""]:
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif not line and data_lines:
            data = "\n".join(data_lines)
            data_lines = []
            if data != "[DONE]":
                events.append(json.loads(data))
    for event in reversed(events):
        if event.get("type") in (
            "response.completed",
            "response.incomplete",
            "response.failed",
        ):
            return event["response"], events
    errors = [
        e.get("error") or e
        for e in events
        if e.get("type") == "error" or e.get("error")
    ]
    detail = (
        json.dumps(errors[-1], ensure_ascii=False)[:1200]
        if errors
        else "No terminal event"
    )
    raise ValueError("Response stream ended without a final response event: " + detail)


def post_json(url, headers, payload):
    timeout = request_timeout()
    trace_root = os.getenv("OSWORLD_API_TRACE_DIR")
    if not trace_root:
        return requests.post(url, headers=headers, json=payload, timeout=timeout)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")  # noqa: UP017 - Python 3.10
    directory = Path(trace_root) / f"call_{next(_calls):04d}_{stamp}"
    directory.mkdir(parents=True, exist_ok=False)
    with requests.Session() as session:
        request = session.prepare_request(
            requests.Request("POST", url, headers=headers, json=payload)
        )
        body = (
            request.body.encode("utf-8")
            if isinstance(request.body, str)
            else request.body
        )
        (directory / "request.body").write_bytes(body)
        request_json = json.loads(body)
        _save_json(directory / "request.json", request_json)
        images = []
        messages = request_json.get("messages", request_json.get("input", []))
        for message_index, message in enumerate(messages):
            content = message.get("content", [])
            if not isinstance(content, list):
                continue
            for part_index, part in enumerate(content):
                if part.get("type") not in ("image_url", "input_image"):
                    continue
                image_url = (
                    part["image_url"]["url"]
                    if part["type"] == "image_url"
                    else part["image_url"]
                )
                if image_url.startswith("data:") and ";base64," in image_url:
                    prefix, encoded = image_url.split(",", 1)
                    mime = prefix[5:].split(";", 1)[0]
                    extension = {
                        "image/png": "png",
                        "image/jpeg": "jpg",
                        "image/webp": "webp",
                    }.get(mime, "bin")
                    name = (
                        f"message_{message_index:02d}_part_{part_index:02d}.{extension}"
                    )
                    (directory / name).write_bytes(
                        base64.b64decode(encoded, validate=True)
                    )
                    images.append(
                        {
                            "message_index": message_index,
                            "part_index": part_index,
                            "mime_type": mime,
                            "file": name,
                        }
                    )
                else:
                    images.append(
                        {
                            "message_index": message_index,
                            "part_index": part_index,
                            "url": image_url,
                        }
                    )
        metadata = {
            "method": "POST",
            "url": url,
            "started_at": stamp,
            "model": payload.get("model"),
            "images": images,
            "request_body_bytes": len(body),
            "connect_upload_timeout_s": timeout[0],
            "read_timeout_s": timeout[1],
        }
        _save_json(directory / "metadata.json", metadata)
        started = time.monotonic()
        try:
            settings = session.merge_environment_settings(
                request.url, {}, None, None, None
            )
            settings["stream"] = True
            response = session.send(request, timeout=timeout, **settings)
            # Persist streamed bytes as they arrive, including partial bodies on disconnect.
            size = 0
            with (directory / "response.body").open("wb") as body_stream:
                for chunk in response.iter_content(chunk_size=65536):
                    body_stream.write(chunk)
                    body_stream.flush()
                    size += len(chunk)
            response._content = (directory / "response.body").read_bytes()
            if "text/event-stream" in response.headers.get("Content-Type", ""):
                (directory / "response.sse").write_bytes(response.content)
            try:
                response_json, events = decode_response(response)
                _save_json(directory / "response.json", response_json)
                if events:
                    _save_json(directory / "response.events.json", events)
            except ValueError:
                pass
            metadata.update(
                status_code=response.status_code,
                elapsed_seconds=time.monotonic() - started,
                response_body_bytes=len(response.content),
                response_content_type=response.headers.get("Content-Type"),
            )
            _save_json(directory / "metadata.json", metadata)
            response.osworld_trace_dir = directory
            return response
        except requests.RequestException as exc:
            metadata.update(
                error_type=type(exc).__name__,
                elapsed_seconds=time.monotonic() - started,
                partial_response_bytes=(directory / "response.body").stat().st_size
                if (directory / "response.body").exists()
                else 0,
            )
            _save_json(directory / "metadata.json", metadata)
            raise
