"""Generic image compaction and assistant-history cleanup for multimodal model requests."""

from __future__ import annotations

import base64
import os
from io import BytesIO

from PIL import Image


def _max_image_base64_bytes() -> int | None:
    raw = os.getenv("ROSWORLD_MAX_IMAGE_BASE64_BYTES", "").strip()
    if not raw:
        return None
    value = int(raw)
    return value if value > 0 else None


def compact(value, max_image_base64_bytes=None):
    """Ensure embedded base64 images are compact JPEGs within optional size limits."""
    if isinstance(value, dict):
        return {key: compact(item, max_image_base64_bytes) for key, item in value.items()}
    if isinstance(value, list):
        return [compact(item, max_image_base64_bytes) for item in value]
    prefixes = ("data:image/png;base64,", "data:image/jpeg;base64,")
    if isinstance(value, str) and value.startswith(prefixes):
        prefix, encoded = value.split(",", 1)
        if prefix == "data:image/jpeg;base64" and (
            max_image_base64_bytes is None or len(encoded) <= max_image_base64_bytes
        ):
            return value
        prefix += ","
        raw = base64.b64decode(value[len(prefix) :], validate=True)
        with Image.open(BytesIO(raw)) as image:
            image.load()
            if len(raw) > 5 * 1024 * 1024:
                image.thumbnail((3840, 2160), Image.Resampling.LANCZOS)
            image = image.convert("RGB")
            output = BytesIO()
            image.save(output, format="JPEG", quality=90, subsampling=0)
            encoded = base64.b64encode(output.getvalue()).decode("ascii")
            if max_image_base64_bytes is not None and len(encoded) > max_image_base64_bytes:
                output = BytesIO()
                image.save(output, format="JPEG", quality=85, subsampling=2, optimize=True)
                encoded = base64.b64encode(output.getvalue()).decode("ascii")
                while len(encoded) > max_image_base64_bytes:
                    image.thumbnail(
                        (int(image.width * 0.9), int(image.height * 0.9)),
                        Image.Resampling.LANCZOS,
                    )
                    output = BytesIO()
                    image.save(
                        output, format="JPEG", quality=85, subsampling=2, optimize=True
                    )
                    encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return "data:image/jpeg;base64," + encoded
    return value


def strip_bound_thinking(payload):
    """Resend assistant text only so sliding windows do not break signed thinking blocks."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return
    payload["messages"] = [
        {"role": "assistant", "content": message.get("content", "")}
        if isinstance(message, dict) and message.get("role") == "assistant"
        else message
        for message in messages
    ]


def prepare_request(payload):
    """Apply optional JPEG image compaction and assistant-message cleanup."""
    if os.getenv("ROSWORLD_API_IMAGE_FORMAT", "jpeg").lower() == "jpeg":
        payload = compact(payload, _max_image_base64_bytes())
    if os.getenv("ROSWORLD_STRIP_ASSISTANT_THINKING", "0") == "1":
        strip_bound_thinking(payload)
    return payload
