"""Losslessly retain HTTP requests while avoiding duplicate 8K image payloads."""

import base64
import hashlib
import json
import os
from pathlib import Path


def compact_traces(root: Path, sources: list[Path]) -> None:
    for directory in root.glob("call_*"):
        body_path = directory / "request.body"
        metadata_path = directory / "metadata.json"
        if not body_path.exists() or not metadata_path.exists():
            continue
        body = body_path.read_bytes()
        template = body
        request = json.loads(body)
        metadata = json.loads(metadata_path.read_text())
        assets = []
        for index, image in enumerate(metadata["images"]):
            if "file" not in image:
                continue
            path = directory / image["file"]
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            for source in sources:
                if (
                    source.stat().st_size == len(data)
                    and hashlib.sha256(source.read_bytes()).hexdigest() == digest
                ):
                    link = path.with_suffix(path.suffix + ".link")
                    os.link(source, link)
                    os.replace(link, path)
                    break
            url = (
                "data:"
                + image["mime_type"]
                + ";base64,"
                + base64.b64encode(data).decode()
            )
            token = f"__ROSWORLD_INPUT_IMAGE_{index:03d}__"
            assert token.encode() not in body
            assert url.encode() in template
            template = template.replace(url.encode(), token.encode())
            assets.append(
                {
                    "token": token,
                    "file": path.name,
                    "mime_type": image["mime_type"],
                    "sha256": digest,
                }
            )
            messages = request.get("messages", request.get("input", []))
            part = messages[image["message_index"]]["content"][image["part_index"]]
            if part["type"] == "image_url":
                part["image_url"]["url"] = "artifact://" + path.name
            else:
                part["image_url"] = "artifact://" + path.name
        (directory / "request.body.template").write_bytes(template)
        manifest = {
            "request_body_sha256": hashlib.sha256(body).hexdigest(),
            "assets": assets,
        }
        (directory / "request.assets.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        assert restore_request(directory) == body
        (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        metadata["request_storage"] = (
            "request.body.template + request.assets.json; losslessly reconstruct with benchmark_trace.restore_request"
        )
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
        body_path.unlink()


def restore_request(directory: Path) -> bytes:
    body = (directory / "request.body.template").read_bytes()
    manifest = json.loads((directory / "request.assets.json").read_text())
    for asset in manifest["assets"]:
        data = (directory / asset["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == asset["sha256"]
        url = (
            "data:" + asset["mime_type"] + ";base64," + base64.b64encode(data).decode()
        )
        body = body.replace(asset["token"].encode(), url.encode())
    assert hashlib.sha256(body).hexdigest() == manifest["request_body_sha256"]
    return body
