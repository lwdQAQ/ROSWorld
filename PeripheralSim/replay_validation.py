"""Non-blocking image validation for historical trajectory replay."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _image_array(data: bytes | str | Path) -> np.ndarray:
    import io

    if isinstance(data, bytes):
        image = Image.open(io.BytesIO(data))
    else:
        image = Image.open(data)
    return np.asarray(image.convert("RGB"), dtype=np.float32)


def _dhash(image: np.ndarray, hash_size: int = 8) -> int:
    small = Image.fromarray(image.astype(np.uint8)).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.asarray(small, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def compare_images(
    reference: bytes | str | Path,
    replay: bytes | str | Path,
    *,
    comparison_path: str | Path | None = None,
) -> dict:
    """Return tolerant image similarity metrics; never raises for bad images."""

    try:
        ref = _image_array(reference)
        cur = _image_array(replay)
        ref_small = np.asarray(
            Image.fromarray(ref.astype(np.uint8)).convert("L").resize(
                (256, 256), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        cur_small = np.asarray(
            Image.fromarray(cur.astype(np.uint8)).convert("L").resize(
                (256, 256), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        mae = float(np.mean(np.abs(ref_small - cur_small)) / 255.0)
        ref_zero = ref_small - ref_small.mean()
        cur_zero = cur_small - cur_small.mean()
        denom = float(np.sqrt(np.sum(ref_zero**2) * np.sum(cur_zero**2)))
        correlation = float(np.sum(ref_zero * cur_zero) / denom) if denom else 0.0
        ref_hash = _dhash(ref)
        cur_hash = _dhash(cur)
        hamming = (ref_hash ^ cur_hash).bit_count()
        metrics = {
            "reference_size": [int(ref.shape[1]), int(ref.shape[0])],
            "replay_size": [int(cur.shape[1]), int(cur.shape[0])],
            "grayscale_mae": mae,
            "grayscale_correlation": correlation,
            "dhash_hamming_64": hamming,
            "dhash_similarity": 1.0 - hamming / 64.0,
        }
        if comparison_path is not None:
            comparison_path = Path(comparison_path)
            comparison_path.parent.mkdir(parents=True, exist_ok=True)
            width = 512
            ref_img = Image.fromarray(ref.astype(np.uint8)).convert("RGB")
            cur_img = Image.fromarray(cur.astype(np.uint8)).convert("RGB")
            ref_img.thumbnail((width, 1024), Image.Resampling.LANCZOS)
            cur_img.thumbnail((width, 1024), Image.Resampling.LANCZOS)
            height = max(ref_img.height, cur_img.height) + 36
            canvas = Image.new("RGB", (width * 2 + 24, height), "white")
            canvas.paste(ref_img, (4, 32))
            canvas.paste(cur_img, (width + 20, 32))
            draw = ImageDraw.Draw(canvas)
            draw.text((8, 8), "original step-100 input", fill="black")
            draw.text((width + 24, 8), "replay after step 99", fill="black")
            canvas.save(comparison_path, quality=92)
            metrics["comparison_image"] = str(comparison_path)
        return metrics
    except Exception as exc:  # validation must never block a run
        return {"error": f"{type(exc).__name__}: {exc}"}


def write_metrics(path: str | Path, metrics: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(metrics, indent=2) + "\n")
    temporary.replace(path)
