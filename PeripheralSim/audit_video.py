"""720p human-review videos; source camera observations remain untouched."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont, ImageOps

VIDEO_SIZE = (1280, 720)


@lru_cache(maxsize=1)
def _font():
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    except OSError:
        return ImageFont.load_default()


def review_frame(source, step: int = 0, total_steps: int | None = None) -> Image.Image:
    """Fit the complete view into 720p, then label the human-review copy."""
    source = source if isinstance(source, Image.Image) else Image.fromarray(source)
    resized = ImageOps.contain(
        source.convert("RGB"), VIDEO_SIZE, Image.Resampling.LANCZOS
    )
    frame = Image.new("RGB", VIDEO_SIZE, "black")
    frame.paste(
        resized,
        ((VIDEO_SIZE[0] - resized.width) // 2, (VIDEO_SIZE[1] - resized.height) // 2),
    )
    label = f"Step {step}" + (f" / {total_steps}" if total_steps is not None else "")
    draw = ImageDraw.Draw(frame)
    font = _font()
    bounds = draw.textbbox((24, 20), label, font=font)
    draw.rectangle((12, 12, bounds[2] + 12, bounds[3] + 12), fill="black")
    draw.text((24, 20), label, font=font, fill="white")
    return frame


def encoder_command(output: Path, input_fps: int = 30) -> list[str]:
    return [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}",
        "-r",
        str(input_fps),
        "-i",
        "pipe:0",
        "-an",
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "25",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]


def build_step_video(run: Path, output: Path | None = None) -> Path:
    """Replay saved decision observations, holding each step for one second."""
    simulation = run / "simulation"
    frames = sorted(
        simulation.glob("step_*_eye.png"), key=lambda path: int(path.stem.split("_")[1])
    )
    if not frames:
        raise ValueError(f"No step observations in {simulation}")
    output = output or simulation / "steps_720p.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    total = max(int(path.stem.split("_")[1]) for path in frames) + 1
    with subprocess.Popen(
        encoder_command(output, input_fps=1), stdin=subprocess.PIPE
    ) as process:
        try:
            for path in frames:
                step = int(path.stem.split("_")[1]) + 1
                with Image.open(path) as image:
                    process.stdin.write(review_frame(image, step, total).tobytes())
        finally:
            process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("720p review video encoding failed")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(build_step_video(args.run, args.output))
