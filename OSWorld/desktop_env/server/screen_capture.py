"""Isolate X11/native capture failures; return a complete PNG entirely in memory."""

import io
import os
import subprocess
import sys
import threading
from pathlib import Path

_CAPTURE_LOCK = threading.Lock()


def capture_png(timeout=600):
    with _CAPTURE_LOCK:
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child"],
            capture_output=True,
            timeout=timeout,
            check=True,
        )
    from PIL import Image

    with Image.open(io.BytesIO(result.stdout)) as image:
        if image.format != "PNG":
            raise RuntimeError("Capture subprocess did not return PNG")
        image.verify()
    return result.stdout


def child_capture():
    from PIL import Image, ImageGrab
    from pyxcursor import Xcursor

    image = ImageGrab.grab(xdisplay=os.environ.get("DISPLAY", ":0"))
    with Xcursor() as cursor:
        pointer = cursor.XFixesGetCursorImage(cursor.display)
        if not pointer:
            raise RuntimeError("XFixes returned no cursor")
        try:
            c = pointer.contents
            import numpy as np

            pixels = np.ctypeslib.as_array(c.pixels, shape=(c.width * c.height,))
            rgba = np.empty((c.height, c.width, 4), dtype=np.uint8)
            for channel, shift in enumerate([16, 8, 0, 24]):
                rgba[:, :, channel] = ((pixels >> shift) & 255).reshape(
                    c.height, c.width
                )
            cursor_image = Image.fromarray(rgba, "RGBA")
            image.paste(cursor_image, (c.x - c.xhot, c.y - c.yhot), cursor_image)
        finally:
            import ctypes

            cursor.xlib.XFree.argtypes = [ctypes.c_void_p]
            cursor.xlib.XFree(pointer)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    sys.stdout.buffer.write(stream.getvalue())


if __name__ == "__main__":
    child_capture()
