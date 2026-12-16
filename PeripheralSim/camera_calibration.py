"""Pinhole intrinsics from the rendered USD camera, including lens shift."""

import numpy as np


def pinhole_intrinsics(usd_camera, resolution):
    width, height = resolution
    focal = usd_camera.GetFocalLengthAttr().Get()
    horizontal = usd_camera.GetHorizontalApertureAttr().Get()
    vertical = usd_camera.GetVerticalApertureAttr().Get()
    horizontal_offset = usd_camera.GetHorizontalApertureOffsetAttr().Get()
    vertical_offset = usd_camera.GetVerticalApertureOffsetAttr().Get()
    return np.array(
        [
            [
                width * focal / horizontal,
                0,
                width * (0.5 - horizontal_offset / horizontal),
            ],
            [0, height * focal / vertical, height * (0.5 + vertical_offset / vertical)],
            [0, 0, 1],
        ],
        dtype=float,
    )
