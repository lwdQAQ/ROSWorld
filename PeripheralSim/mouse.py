"""Convert physical mouse pose, button travel and wheel angle into device events."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class MouseEvent:
    episode_id: str
    event_seq: int
    sim_time: float
    kind: str
    button: str | None = None
    down: bool | None = None
    dx: int = 0
    dy: int = 0
    ticks: int = 0


def rotation_matrix(quaternion_wxyz: tuple) -> np.ndarray:
    q = np.asarray(quaternion_wxyz, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-10:
        raise ValueError("Expected a finite nonzero wxyz quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Mouse:
    def __init__(
        self,
        episode_id: str = "mouse-test",
        dpi: float = 800,
        sensor_offset_m: tuple = (0, -0.008, 0.001),
        table_z_m: float = 0,
        tracking_height_m: float = 0.003,
        max_tilt_deg: float = 25,
        press_m: float = 0.00055,
        release_m: float = 0.00025,
        debounce_s: float = 0.008,
        detents_per_turn: int = 24,
        detent_torque_Nm: float = 0.00004,
    ) -> None:
        if (
            dpi <= 0
            or detents_per_turn <= 0
            or not 0 <= release_m < press_m
            or debounce_s < 0
        ):
            raise ValueError("Invalid mouse device parameters")
        self.episode_id, self.dpi = episode_id, dpi
        self.sensor_offset = np.asarray(sensor_offset_m, dtype=float)
        self.table_z, self.tracking_height = table_z_m, tracking_height_m
        self.tilt_cos = math.cos(math.radians(max_tilt_deg))
        self.press, self.release, self.debounce = press_m, release_m, debounce_s
        self.detents, self.detent_torque = detents_per_turn, detent_torque_Nm
        self.held: set[str] = set()
        self.pending: dict[str, float] = {}
        self.seq = 0
        self.last_time = -math.inf
        self.sensor_previous: np.ndarray | None = None
        self.rotation_previous: np.ndarray | None = None
        self.move_remainder = np.zeros(2)
        self.wheel_previous: float | None = None
        self.wheel_remainder = 0.0
        self.tracking = False

    def _event(self, time: float, kind: str, **payload) -> MouseEvent:
        self.seq += 1
        return MouseEvent(self.episode_id, self.seq, time, kind, **payload)

    def wheel_torque(self, angle_rad: float) -> float:
        """Periodic notches, not a spring returning the wheel to its initial angle."""
        return -self.detent_torque * math.sin(self.detents * angle_rad)

    def update(
        self,
        position_m: tuple,
        quaternion_wxyz: tuple,
        depths_m: dict[str, float],
        wheel_angle_rad: float,
        sim_time: float,
    ) -> list[MouseEvent]:
        position = np.asarray(position_m, dtype=float)
        if (
            position.shape != (3,)
            or not np.all(np.isfinite(position))
            or not math.isfinite(wheel_angle_rad)
            or not math.isfinite(sim_time)
            or sim_time < self.last_time
            or set(depths_m) != {"left", "right", "middle"}
            or not all(math.isfinite(v) for v in depths_m.values())
        ):
            raise ValueError(
                "Supply a finite pose, all three button depths and monotonic time"
            )
        rotation = rotation_matrix(quaternion_wxyz)
        self.last_time = sim_time
        sensor = position + rotation @ self.sensor_offset
        self.tracking = bool(
            -0.0005 <= sensor[2] - self.table_z <= self.tracking_height
            and rotation[2, 2] >= self.tilt_cos
        )
        events = []
        # A mouse knocked off the desk (no floor in the scene) free-falls and its
        # button joints jitter past the press threshold; nothing can press them
        # there, so it only releases buttons and never reports new presses.
        off_desk = sensor[2] < self.table_z - 0.02
        # Same-sample convention: button edges precede motion, then scroll.
        for button, depth in depths_m.items():
            held = button in self.held
            desired = depth > self.release if held else depth >= self.press
            if off_desk:
                desired = False
            if desired == held:
                self.pending.pop(button, None)
                continue
            since = self.pending.setdefault(button, sim_time)
            if sim_time - since + 1e-12 >= self.debounce:
                if desired:
                    self.held.add(button)
                else:
                    self.held.remove(button)
                self.pending.pop(button, None)
                events.append(
                    self._event(sim_time, "button", button=button, down=desired)
                )
        if self.tracking:
            if self.sensor_previous is not None:
                delta = sensor - self.sensor_previous
                delta[2] = 0  # Static planar table.
                axes = (rotation + self.rotation_previous) * 0.5
                counts = (
                    np.array([delta @ axes[:, 0], -(delta @ axes[:, 1])])
                    * self.dpi
                    / 0.0254
                )
                self.move_remainder += counts
                dx, dy = (
                    math.trunc(float(v) + math.copysign(1e-10, v))
                    for v in self.move_remainder
                )
                self.move_remainder -= [dx, dy]
                if dx or dy:
                    events.append(self._event(sim_time, "move", dx=dx, dy=dy))
            self.sensor_previous = sensor
            self.rotation_previous = rotation
        else:
            self.sensor_previous = self.rotation_previous = None
            self.move_remainder[:] = 0
        if off_desk:
            # A falling mouse spins its wheel freely; nothing can scroll it there.
            self.wheel_previous, self.wheel_remainder = None, 0.0
        if self.wheel_previous is not None:
            # Wrap to (-pi, pi]: a joint-angle wrap is not a full extra wheel turn.
            delta = (wheel_angle_rad - self.wheel_previous + math.pi) % (2 * math.pi) - math.pi
            self.wheel_remainder += delta * self.detents / (2 * math.pi)
            ticks = math.trunc(
                self.wheel_remainder + math.copysign(1e-10, self.wheel_remainder)
            )
            self.wheel_remainder -= ticks
            if ticks:
                # +X wheel rotation moves the top toward the user (-Y): scroll down.
                events.append(self._event(sim_time, "scroll", ticks=-ticks))
        self.wheel_previous = None if off_desk else wheel_angle_rad
        return events

    def reset(self, sim_time: float, episode_id: str) -> list[MouseEvent]:
        events = [
            self._event(sim_time, "button", button=button, down=False)
            for button in sorted(self.held)
        ]
        self.held.clear()
        self.pending.clear()
        self.sensor_previous = self.rotation_previous = self.wheel_previous = None
        self.move_remainder[:] = 0
        self.wheel_remainder = 0
        self.tracking = False
        self.episode_id, self.seq, self.last_time = episode_id, 0, -math.inf
        return events
