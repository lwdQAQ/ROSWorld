"""Convert measured downward key travel (metres) into ordered device events."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class KeyEvent:
    episode_id: str
    event_seq: int
    key_id: str
    down: bool
    sim_time: float


class Keyboard:
    def __init__(
        self,
        key_ids: list[str],
        episode_id: str = "single-key",
        press_m: float = 0.002,
        release_m: float = 0.001,
        debounce_s: float = 0.008,
    ) -> None:
        if not 0 <= release_m < press_m or debounce_s < 0:
            raise ValueError("Require 0 <= release < press and nonnegative debounce")
        self.key_ids = list(key_ids)
        if len(set(key_ids)) != len(key_ids):
            raise ValueError("Duplicate key IDs")
        self.episode_id = episode_id
        self.press_m, self.release_m, self.debounce_s = press_m, release_m, debounce_s
        self.held: set[str] = set()
        self.pending: dict[str, tuple[bool, float]] = {}
        self.seq = 0
        self.last_time = -math.inf

    def _event(self, key: str, down: bool, time: float) -> KeyEvent:
        self.seq += 1
        return KeyEvent(self.episode_id, self.seq, key, down, time)

    def update(self, depths: dict[str, float], sim_time: float) -> list[KeyEvent]:
        if not math.isfinite(sim_time) or sim_time < self.last_time:
            raise ValueError("Simulation time must be finite and monotonic")
        if set(depths) != set(self.key_ids) or not all(
            math.isfinite(v) for v in depths.values()
        ):
            raise ValueError("Supply one finite depth for every configured key")
        self.last_time = sim_time
        events = []
        for key in self.key_ids:
            held = key in self.held
            desired = (
                depths[key] > self.release_m if held else depths[key] >= self.press_m
            )
            if desired == held:
                self.pending.pop(key, None)
                continue
            candidate, since = self.pending.setdefault(key, (desired, sim_time))
            if candidate != desired:
                self.pending[key] = (desired, sim_time)
                since = sim_time
            if sim_time - since + 1e-12 >= self.debounce_s:
                if desired:
                    self.held.add(key)
                else:
                    self.held.remove(key)
                self.pending.pop(key, None)
                events.append(self._event(key, desired, sim_time))
        return events

    def reset(self, sim_time: float, episode_id: str) -> list[KeyEvent]:
        """Release old episode keys before accepting samples from the new episode."""
        events = [
            self._event(k, False, sim_time) for k in self.key_ids if k in self.held
        ]
        self.held.clear()
        self.pending.clear()
        self.episode_id, self.seq, self.last_time = episode_id, 0, -math.inf
        return events
