import copy
import math
from typing import Callable
from benchmark_protocol import JsonBlockProtocol, NoActionBlockError, InvalidActionError

_ANGLE_QUANTITIES = frozenset({"roll", "pitch", "yaw"})


def _wrap_pi(rad: float) -> float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def compensate_action_delta(
    action: dict[str, dict[str, float]],
    state_at_obs: dict[str, dict[str, float]] | None,
    state_now: dict[str, dict[str, float]] | None,
) -> tuple[dict[str, dict[str, float]], bool]:
    if not state_at_obs or not state_now:
        return copy.deepcopy(action), False

    adjusted = False
    out: dict[str, dict[str, float]] = {}
    for part, quantities in action.items():
        if "gripper" in part.lower() or part not in state_at_obs or part not in state_now:
            out[part] = dict(quantities)
            continue
        obs_part = state_at_obs[part]
        now_part = state_now[part]
        new_q: dict[str, float] = {}
        for q, raw_delta in quantities.items():
            d = float(raw_delta)
            if d == 0.0 or q not in obs_part or q not in now_part:
                new_q[q] = d
                continue
            target = float(obs_part[q]) + d
            diff = target - float(now_part[q])
            if q in _ANGLE_QUANTITIES:
                diff = _wrap_pi(diff)
            comp = round(diff, 4) + 0.0
            if abs(comp - d) > 1e-4:
                adjusted = True
            new_q[q] = comp
        out[part] = new_q
    return out, adjusted


def is_fine_action(
    action: dict[str, dict[str, float]],
    *,
    fine_distance_cm: float = 3.0,
    fine_angle_rad: float = 0.25,
) -> bool:
    max_dist_cm = 0.0
    max_rot_rad = 0.0
    for part, quantities in action.items():
        if "gripper" in part.lower():
            if any(abs(float(v)) > 1e-4 for v in quantities.values()):
                return True
            continue
        dx = float(quantities.get("x", 0.0))
        dy = float(quantities.get("y", 0.0))
        dz = float(quantities.get("z", 0.0))
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist > max_dist_cm:
            max_dist_cm = dist
        for ang in _ANGLE_QUANTITIES:
            if ang in quantities:
                rot = abs(float(quantities[ang]))
                if rot > max_rot_rad:
                    max_rot_rad = rot
    return max_dist_cm <= fine_distance_cm and max_rot_rad <= fine_angle_rad


def make_early_action_predicate(
    action_schema: dict[str, tuple[str, ...]],
    *,
    think_end: str | None = "</think>",
) -> Callable[[str], bool]:
    def _predicate(text: str) -> bool:
        if think_end and "<think>" in text and think_end not in text:
            return False
        if text.count("```") < 2:
            return False
        try:
            JsonBlockProtocol.extract_action(text, action_schema, think_end=think_end)
            return True
        except (NoActionBlockError, InvalidActionError):
            return False

    return _predicate
