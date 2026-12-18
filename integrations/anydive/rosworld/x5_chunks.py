import copy
import math


def _split_robodojo_action(
    action: dict[str, dict[str, float]],
    *,
    max_cm_per_chunk: float = 4.0,
    max_rad_per_chunk: float = 0.35,
) -> list[dict[str, dict[str, float]]]:
    max_ratio = 1.0
    for arm in ("left_arm", "right_arm"):
        vals = action.get(arm, {})
        trans = math.sqrt(vals.get("x", 0.0) ** 2 + vals.get("y", 0.0) ** 2 + vals.get("z", 0.0) ** 2)
        rot = max(abs(vals.get("roll", 0.0)), abs(vals.get("pitch", 0.0)), abs(vals.get("yaw", 0.0)))
        max_ratio = max(max_ratio, trans / max_cm_per_chunk, rot / max_rad_per_chunk)

    n_chunks = max(1, min(8, int(math.ceil(max_ratio))))
    if n_chunks == 1:
        return [copy.deepcopy(action)]

    chunks: list[dict[str, dict[str, float]]] = []
    for i in range(n_chunks):
        sub: dict[str, dict[str, float]] = {}
        for arm in ("left_arm", "right_arm"):
            sub[arm] = {q: round(float(action[arm][q]) / n_chunks, 3) for q in action[arm]}
        for grip in ("left_gripper", "right_gripper"):
            sub[grip] = {
                "width": float(action[grip]["width"]) if i == n_chunks - 1 else 0.0
            }
        chunks.append(sub)
    return chunks
