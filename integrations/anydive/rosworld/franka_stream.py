from copy import deepcopy
from math import hypot


def arms(action):
    return action['arms'] if 'arms' in action else {action['arm']: action}


def fine_motion(command, args, state, distance_cm, angle_rad):
    if command == 'move':
        return hypot(*args) <= distance_cm * 10
    fine = True
    for side, part in arms(args).items():
        targets = state['arms'][side]['hand_target_rad']
        if any(abs(a-b) > 1e-4 for a, b in zip(part['hand_targets'], targets, strict=True)):
            return True
        delta = part['arm_delta']
        if hypot(*delta[:3]) * 100 > distance_cm or hypot(*delta[3:]) > angle_rad:
            fine = False
    return fine


def remaining(command, args, observed, current):
    if command == 'move':
        delta = tuple(round(d + 10 * (observed['probe'][k] - current['probe'][k])) if d else 0
                      for k, d in zip('xyz', args, strict=True))
        return delta if hypot(*delta) <= 80 else None

    from scipy.spatial.transform import Rotation
    result = deepcopy(args)
    for side, part in arms(result).items():
        before, now = observed['arms'][side], current['arms'][side]
        delta = part['arm_delta']
        translation = [d + (a - b) if d else 0 for d, a, b in zip(
            delta[:3], before['wrist_position_m'], now['wrist_position_m'], strict=True)]
        rotation = delta[3:]
        if any(rotation):
            target = Rotation.from_rotvec(rotation) * Rotation.from_quat(before['wrist_quaternion_xyzw'])
            rotation = (target * Rotation.from_quat(now['wrist_quaternion_xyzw']).inv()).as_rotvec().tolist()
        if hypot(*translation) > .08 + 1e-9 or hypot(*rotation) > .35 + 1e-9:
            return None
        part['arm_delta'] = translation + rotation
    return result
